// SPDX-License-Identifier: Apache-2.0
// formhp-pkgf-1027 (package F):
// background work of the TP0 scheduler process that ran on Python threads beside the decode, in C++ without the GIL.
//
//   1. the corridor sampler (mem_ledger/corridor_trace.py, thread "corridor-trace"): one nvmlDeviceGetMemoryInfo per
//      period and the compute-process list every PROC_EVERY-th sample, straight from libnvidia-ml (dlopen, no Python per
//      probe), into a caller-owned ring (numpy arrays); Python reads the ring only when it asks (summary / dump).
//      NVML by dlopen the way Basalt does it (jesdga95/basalt @31aacda2, MIT -- src/program/bench_main.cpp class Nvml:
//      nvmlInit_v2 + nvmlDeviceGetMemoryInfo with the v1 {total, free, used} struct).
//   2. the turn-end copier's wait (pdflip/d_turn_end_l2.py, thread "s108-turn-end-copier"): the copy's finish event was
//      waited with torch's Event.synchronize -- an event without CU_EVENT_BLOCKING_SYNC, i.e. a SPIN in
//      cudaEventSynchronize on a whole core for the copy's 30-90 ms (FORMHP-DSTEP thr=s108-turn-end-copier CPU-ms ~= the
//      S108 TURN-END-COPY copy_ms of the same window). Here: cuEventQuery from the process's own libcuda (RTLD_NOLOAD, the
//      driver torch already loaded) with a short sleeping backoff -- the same completion, no spin, no GIL.
//
//   3. formhp-hybwait-1028: the spin half of the spin-then-block waits of formhp_blocking_sync (formhp_bg_event_spin):
//      cuEventQuery + pause for a bounded time, without the GIL; the block half stays the caller's blocking-sync event.
//
// All are called through ctypes (the GIL is released for the call) and allocate nothing per sample / per poll.

#include <dlfcn.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>

namespace {

int64_t mono_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);  // == Python's time.monotonic() on Linux
  return int64_t(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

int64_t thread_cpu_ns() {
  timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return int64_t(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

// ------------------------------------------------------------------------------------------------------------ NVML
struct NvmlMemory {  // nvmlMemory_t (v1), what pynvml's nvmlDeviceGetMemoryInfo(handle) returns by default
  unsigned long long total, free, used;
};
struct NvmlProcV2 {  // nvmlProcessInfo_t of the _v2/_v3 entry points
  unsigned int pid;
  unsigned long long usedGpuMemory;
  unsigned int gpuInstanceId;
  unsigned int computeInstanceId;
};
struct NvmlProcV1 {  // nvmlProcessInfo_v1_t
  unsigned int pid;
  unsigned long long usedGpuMemory;
};
constexpr int NVML_ERROR_INSUFFICIENT_SIZE = 7;
constexpr unsigned long long NVML_VALUE_NOT_AVAILABLE = ~0ULL;
constexpr unsigned kMaxProcs = 256;

using nvml_void_fn = int (*)();
using nvml_handle_by_uuid_fn = int (*)(const char*, void**);
using nvml_mem_fn = int (*)(void*, NvmlMemory*);
using nvml_procs_fn = int (*)(void*, unsigned*, void*);

// counters (int64 ctr[CTR_N], caller-owned; the writer stores with release, Python reads plain aligned int64)
enum Ctr : int {
  CTR_WRITTEN = 0,     // samples written in total (slot = n % cap)
  CTR_COST_TOTAL_NS,   // sum of per-sample read cost (wall ns)
  CTR_COST_MAX_NS,     // worst per-sample read cost
  CTR_OVERRUNS,        // cadence misses (same rule as the Python loop)
  CTR_TID,             // the sampler thread's kernel tid (for placement), 0 until it runs
  CTR_ERRORS,          // NVML calls that failed (sample skipped / process list kept)
  CTR_LAST_ERR,        // last NVML return code != 0
  CTR_STATE,           // 1 running, 2 stopped, -1 the thread could not start
  CTR_PROC_READS,      // process-list reads
  CTR_SELF_BYTES,      // last own-process bytes
  CTR_CPU_NS,          // the sampler thread's own CPU time (CLOCK_THREAD_CPUTIME_ID), refreshed per sample
  CTR_N
};

void store(int64_t* p, int64_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
int64_t load(const int64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }

struct Trace {
  void* lib = nullptr;
  bool own_lib_init = false;
  nvml_void_fn shutdown = nullptr;
  nvml_mem_fn mem = nullptr;
  nvml_procs_fn procs = nullptr;
  int proc_ver = 0;  // 2 = _v3/_v2 struct, 1 = v1 struct, 0 none
  void* dev = nullptr;
  int64_t period_ns = 100000000;
  int64_t cap = 0;
  int64_t proc_every = 10;
  unsigned pid = 0;
  double* t = nullptr;
  int64_t* free_b = nullptr;
  int64_t* self_b = nullptr;
  int64_t* torch_res = nullptr;
  int64_t* torch_alloc = nullptr;
  int64_t* arena = nullptr;
  int64_t* host_slots = nullptr;  // [3] torch reserved, torch allocated, arena -- the last host view a reader stored
  int64_t* ctr = nullptr;
  std::mutex mu;
  std::condition_variable cv;
  bool stop = false;
  bool paused = false;  // formhp-z4c-1114: parked at idle (formhp_bg_trace_pause): no NVML read, no wake-up, until resumed or stopped
  std::thread th;
  NvmlProcV2 pbuf2[kMaxProcs];
  NvmlProcV1 pbuf1[kMaxProcs];
};

bool read_procs(Trace* T, int64_t* out_mine) {
  unsigned n = kMaxProcs;
  int r;
  int64_t mine = 0;
  if (T->proc_ver == 2) {
    r = T->procs(T->dev, &n, T->pbuf2);
    if (r != 0) {
      store(&T->ctr[CTR_LAST_ERR], r);
      return false;
    }
    for (unsigned i = 0; i < n && i < kMaxProcs; ++i)
      if (T->pbuf2[i].pid == T->pid && T->pbuf2[i].usedGpuMemory != NVML_VALUE_NOT_AVAILABLE)
        mine += int64_t(T->pbuf2[i].usedGpuMemory);
  } else if (T->proc_ver == 1) {
    r = T->procs(T->dev, &n, T->pbuf1);
    if (r != 0) {
      store(&T->ctr[CTR_LAST_ERR], r);
      return false;
    }
    for (unsigned i = 0; i < n && i < kMaxProcs; ++i)
      if (T->pbuf1[i].pid == T->pid && T->pbuf1[i].usedGpuMemory != NVML_VALUE_NOT_AVAILABLE)
        mine += int64_t(T->pbuf1[i].usedGpuMemory);
  } else {
    return false;
  }
  *out_mine = mine;
  return true;
}

void trace_loop(Trace* T) {
  store(&T->ctr[CTR_TID], int64_t(syscall(SYS_gettid)));
  pthread_setname_np(pthread_self(), "corridor-trace");
  store(&T->ctr[CTR_STATE], 1);
  int64_t n_samples = 0;  // good samples so far (the process list goes with sample 0, PROC_EVERY, ...)
  int64_t next_at = mono_ns();
  for (;;) {
    {
      std::unique_lock<std::mutex> g(T->mu);
      if (T->stop) break;
      if (T->paused) {
        // formhp-z4c-1114 (Z4C17): the host is idle -- the thread blocks on the condition variable with NO timeout (no NVML read, no timer
        // wake-up) until the resume edge or the stop. CTR_STATE 3 = parked (1 running, 2 stopped); the cadence clock restarts on resume.
        store(&T->ctr[CTR_STATE], 3);
        T->cv.wait(g, [T] { return T->stop || !T->paused; });
        store(&T->ctr[CTR_STATE], 1);
        if (T->stop) break;
        next_at = mono_ns();
      }
    }
    // ---- one sample (the Python fast path's order: memory info, then every PROC_EVERY-th the process list)
    const int64_t began = mono_ns();
    NvmlMemory mi{};
    const int r = T->mem(T->dev, &mi);
    if (r == 0) {
      const int64_t attempt = n_samples++;  // counted on a good memory read, as the Python fast path counts
      if (attempt % T->proc_every == 0) {
        int64_t mine = 0;
        if (read_procs(T, &mine)) {
          store(&T->ctr[CTR_SELF_BYTES], mine);
          store(&T->ctr[CTR_PROC_READS], load(&T->ctr[CTR_PROC_READS]) + 1);
        } else {
          store(&T->ctr[CTR_ERRORS], load(&T->ctr[CTR_ERRORS]) + 1);
        }
      }
      const int64_t now = mono_ns();
      const int64_t w = load(&T->ctr[CTR_WRITTEN]);
      const int64_t slot = w % T->cap;
      T->t[slot] = double(now) / 1e9;
      T->free_b[slot] = int64_t(mi.free);
      T->self_b[slot] = load(&T->ctr[CTR_SELF_BYTES]);
      T->torch_res[slot] = __atomic_load_n(&T->host_slots[0], __ATOMIC_RELAXED);
      T->torch_alloc[slot] = __atomic_load_n(&T->host_slots[1], __ATOMIC_RELAXED);
      T->arena[slot] = __atomic_load_n(&T->host_slots[2], __ATOMIC_RELAXED);
      const int64_t cost = now - began;
      store(&T->ctr[CTR_COST_TOTAL_NS], load(&T->ctr[CTR_COST_TOTAL_NS]) + cost);
      if (cost > load(&T->ctr[CTR_COST_MAX_NS])) store(&T->ctr[CTR_COST_MAX_NS], cost);
      store(&T->ctr[CTR_WRITTEN], w + 1);  // publish the slot last
    } else {
      store(&T->ctr[CTR_LAST_ERR], r);
      store(&T->ctr[CTR_ERRORS], load(&T->ctr[CTR_ERRORS]) + 1);
    }
    store(&T->ctr[CTR_CPU_NS], thread_cpu_ns());
    // ---- cadence (the Python loop's rule: a missed slot is counted and the clock restarts, no catch-up burst)
    next_at += T->period_ns;
    const int64_t now = mono_ns();
    if (next_at - now < 0) {
      store(&T->ctr[CTR_OVERRUNS], load(&T->ctr[CTR_OVERRUNS]) + 1);
      next_at = now;
      continue;
    }
    std::unique_lock<std::mutex> lk(T->mu);
    T->cv.wait_for(lk, std::chrono::nanoseconds(next_at - now), [T] { return T->stop; });
    if (T->stop) break;
  }
  store(&T->ctr[CTR_STATE], 2);
}

// ------------------------------------------------------------------------------------------------------------ CUDA
using cu_event_query_fn = int (*)(void*);
constexpr int CUDA_ERROR_NOT_READY = 600;
std::atomic<cu_event_query_fn> g_cu_event_query{nullptr};

}  // namespace

extern "C" {

int formhp_bg_ctr_n() { return CTR_N; }

// Open the sampler on one card. lib_path: "" = libnvidia-ml.so.1. Returns a handle (>0) or a negative code:
// -1 dlopen, -2 symbols, -3 nvmlInit, -4 handle by uuid, -5 thread, -6 arguments. The thread runs until formhp_bg_trace_stop.
void* formhp_bg_trace_start(const char* lib_path, const char* uuid, int64_t period_us, int64_t cap, int64_t proc_every,
                            int64_t pid, double* t, int64_t* free_b, int64_t* self_b, int64_t* torch_res,
                            int64_t* torch_alloc, int64_t* arena, int64_t* host_slots, int64_t* ctr, int64_t* err) {
  *err = 0;
  if (!uuid || cap <= 0 || period_us <= 0 || !t || !free_b || !self_b || !torch_res || !torch_alloc || !arena ||
      !host_slots || !ctr) {
    *err = -6;
    return nullptr;
  }
  const char* path = (lib_path && *lib_path) ? lib_path : "libnvidia-ml.so.1";
  void* lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    *err = -1;
    return nullptr;
  }
  auto init = reinterpret_cast<nvml_void_fn>(dlsym(lib, "nvmlInit_v2"));
  if (!init) init = reinterpret_cast<nvml_void_fn>(dlsym(lib, "nvmlInit"));
  auto shutdown = reinterpret_cast<nvml_void_fn>(dlsym(lib, "nvmlShutdown"));
  auto by_uuid = reinterpret_cast<nvml_handle_by_uuid_fn>(dlsym(lib, "nvmlDeviceGetHandleByUUID"));
  auto mem = reinterpret_cast<nvml_mem_fn>(dlsym(lib, "nvmlDeviceGetMemoryInfo"));
  int proc_ver = 2;
  auto procs = reinterpret_cast<nvml_procs_fn>(dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v3"));
  if (!procs) procs = reinterpret_cast<nvml_procs_fn>(dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v2"));
  if (!procs) {
    procs = reinterpret_cast<nvml_procs_fn>(dlsym(lib, "nvmlDeviceGetComputeRunningProcesses"));
    proc_ver = procs ? 1 : 0;
  }
  if (!init || !shutdown || !by_uuid || !mem) {
    dlclose(lib);
    *err = -2;
    return nullptr;
  }
  int r = init();  // NVML reference-counts init: this is the sampler's one reference for its life
  if (r != 0) {
    dlclose(lib);
    *err = -3;
    return nullptr;
  }
  void* dev = nullptr;
  r = by_uuid(uuid, &dev);
  if (r != 0 || !dev) {
    shutdown();
    dlclose(lib);
    *err = -4;
    return nullptr;
  }
  Trace* T = new Trace();
  T->lib = lib;
  T->own_lib_init = true;
  T->shutdown = shutdown;
  T->mem = mem;
  T->procs = procs;
  T->proc_ver = proc_ver;
  T->dev = dev;
  T->period_ns = period_us * 1000;
  T->cap = cap;
  T->proc_every = proc_every > 0 ? proc_every : 1;
  T->pid = unsigned(pid);
  T->t = t;
  T->free_b = free_b;
  T->self_b = self_b;
  T->torch_res = torch_res;
  T->torch_alloc = torch_alloc;
  T->arena = arena;
  T->host_slots = host_slots;
  T->ctr = ctr;
  try {
    T->th = std::thread(trace_loop, T);
  } catch (...) {
    store(&ctr[CTR_STATE], -1);
    shutdown();
    dlclose(lib);
    delete T;
    *err = -5;
    return nullptr;
  }
  return T;
}

// Stop and join the sampler; the ring stays readable (it is the caller's memory). Idempotent per handle: call once.
void formhp_bg_trace_stop(void* h) {
  Trace* T = static_cast<Trace*>(h);
  if (!T) return;
  {
    std::lock_guard<std::mutex> g(T->mu);
    T->stop = true;
  }
  T->cv.notify_all();
  if (T->th.joinable()) T->th.join();
  if (T->own_lib_init && T->shutdown) T->shutdown();
  if (T->lib) dlclose(T->lib);
  delete T;
}

// formhp-z4c-1114 (Z4C17): park / resume the sampler. paused != 0: the thread finishes its sample and blocks until resumed; 0: resume at once.
void formhp_bg_trace_pause(void* h, int paused) {
  Trace* T = static_cast<Trace*>(h);
  if (!T) return;
  {
    std::lock_guard<std::mutex> g(T->mu);
    T->paused = paused != 0;
  }
  T->cv.notify_all();
}

// Bind cuEventQuery. lib_path "" = the libcuda.so.1 THIS process already loaded (RTLD_NOLOAD: never a second driver
// instance, never a CUDA init from here). 0 ok, -1 not loaded, -2 symbol missing.
int formhp_bg_cuda_bind(const char* lib_path) {
  const bool own = lib_path && *lib_path;
  void* lib = dlopen(own ? lib_path : "libcuda.so.1", RTLD_NOW | RTLD_LOCAL | (own ? 0 : RTLD_NOLOAD));
  if (!lib) return -1;
  auto q = reinterpret_cast<cu_event_query_fn>(dlsym(lib, "cuEventQuery"));
  if (!q) return -2;
  g_cu_event_query.store(q);
  return 0;
}

// Wait for a CUDA event (cudaEvent_t == CUevent) without spinning: cuEventQuery, then a sleep that grows from
// min_sleep_us to max_sleep_us. 0 = complete; >0 = the CUDA error cuEventQuery returned (the caller falls back to the
// framework's own synchronize, which raises it as before); -1 = not bound; -2 = timeout (timeout_us > 0 only).
// stats[0] += queries, stats[1] += waited ns, stats[2] += this thread's CPU ns spent here.
int formhp_bg_event_wait(void* ev, int64_t min_sleep_us, int64_t max_sleep_us, int64_t timeout_us, int64_t* stats) {
  cu_event_query_fn q = g_cu_event_query.load();
  if (!q) return -1;
  const int64_t t0 = mono_ns();
  const int64_t c0 = thread_cpu_ns();
  int64_t sleep_us = min_sleep_us > 0 ? min_sleep_us : 1;
  const int64_t cap_us = max_sleep_us >= sleep_us ? max_sleep_us : sleep_us;
  int64_t n = 0;
  int rc;
  for (;;) {
    const int r = q(ev);
    ++n;
    if (r == 0) {
      rc = 0;
      break;
    }
    if (r != CUDA_ERROR_NOT_READY) {
      rc = r;
      break;
    }
    if (timeout_us > 0 && (mono_ns() - t0) / 1000 >= timeout_us) {
      rc = -2;
      break;
    }
    timespec ts{time_t(sleep_us / 1000000), long((sleep_us % 1000000) * 1000)};
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
    }
    sleep_us = sleep_us * 2 > cap_us ? cap_us : sleep_us * 2;
  }
  if (stats) {
    stats[0] += n;
    stats[1] += mono_ns() - t0;
    stats[2] += thread_cpu_ns() - c0;
  }
  return rc;
}

// formhp-hybwait-1028: the SPIN half of a spin-then-block wait (formhp_blocking_sync.wait_event). cuEventQuery with a
// pause between two polls (_mm_pause / aarch64 yield -- never sched_yield, which hands the cpu to a runnable stranger:
// formhp-doorspin-1027) for at most spin_ns, the GIL released for the whole call (ctypes). 0 = complete inside the spin;
// 1 = still running when the spin ran out (the caller PARKS: Event.synchronize on its cudaEventBlockingSync event);
// 1000 + e = cuEventQuery returned the CUDA error e (the caller parks, its synchronize raises it as before; offset so that
// no error code -- CUDA_ERROR_INVALID_VALUE is 1 -- reads as "budget ran out"); -1 = not bound.
// out[0] = queries, out[1] = ns spent here (when out != nullptr). spin_ns <= 0 = exactly one query.
constexpr int FORMHP_BG_SPIN_ERR_BASE = 1000;

int formhp_bg_event_spin(void* ev, int64_t spin_ns, int64_t* out) {
  cu_event_query_fn q = g_cu_event_query.load();
  if (!q) return -1;
  const int64_t t0 = mono_ns();
  int64_t n = 0;
  int rc;
  for (;;) {
    const int r = q(ev);
    ++n;
    if (r == 0) {
      rc = 0;
      break;
    }
    if (r != CUDA_ERROR_NOT_READY) {
      rc = FORMHP_BG_SPIN_ERR_BASE + r;  // review hybwait-1028 #2: never 1 (CUDA_ERROR_INVALID_VALUE == 1 would read "park")
      break;
    }
    if (mono_ns() - t0 >= spin_ns) {  // vDSO clock, ~20 ns -- small against one cuEventQuery
      rc = 1;
      break;
    }
    for (int k = 0; k < 8; ++k) {  // ~0.3-1 us between two polls (pause latency is 40-140 cycles by generation)
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#elif defined(__aarch64__)
      asm volatile("yield" ::: "memory");
#endif
    }
  }
  if (out) {
    out[0] = n;
    out[1] = mono_ns() - t0;
  }
  return rc;
}

}  // extern "C"
