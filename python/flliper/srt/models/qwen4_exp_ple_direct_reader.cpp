// qwen4_exp_ple_direct_reader.cpp -- formhp-pledirect2-1027 PLE-NATIVE: the PLE table read straight from the SSD.
//
// Port of basalt's n-gram table reader (src/ngram/ple_reader.cpp + src/platform/direct_file.cpp at 5ef17e2,
// MIT License, Copyright (c) 2026 Jesus Gulfo): the table is never held in RAM -- every row comes from an unbuffered
// 4 KiB read (O_DIRECT) issued by a pool of native threads (the thread count is the queue depth), pages are
// deduplicated and read in a scattered order, a bounded set-associative row cache keeps rows already fetched.
//
// What differs from basalt: one synchronous batch call (`ple_dr_gather`) instead of issue/collect tickets -- the
// caller is already a pread worker process beside the scheduler (qwen4_exp_ple_pread_worker.py), and ctypes drops the
// GIL for the call; a row is addressed by the worker protocol's key ((file index << 48) | byte offset, < 0 = a zero
// row) and lands at an arbitrary byte offset of the caller's buffer; a row straddling two pages is one 8 KiB read.
//
// Built at first use by qwen4_exp_ple_prefetch.native_reader_lib (g++ -O2 -shared -fPIC -pthread); stdlib + POSIX only.
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr uint64_t PAGE = 4096;
constexpr int KEY_SHIFT = 48;
constexpr uint64_t KEY_MASK = (1ull << KEY_SHIFT) - 1;
constexpr uint32_t WAYS = 8;
constexpr uint64_t EMPTY = ~0ull;

uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

/// basalt RowCache: 8 ways per set, round-robin replacement inside a set, bounded by construction. Keyed by the
/// worker's 64-bit row key (file index and byte offset), so rows of all table files share one cache.
struct RowCache {
    uint64_t sets = 0;
    uint32_t rb = 0;
    std::vector<uint64_t> keys;
    std::vector<uint8_t> data;
    std::vector<uint8_t> next;

    void init(uint64_t rows, uint32_t row_bytes) {
        sets = rows / WAYS;
        rb = row_bytes;
        keys.assign(sets * WAYS, EMPTY);
        data.assign(sets * WAYS * rb, 0);
        next.assign(sets, 0);
    }
    static uint64_t mix(uint64_t r) {
        uint64_t x = r * 0x9E3779B97F4A7C15ull;
        return x ^ (x >> 29);
    }
    const uint8_t* find(uint64_t key) const {
        if (sets == 0) return nullptr;
        const uint64_t s = mix(key) % sets;
        for (uint32_t w = 0; w < WAYS; ++w)
            if (keys[s * WAYS + w] == key) return &data[(s * WAYS + w) * rb];
        return nullptr;
    }
    void insert(uint64_t key, const uint8_t* bytes) {
        if (sets == 0 || find(key) != nullptr) return;
        const uint64_t s = mix(key) % sets;
        const uint32_t w = next[s];
        next[s] = (uint8_t) ((w + 1) % WAYS);
        keys[s * WAYS + w] = key;
        std::memcpy(&data[(s * WAYS + w) * rb], bytes, rb);
    }
};

struct Batch {
    std::mutex mu;
    std::condition_variable cv;
    uint64_t pending = 0;
    int error = 0;
};

struct Job {
    int fd = -1;
    uint64_t off = 0;     // page-aligned file offset
    uint32_t len = 0;     // PAGE or 2 * PAGE
    uint8_t* buf = nullptr;
    uint32_t got = 0;
    Batch* batch = nullptr;
};

struct Reader {
    std::vector<int> fds;
    uint32_t rb = 0;
    RowCache cache;
    std::mutex mu;                       // the job queue
    std::condition_variable cv_work;
    std::deque<Job*> queue;
    bool stop = false;
    std::vector<std::thread> pool;
    std::mutex gather_mu;                // one batch at a time (cache, stats)
    // stats: requests, cache hits, zero rows, page reads, bytes, read ns (sum), gather ns (sum), calls
    uint64_t st[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            Job* j = queue.front();
            queue.pop_front();
            lk.unlock();
            ssize_t n;
            do {
                n = pread(j->fd, j->buf, j->len, (off_t) j->off);
            } while (n < 0 && errno == EINTR);
            const int e = n < 0 ? (errno ? errno : EIO) : 0;
            j->got = n < 0 ? 0u : (uint32_t) n;
            Batch* b = j->batch;
            {
                std::lock_guard<std::mutex> g(b->mu);
                if (e && !b->error) b->error = e;
                if (--b->pending == 0) b->cv.notify_all();
            }
            lk.lock();
        }
    }
};

struct Miss {
    uint64_t page;      // (file index << 48) | page-aligned offset: the sort key
    uint32_t in_page;
    uint32_t len;       // PAGE or 2 * PAGE
    uint64_t key;
    uint8_t* dst;
};

}  // namespace

extern "C" {

/// Open the table files O_DIRECT. Returns a handle or null; *err gets the errno of the first failure
/// (EINVAL / EOPNOTSUPP: the filesystem refuses O_DIRECT -- the caller then reads buffered).
void* ple_dr_open(const char** paths, int n_files, uint32_t row_bytes, int threads, uint64_t cache_rows, int* err) {
    *err = 0;
    if (n_files <= 0 || row_bytes == 0 || row_bytes > PAGE || threads <= 0) { *err = EINVAL; return nullptr; }
    Reader* r = new Reader();
    r->rb = row_bytes;
    for (int i = 0; i < n_files; ++i) {
        const int fd = ::open(paths[i], O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            *err = errno ? errno : EIO;
            for (int f : r->fds) ::close(f);
            delete r;
            return nullptr;
        }
        r->fds.push_back(fd);
    }
    r->cache.init(cache_rows, row_bytes);
    const int n = std::min(std::max(threads, 1), 1024);
    for (int i = 0; i < n; ++i) r->pool.emplace_back([r] { r->worker(); });
    return r;
}

void ple_dr_close(void* h) {
    Reader* r = (Reader*) h;
    if (r == nullptr) return;
    {
        std::lock_guard<std::mutex> lk(r->mu);
        r->stop = true;
    }
    r->cv_work.notify_all();
    for (std::thread& t : r->pool) t.join();
    for (int f : r->fds) ::close(f);
    delete r;
}

/// Row j (key keys[j]) -> base + dst_row[j] * row_bytes; key < 0 = zero bytes. Blocks until every row is in.
/// Returns 0, or an errno (a read failed / came back short inside the table). Rows of one page cost one read.
int ple_dr_gather(void* h, const int64_t* keys, const int64_t* dst_row, int64_t n, uint8_t* base) {
    Reader* r = (Reader*) h;
    if (r == nullptr) return EINVAL;
    std::lock_guard<std::mutex> gl(r->gather_mu);
    const uint64_t t0 = now_ns();
    const uint32_t rb = r->rb;
    std::vector<Miss> miss;
    miss.reserve((size_t) n);
    for (int64_t j = 0; j < n; ++j) {
        uint8_t* dst = base + dst_row[j] * (int64_t) rb;
        ++r->st[0];
        if (keys[j] < 0) {
            std::memset(dst, 0, rb);
            ++r->st[2];
            continue;
        }
        const uint64_t key = (uint64_t) keys[j];
        if (const uint8_t* hit = r->cache.find(key)) {
            std::memcpy(dst, hit, rb);
            ++r->st[1];
            continue;
        }
        const uint64_t f = key >> KEY_SHIFT, off = key & KEY_MASK;
        if (f >= r->fds.size()) return EINVAL;
        const uint64_t first = off / PAGE * PAGE;
        const uint32_t in_page = (uint32_t) (off - first);
        miss.push_back(Miss{(f << KEY_SHIFT) | first, in_page, in_page + rb > PAGE ? (uint32_t) (2 * PAGE) : (uint32_t) PAGE,
                            key, dst});
    }
    if (miss.empty()) {
        r->st[6] += now_ns() - t0;
        ++r->st[7];
        return 0;
    }
    // one read per page (the longest span any of its rows needs), rows of the page in request order
    std::stable_sort(miss.begin(), miss.end(), [](const Miss& a, const Miss& b) { return a.page < b.page; });
    std::vector<size_t> start;
    for (size_t i = 0; i < miss.size(); ++i)
        if (i == 0 || miss[i].page != miss[i - 1].page) start.push_back(i);
    const size_t pages = start.size();
    start.push_back(miss.size());
    void* slab = nullptr;
    if (posix_memalign(&slab, PAGE, pages * 2 * PAGE) != 0) return ENOMEM;
    std::vector<Job> jobs(pages);
    Batch batch;
    batch.pending = pages;
    for (size_t p = 0; p < pages; ++p) {
        Job& jb = jobs[p];
        uint32_t len = PAGE;
        for (size_t i = start[p]; i < start[p + 1]; ++i) len = std::max(len, miss[i].len);
        jb.fd = r->fds[miss[start[p]].page >> KEY_SHIFT];
        jb.off = miss[start[p]].page & KEY_MASK;
        jb.len = len;
        jb.buf = (uint8_t*) slab + p * 2 * PAGE;
        jb.batch = &batch;
    }
    // basalt: the reads go out in a pseudo-random order -- a drive serves scattered pages faster than one ascending
    // sweep, and two adjacent pages read together stall each other (fixed-seed Fisher-Yates)
    std::vector<Job*> order(pages);
    for (size_t p = 0; p < pages; ++p) order[p] = &jobs[p];
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    for (size_t i = pages; i > 1; --i) {
        seed += 0x9E3779B97F4A7C15ull;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        std::swap(order[i - 1], order[(size_t) (z % i)]);
    }
    const uint64_t tr = now_ns();
    {
        std::lock_guard<std::mutex> lk(r->mu);
        for (Job* jb : order) r->queue.push_back(jb);
    }
    r->cv_work.notify_all();
    {
        std::unique_lock<std::mutex> lk(batch.mu);
        batch.cv.wait(lk, [&] { return batch.pending == 0; });
    }
    r->st[5] += now_ns() - tr;
    int rc = batch.error;
    if (rc == 0) {
        for (size_t p = 0; p < pages && rc == 0; ++p) {
            const Job& jb = jobs[p];
            r->st[4] += jb.got;
            for (size_t i = start[p]; i < start[p + 1]; ++i) {
                const Miss& m = miss[i];
                if (m.in_page + rb > jb.got) { rc = EIO; break; }   // short read inside the table
                std::memcpy(m.dst, jb.buf + m.in_page, rb);
                r->cache.insert(m.key, jb.buf + m.in_page);
            }
        }
        r->st[3] += pages;
    }
    std::free(slab);
    r->st[6] += now_ns() - t0;
    ++r->st[7];
    return rc;
}

// ------------------------------------------------------------------------------------------------------------------
// formhp-plewake-1027 PLE-WAKE: the decode stage's round announcement goes out from the GPU stream itself, AFTER the
// mailbox copies landed -- a host function enqueued behind them (cuLaunchHostFunc, driver API) writes the ROUND message
// into every pread worker's pipe. The workers block on that pipe; none of them polls the mailbox flag any more (before:
// the announcement went out at the post, ahead of the asynchronous copies, and 8 worker processes polled the flag every
// 20 us for up to 500 ms each round -- the cores the CPU expert tier's door needs). basalt's rule: whoever has the
// data wakes the reader; the reader sleeps. The host function makes no CUDA call and never takes the GIL.
// ------------------------------------------------------------------------------------------------------------------
namespace {

typedef int (*LaunchHostFn)(void* stream, void (*fn)(void*), void* user);
LaunchHostFn g_launch = nullptr;
std::mutex g_launch_mu;

constexpr int NOTE_FDS = 64;
constexpr int NOTE_BYTES = 64;
constexpr uint32_t NOTE_RING = 4096;   // a slot is reused 4096 posts later: long after its host function ran

struct Note {
    int fds[NOTE_FDS];
    int nfds;
    uint8_t msg[NOTE_BYTES];
    int len;
};
Note g_notes[NOTE_RING];
std::atomic<uint32_t> g_note_pos{0};

void note_fn(void* p) {
    const Note* n = (const Note*) p;
    for (int i = 0; i < n->nfds; ++i) {
        const uint8_t* b = n->msg;
        int left = n->len;
        while (left > 0) {
            const ssize_t w = write(n->fds[i], b, (size_t) left);
            if (w < 0) {
                if (errno == EINTR) continue;
                break;   // a worker that is gone: the owner notices at its next request (EPIPE / closed pipe)
            }
            b += w;
            left -= (int) w;
        }
    }
}

}  // namespace

/// Enqueue `msg` (<= 64 bytes, one write per fd: atomic for a pipe) to be written to `fds` once everything queued on
/// `stream` before this call has completed. Returns 0, ENOENT/ENOSYS (no driver entry point), EINVAL, or EIO (the
/// driver refused the launch, e.g. the stream is capturing) -- the caller then announces the round itself.
int ple_dr_post_note(void* stream, const int* fds, int nfds, const uint8_t* msg, int len) {
    if (nfds <= 0 || nfds > NOTE_FDS || len <= 0 || len > NOTE_BYTES) return EINVAL;
    {
        std::lock_guard<std::mutex> g(g_launch_mu);
        if (g_launch == nullptr) {
            void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
            if (h == nullptr) return ENOENT;
            g_launch = (LaunchHostFn) dlsym(h, "cuLaunchHostFunc");
            if (g_launch == nullptr) return ENOSYS;
        }
    }
    Note* n = &g_notes[g_note_pos.fetch_add(1) % NOTE_RING];
    for (int i = 0; i < nfds; ++i) n->fds[i] = fds[i];
    n->nfds = nfds;
    std::memcpy(n->msg, msg, (size_t) len);
    n->len = len;
    return g_launch(stream, note_fn, n) == 0 ? 0 : EIO;
}

/// Totals since open: requests, cache hits, zero rows, page reads, bytes, read ns, gather ns, calls.
void ple_dr_stats(void* h, uint64_t* out8) {
    Reader* r = (Reader*) h;
    if (r == nullptr) return;
    std::lock_guard<std::mutex> gl(r->gather_mu);
    for (int i = 0; i < 8; ++i) out8[i] = r->st[i];
}

}  // extern "C"
