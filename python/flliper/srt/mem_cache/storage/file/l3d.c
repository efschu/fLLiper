/* L3D native helpers (formhp_l3d, line l3 21.12.): the persistent disk tier written FROM and read INTO the stores the server already
 * holds -- the K/V host copy (one row per token slot), the index keys, the state cache -- with no L2 arena in between.
 *
 * WHY C. Every loop here runs per row or per file; in Python each step would hold the GIL against the scheduler thread (pageio.c's
 * measurement: 13 us for six syscalls alone, 20.6 ms beside a busy Python thread). One ctypes call releases the GIL once for a whole
 * job. Nothing here decides anything; the keys, the layout and the policy stay in formhp_l3d.py.
 *
 * Contents
 *   - crc32c (Castagnoli, slicing-by-8; SSE4.2 instruction when the CPU has it)
 *   - l3d_build_pages / l3d_scatter_rows: page payloads <-> the host copy's rows (K, V per attention layer) + the index rows
 *   - l3d_write_files: whole-file write, O_DIRECT when aligned, part file + rename (a reader never sees a torn file), parents made
 *   - l3d_read_files_mt: whole-file reads on C threads, O_DIRECT when aligned (no page-cache churn on the model / form files)
 *   - l3d_idx_*: a presence index of 64-bit page keys with size and time (linear probing, backward-shift delete) -- no Python
 *     object per page (gen-2 GC of the scheduler process)
 *   - l3d_census: one walk of <root>/kv/<xx>/<16 hex>.p into the index (boot), l3d_unlink: batch unlink
 *
 * Fremdprojekte: pageio.c (this directory) -- the batched-syscall + ctypes pattern and the part-file publish taken over; its reader is
 * buffered and its writer carries the multi-rank marker protocol, neither wanted here. crc32c: crc32c.h. */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

/* ------------------------------------------------------------------------------------------------------------------ crc32c */
#include "crc32c.h"

/* crc32c of n bytes, continuing ``crc`` (0 to start); the usual pre/post inversion is inside. */
uint32_t l3d_crc32c(const uint8_t *p, int64_t n, uint32_t crc) { return crc32c_of(p, n, crc); }

/* 1 = the hardware path is used (the boot line names it) */
int32_t l3d_crc_hw(void) { return crc32c_hw(); }

/* ------------------------------------------------------------------------------------------------- pages <-> host-copy rows */
/* Page payload layout (one page = P token rows, L attention layers):
 *   for l in 0..L-1:  K[P][row_kv] | V[P][row_kv] | I[P][row_idx]
 * Row r of layer l: K at l*P*(2*row_kv+row_idx) + r*row_kv, V at ... + P*row_kv + r*row_kv, I at ... + 2*P*row_kv + r*row_idx. */

static inline int64_t page_layer_bytes(int64_t P, int64_t row_kv, int64_t row_idx) { return P * (2 * row_kv + row_idx); }

int64_t l3d_page_bytes(int32_t L, int64_t P, int64_t row_kv, int64_t row_idx) { return (int64_t)L * page_layer_bytes(P, row_kv, row_idx); }

/* Build ``npages`` payloads of P rows each from the rows ``slots[0 .. npages*P)``: K / V from the host copy (``kbase[l]`` /
 * ``vbase[l]`` are the CPU addresses of layer l's [rows, row_kv] buffers), I from ``idx_src`` = [L][npages*P][row_idx] (the
 * gathered index keys, layer-major). ``out[p]`` = page p's payload start. Returns the rows written or -1 (a slot below 0). */
int64_t l3d_build_pages(int32_t L, int64_t P, int64_t npages, const int64_t *slots, const uint64_t *kbase, const uint64_t *vbase,
                        int64_t row_kv, const uint8_t *idx_src, int64_t row_idx, uint8_t **out) {
    int64_t n = npages * P, lb = page_layer_bytes(P, row_kv, row_idx);
    for (int64_t p = 0; p < npages; p++) {
        uint8_t *pg = out[p];
        for (int32_t l = 0; l < L; l++) {
            uint8_t *kd = pg + (int64_t)l * lb, *vd = kd + P * row_kv, *id = kd + 2 * P * row_kv;
            const uint8_t *kb = (const uint8_t *)(uintptr_t)kbase[l], *vb = (const uint8_t *)(uintptr_t)vbase[l];
            const uint8_t *is = idx_src + ((int64_t)l * n + p * P) * row_idx;
            for (int64_t r = 0; r < P; r++) {
                int64_t s = slots[p * P + r];
                if (s < 0) return -1;
                memcpy(kd + r * row_kv, kb + s * row_kv, (size_t)row_kv);
                memcpy(vd + r * row_kv, vb + s * row_kv, (size_t)row_kv);
            }
            memcpy(id, is, (size_t)(P * row_idx));
        }
    }
    return n;
}

/* The inverse for a RANGE of rows: rows g in [g0, g0 + n) of a run of pages (page p = g / P of the run, row r = g % P) go to the
 * host copy at ``slots[g - g0]`` (K, V) and their index rows to ``idx_dst`` = [L][n][row_idx] (layer-major, for the H2D copy).
 * ``pages[p]`` = page p's payload. Returns n or -1. */
int64_t l3d_scatter_rows(int32_t L, int64_t P, uint8_t *const *pages, int64_t g0, int64_t n, const int64_t *slots,
                         const uint64_t *kbase, const uint64_t *vbase, int64_t row_kv, uint8_t *idx_dst, int64_t row_idx) {
    int64_t lb = page_layer_bytes(P, row_kv, row_idx);
    for (int64_t i = 0; i < n; i++) {
        int64_t g = g0 + i, p = g / P, r = g % P, s = slots[i];
        if (s < 0) return -1;
        const uint8_t *pg = pages[p];
        for (int32_t l = 0; l < L; l++) {
            const uint8_t *ks = pg + (int64_t)l * lb, *vs = ks + P * row_kv, *is = ks + 2 * P * row_kv;
            uint8_t *kb = (uint8_t *)(uintptr_t)kbase[l], *vb = (uint8_t *)(uintptr_t)vbase[l];
            memcpy(kb + s * row_kv, ks + r * row_kv, (size_t)row_kv);
            memcpy(vb + s * row_kv, vs + r * row_kv, (size_t)row_kv);
            memcpy(idx_dst + ((int64_t)l * n + i) * row_idx, is + r * row_idx, (size_t)row_idx);
        }
    }
    return n;
}

/* The same two copies split by LAYER over ``nthreads`` threads (the restore chain's scatter is its largest CPU link --
 * 2.0-2.3 GB/s single-threaded at the operation's geometry, build machine bench): each thread copies whole layers, the layers' bytes never
 * overlap (K / V of a layer are its own buffers, the index staging is layer-major). A slot below 0 is refused before any thread starts. */
typedef struct {
    int32_t L, l0, l1;
    int64_t P, npages, g0, n, row_kv, row_idx;
    const int64_t *slots;
    const uint64_t *kbase, *vbase;
    uint8_t *const *pages;
    uint8_t **out;
    const uint8_t *idx_src;
    uint8_t *idx_dst;
} lay_job;

static void *scatter_layers(void *arg) {
    lay_job *j = (lay_job *)arg;
    int64_t lb = page_layer_bytes(j->P, j->row_kv, j->row_idx);
    for (int32_t l = j->l0; l < j->l1; l++) {
        uint8_t *kb = (uint8_t *)(uintptr_t)j->kbase[l], *vb = (uint8_t *)(uintptr_t)j->vbase[l];
        for (int64_t i = 0; i < j->n; i++) {
            int64_t g = j->g0 + i, p = g / j->P, r = g % j->P, s = j->slots[i];
            const uint8_t *ks = j->pages[p] + (int64_t)l * lb, *vs = ks + j->P * j->row_kv, *is = ks + 2 * j->P * j->row_kv;
            memcpy(kb + s * j->row_kv, ks + r * j->row_kv, (size_t)j->row_kv);
            memcpy(vb + s * j->row_kv, vs + r * j->row_kv, (size_t)j->row_kv);
            memcpy(j->idx_dst + ((int64_t)l * j->n + i) * j->row_idx, is + r * j->row_idx, (size_t)j->row_idx);
        }
    }
    return NULL;
}

static void *build_layers(void *arg) {
    lay_job *j = (lay_job *)arg;
    int64_t n = j->npages * j->P, lb = page_layer_bytes(j->P, j->row_kv, j->row_idx);
    for (int64_t p = 0; p < j->npages; p++) {
        for (int32_t l = j->l0; l < j->l1; l++) {
            uint8_t *kd = j->out[p] + (int64_t)l * lb, *vd = kd + j->P * j->row_kv, *id = kd + 2 * j->P * j->row_kv;
            const uint8_t *kb = (const uint8_t *)(uintptr_t)j->kbase[l], *vb = (const uint8_t *)(uintptr_t)j->vbase[l];
            const uint8_t *is = j->idx_src + ((int64_t)l * n + p * j->P) * j->row_idx;
            for (int64_t r = 0; r < j->P; r++) {
                int64_t s = j->slots[p * j->P + r];
                memcpy(kd + r * j->row_kv, kb + s * j->row_kv, (size_t)j->row_kv);
                memcpy(vd + r * j->row_kv, vb + s * j->row_kv, (size_t)j->row_kv);
            }
            memcpy(id, is, (size_t)(j->P * j->row_idx));
        }
    }
    return NULL;
}

static int64_t run_layers(void *(*fn)(void *), lay_job *base, int32_t nthreads) {
    int32_t L = base->L;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > L) nthreads = L;
    if (nthreads > 32) nthreads = 32;
    lay_job jobs[32];
    pthread_t tids[32];
    int started[32] = {0};
    for (int32_t t = 0; t < nthreads; t++) {
        jobs[t] = *base;
        jobs[t].l0 = (int32_t)((int64_t)L * t / nthreads);
        jobs[t].l1 = (int32_t)((int64_t)L * (t + 1) / nthreads);
        if (t > 0 && pthread_create(&tids[t], NULL, fn, &jobs[t]) == 0) started[t] = 1;
    }
    fn(&jobs[0]);
    for (int32_t t = 1; t < nthreads; t++) {
        if (started[t]) pthread_join(tids[t], NULL);
        else fn(&jobs[t]);           /* a thread that did not start: its layers on this one */
    }
    return 0;
}

int64_t l3d_scatter_rows_mt(int32_t L, int64_t P, uint8_t *const *pages, int64_t g0, int64_t n, const int64_t *slots,
                            const uint64_t *kbase, const uint64_t *vbase, int64_t row_kv, uint8_t *idx_dst, int64_t row_idx, int32_t nthreads) {
    for (int64_t i = 0; i < n; i++)
        if (slots[i] < 0) return -1;
    lay_job j = {L, 0, L, P, 0, g0, n, row_kv, row_idx, slots, kbase, vbase, pages, NULL, NULL, idx_dst};
    run_layers(scatter_layers, &j, nthreads);
    return n;
}

int64_t l3d_build_pages_mt(int32_t L, int64_t P, int64_t npages, const int64_t *slots, const uint64_t *kbase, const uint64_t *vbase,
                           int64_t row_kv, const uint8_t *idx_src, int64_t row_idx, uint8_t **out, int32_t nthreads) {
    for (int64_t i = 0; i < npages * P; i++)
        if (slots[i] < 0) return -1;
    lay_job j = {L, 0, L, P, npages, 0, npages * P, row_kv, row_idx, slots, kbase, vbase, NULL, out, idx_src, NULL};
    run_layers(build_layers, &j, nthreads);
    return npages * P;
}

/* The header check of a batch of page files in ONE call (the restore thread's per-page Python calls each paid a GIL handoff against a busy
 * scheduler thread): header = "<8sIIIIIQI32sQ" little-endian at the buffer's start -- magic, version, P, L, row_kv, row_idx, payload bytes,
 * crc32c(payload), the 256-bit chain hash, written. status[i]: 0 ok, 1 magic / geometry / key differs, 2 crc32c differs. ``crcs``: the
 * payload crcs the readers computed (NULL: computed here). Returns the count of status 0. */
int64_t l3d_check_pages(int64_t n, uint8_t *const *bufs, const uint8_t *keys32, uint32_t P, uint32_t L, uint32_t row_kv, uint32_t row_idx,
                        uint64_t payload, int64_t hdr_bytes, const uint32_t *crcs, int8_t *status) {
    int64_t ok = 0;
    for (int64_t i = 0; i < n; i++) {
        const uint8_t *h = bufs[i];
        uint32_t f[5], crc;
        uint64_t plen;
        memcpy(f, h + 8, 20);          /* version, P, L, row_kv, row_idx */
        memcpy(&plen, h + 28, 8);
        memcpy(&crc, h + 36, 4);
        if (memcmp(h, "L3DPAGE1", 8) != 0 || f[1] != P || f[2] != L || f[3] != row_kv || f[4] != row_idx || plen != payload ||
            memcmp(h + 40, keys32 + 32 * i, 32) != 0) {
            status[i] = 1;
            continue;
        }
        uint32_t got = crcs ? crcs[i] : l3d_crc32c(h + hdr_bytes, (int64_t)payload, 0);
        status[i] = got == crc ? 0 : 2;
        ok += status[i] == 0;
    }
    return ok;
}

/* Strided copy: ``nrows`` rows of ``row`` bytes from src + i*src_stride to dst + i*dst_stride (the state cache's per-layer rows of
 * one id: stride = slots * slot_bytes). Returns the bytes copied. */
int64_t l3d_copy_strided(uint8_t *dst, int64_t dst_stride, const uint8_t *src, int64_t src_stride, int64_t row, int64_t nrows) {
    for (int64_t i = 0; i < nrows; i++) memcpy(dst + i * dst_stride, src + i * src_stride, (size_t)row);
    return row * nrows;
}

/* ---------------------------------------------------------------------------------------------------------- files */
#define L3D_ALIGN 4096

static int mkparents(const char *path) {
    char buf[4096];
    size_t n = strlen(path);
    if (n >= sizeof buf) return -1;
    memcpy(buf, path, n + 1);
    for (size_t i = 1; i < n; i++) {
        if (buf[i] != '/') continue;
        buf[i] = 0;
        if (mkdir(buf, 0755) != 0 && errno != EEXIST) return -1;
        buf[i] = '/';
    }
    return 0;
}

static int write_all(int fd, const uint8_t *p, int64_t len) {
    int64_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, p + done, (size_t)(len - done), (off_t)done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        done += w;
    }
    return 0;
}

/* A file's time, in nanoseconds since 1970: what a start reads it as, and what the store evicts by (formhp_l3d.when_of). That it is one of ours says the access time, one second before it: nobody else sets the two like
 * that, and where it was lost (a file system that notes every read) the page goes by its age, as those of the builds before do. */
#define L3D_SEC 1000000000LL
#define L3D_DEEPEST (1LL << 24)
static inline int64_t ns_of(struct timespec t) { return (int64_t)t.tv_sec * L3D_SEC + t.tv_nsec; }
static inline void times_of(int64_t when, struct timespec ts[2]) {
    ts[1] = (struct timespec){(time_t)(when / L3D_SEC), (long)(when % L3D_SEC)};
    ts[0] = (struct timespec){ts[1].tv_sec - 1, ts[1].tv_nsec};
}
/* A time that is not ours and looks as if it were (its nanoseconds say a depth, formhp_l3d.DEEPEST) is moved to the next second, some ms later. */
static inline int64_t time_of(const struct stat *st) {
    int64_t when = ns_of(st->st_mtim);
    if (ns_of(st->st_atim) == when - L3D_SEC || L3D_SEC - 1 - when % L3D_SEC >= L3D_DEEPEST) return when;
    return (when / L3D_SEC + 1) * L3D_SEC;
}

/* status[i]: 0 written + published (direct_out[i] = 1 when O_DIRECT), 2 the final file exists already (content-addressed:
 * untouched), 4 io error (the part file is removed). ``whens`` (NULL = now): the file's time, set before it has its name, so that no
 * file is ever there with another. Returns the count of status 0. */
int64_t l3d_write_files(int64_t n, const char **finals, const char **parts, const uint8_t **bufs, const int64_t *lens,
                        const int64_t *whens, int32_t do_fsync, int8_t *status, int8_t *direct_out) {
    int64_t ok = 0;
    for (int64_t i = 0; i < n; i++) {
        status[i] = 4;
        direct_out[i] = 0;
        if (access(finals[i], F_OK) == 0) {
            status[i] = 2;
            continue;
        }
        if (mkparents(finals[i]) != 0) continue;
        unlink(parts[i]);
        int aligned = ((((uintptr_t)bufs[i]) | (uintptr_t)lens[i]) % L3D_ALIGN) == 0 && lens[i] > 0;
        int fd = -1, direct = 0;
        if (aligned) {
            fd = open(parts[i], O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT | O_CLOEXEC, 0644);
            direct = fd >= 0;
        }
        if (fd < 0) fd = open(parts[i], O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) continue;
        int rc = write_all(fd, bufs[i], lens[i]);
        if (rc == -EINVAL && direct) {  /* a filesystem that refuses the direct write: the buffered descriptor of the same file */
            close(fd);
            fd = open(parts[i], O_WRONLY | O_TRUNC | O_CLOEXEC);
            direct = 0;
            rc = fd >= 0 ? write_all(fd, bufs[i], lens[i]) : -1;
        }
        if (rc == 0 && whens) {
            struct timespec ts[2];
            times_of(whens[i], ts);
            (void)futimens(fd, ts);    /* (a file system that does not let us: the file goes by its age) */
        }
        if (rc == 0 && do_fsync && fsync(fd) != 0) rc = -1;
        if (fd >= 0) close(fd);
        if (rc == 0 && rename(parts[i], finals[i]) == 0) {
            status[i] = 0;
            direct_out[i] = (int8_t)direct;
            ok++;
        } else {
            unlink(parts[i]);
        }
    }
    return ok;
}

/* To read, and nothing else: a file system that notes reads would note one at every file of ours (its access time lies before its other time, which is what relatime asks for), and with it goes the
 * sign that the time is ours (:c:func:`times_of`). Only the owner may ask for that; where he may not it is read the ordinary way. */
static int open_to_read(const char *path, int flags) {
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOATIME | flags);
    return fd < 0 && errno == EPERM ? open(path, O_RDONLY | O_CLOEXEC | flags) : fd;
}

static int8_t read_one(const char *path, uint8_t *buf, int64_t len, int32_t touch, int8_t *direct_out) {
    int aligned = ((((uintptr_t)buf) | (uintptr_t)len) % L3D_ALIGN) == 0 && len > 0;
    int fd = -1;
    *direct_out = 0;
    if (aligned) fd = open_to_read(path, O_DIRECT);
    if (fd >= 0) *direct_out = 1;
    else fd = open_to_read(path, 0);
    if (fd < 0) return errno == ENOENT ? 1 : 4;
    struct stat st;
    int8_t s = 0;
    if (fstat(fd, &st) != 0) s = 4;
    else if ((int64_t)st.st_size != len) s = 2;
    else {
        int64_t got = 0;
        while (got < len) {
            ssize_t r = pread(fd, buf + got, (size_t)(len - got), (off_t)got);
            if (r < 0) {
                if (errno == EINTR) continue;
                if (errno == EINVAL && *direct_out) {  /* refused direct read: buffered from here on */
                    int fd2 = open_to_read(path, 0);
                    if (fd2 < 0) { s = 4; break; }
                    close(fd);
                    fd = fd2;
                    *direct_out = 0;
                    continue;
                }
                s = 4;
                break;
            }
            if (r == 0) { s = 3; break; }
            got += r;
        }
        if (s == 0 && touch) {
            struct timespec ts[2] = {{0, UTIME_NOW}, {0, UTIME_NOW}};
            (void)futimens(fd, ts);
        }
    }
    close(fd);
    return s;
}

typedef struct {
    int64_t n;
    const char **paths;
    uint8_t **bufs;
    const int64_t *lens;
    int32_t touch;
    int8_t *status;
    int8_t *direct_out;
    int64_t next;
    int64_t ok;
    int64_t crc_off, crc_len;   /* crc_len > 0: crc32c of buf[crc_off, crc_off + crc_len) into crc_out[i] on the reader thread */
    uint32_t *crc_out;
} rd_job;

static void *rd_worker(void *arg) {
    rd_job *j = (rd_job *)arg;
    int64_t ok = 0;
    for (;;) {
        int64_t i = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED);
        if (i >= j->n) break;
        int8_t s = read_one(j->paths[i], j->bufs[i], j->lens[i], j->touch, &j->direct_out[i]);
        j->status[i] = s;
        if (s == 0) {
            ok++;
            if (j->crc_len > 0 && j->crc_out && j->crc_off + j->crc_len <= j->lens[i])
                j->crc_out[i] = l3d_crc32c(j->bufs[i] + j->crc_off, j->crc_len, 0);
        }
    }
    __atomic_fetch_add(&j->ok, ok, __ATOMIC_RELAXED);
    return NULL;
}

int64_t l3d_read_files_crc_mt(int64_t n, const char **paths, uint8_t **bufs, const int64_t *lens, int32_t touch, int32_t nthreads,
                              int8_t *status, int8_t *direct_out, int64_t crc_off, int64_t crc_len, uint32_t *crc_out);

/* status[i]: 0 ok, 1 missing, 2 size differs, 3 short, 4 error. touch != 0 bumps the mtime (the LRU recency). */
int64_t l3d_read_files_mt(int64_t n, const char **paths, uint8_t **bufs, const int64_t *lens, int32_t touch, int32_t nthreads,
                          int8_t *status, int8_t *direct_out) {
    return l3d_read_files_crc_mt(n, paths, bufs, lens, touch, nthreads, status, direct_out, 0, 0, NULL);
}

/* The same, and the crc32c of each file's [crc_off, crc_off + crc_len) computed on the reader thread that read it (the check of a
 * batch spread over the readers instead of one thread after them). */
int64_t l3d_read_files_crc_mt(int64_t n, const char **paths, uint8_t **bufs, const int64_t *lens, int32_t touch, int32_t nthreads,
                              int8_t *status, int8_t *direct_out, int64_t crc_off, int64_t crc_len, uint32_t *crc_out) {
    if (n <= 0) return 0;
    for (int64_t i = 0; i < n; i++) status[i] = 4;
    rd_job job = {n, paths, bufs, lens, touch, status, direct_out, 0, 0, crc_off, crc_len, crc_out};
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 32) nthreads = 32;
    if ((int64_t)nthreads > n) nthreads = (int32_t)n;
    pthread_t tids[32];
    int started = 0;
    for (int t = 1; t < nthreads; t++)
        if (pthread_create(&tids[started], NULL, rd_worker, &job) == 0) started++;
    rd_worker(&job);
    for (int t = 0; t < started; t++) pthread_join(tids[t], NULL);
    return job.ok;
}

/* ---------------------------------------------------------------------------------------------------------------- the restore's read
 * Basalt's read of a conversation (basalt-v010 src/core/conversation_store_format.cpp:528-584 read_parts; kReaders 8, kPiece 4 MiB at
 * conversation_store_format.hpp:22-26; the files opened unbuffered: hpp:97-102): each thread takes the next piece (an atomic index), reads
 * it O_DIRECT into ITS OWN aligned buffer, checks it and copies it to its destination at once -- reading, checking and copying of
 * different pieces overlap across the threads, nothing waits for a whole batch, the call runs without the GIL. Here a piece is a page
 * file: its header against the key and the geometry, its payload against the crc32c, then its rows [row_from, row_from + row_n) of every
 * layer into the host copy at slots[slot_at ...] and its index rows into idx_dst (layer-major [L][total_rows][row_idx], row slot_at + r).
 * status[i]: 0 ok, 1 missing, 2 size differs, 3 short, 4 error, 5 header / key, 6 crc32c, 7 not reached (another page failed first). */
static int8_t page_check(const uint8_t *h, const uint8_t *key, uint32_t P, uint32_t L, uint32_t row_kv, uint32_t row_idx, uint64_t payload,
                         int64_t hdr) {
    uint32_t f[5], crc;
    uint64_t plen;
    memcpy(f, h + 8, 20);          /* version, P, L, row_kv, row_idx */
    memcpy(&plen, h + 28, 8);
    memcpy(&crc, h + 36, 4);
    if (memcmp(h, "L3DPAGE1", 8) != 0 || f[1] != P || f[2] != L || f[3] != row_kv || f[4] != row_idx || plen != payload ||
        memcmp(h + 40, key, 32) != 0)
        return 5;
    return l3d_crc32c(h + hdr, (int64_t)payload, 0) == crc ? 0 : 6;
}

typedef struct {
    int64_t n;
    const char **paths;
    int64_t file_len;
    const uint8_t *keys32;
    uint32_t P, L, row_kv, row_idx;
    uint64_t payload;
    int64_t hdr;
    const int64_t *row_from, *row_n, *slot_at, *slots;
    const uint64_t *kbase, *vbase;
    uint8_t *idx_dst;
    int64_t total_rows;
    int8_t *status;
    int64_t next;
    int64_t ok;
    int32_t failed;
} rp_job;

static void *rp_worker(void *arg) {
    rp_job *j = (rp_job *)arg;
    uint8_t *buf = NULL;
    if (posix_memalign((void **)&buf, L3D_ALIGN, (size_t)j->file_len) != 0 || buf == NULL) {
        __atomic_store_n(&j->failed, 1, __ATOMIC_RELAXED);
        return NULL;
    }
    const int64_t lb = page_layer_bytes(j->P, j->row_kv, j->row_idx);
    int64_t ok = 0;
    for (;;) {
        if (__atomic_load_n(&j->failed, __ATOMIC_RELAXED)) break;
        int64_t i = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED);
        if (i >= j->n) break;
        int8_t direct = 0;
        int8_t s = read_one(j->paths[i], buf, j->file_len, 0, &direct);
        if (s == 0) s = page_check(buf, j->keys32 + 32 * i, j->P, j->L, j->row_kv, j->row_idx, j->payload, j->hdr);
        if (s == 0) {
            const uint8_t *pl = buf + j->hdr;
            for (uint32_t l = 0; l < j->L; l++) {
                const uint8_t *ks = pl + (int64_t)l * lb, *vs = ks + (int64_t)j->P * j->row_kv, *is = ks + 2 * (int64_t)j->P * j->row_kv;
                uint8_t *kb = (uint8_t *)(uintptr_t)j->kbase[l], *vb = (uint8_t *)(uintptr_t)j->vbase[l];
                for (int64_t r = 0; r < j->row_n[i]; r++) {
                    const int64_t src = j->row_from[i] + r, at = j->slot_at[i] + r, slot = j->slots[at];
                    memcpy(kb + slot * j->row_kv, ks + src * j->row_kv, (size_t)j->row_kv);
                    memcpy(vb + slot * j->row_kv, vs + src * j->row_kv, (size_t)j->row_kv);
                    if (j->idx_dst && j->row_idx)
                        memcpy(j->idx_dst + ((int64_t)l * j->total_rows + at) * j->row_idx, is + src * j->row_idx, (size_t)j->row_idx);
                }
            }
            ok++;
        } else {
            __atomic_store_n(&j->failed, 1, __ATOMIC_RELAXED);
        }
        j->status[i] = s;
    }
    free(buf);
    __atomic_fetch_add(&j->ok, ok, __ATOMIC_RELAXED);
    return NULL;
}

/* -> the pages done (all of them = every status 0); -2 when a page's row range or a row id is out of bounds (nothing read). */
int64_t l3d_restore_pages_mt(int64_t n, const char **paths, int64_t file_len, const uint8_t *keys32, uint32_t P, uint32_t L,
                             uint32_t row_kv, uint32_t row_idx, uint64_t payload, int64_t hdr, const int64_t *row_from, const int64_t *row_n,
                             const int64_t *slot_at, const int64_t *slots, const uint64_t *kbase, const uint64_t *vbase, uint8_t *idx_dst,
                             int64_t total_rows, int32_t nthreads, int8_t *status) {
    if (n <= 0) return 0;
    if (file_len <= 0 || hdr < 0 || (uint64_t)hdr + payload > (uint64_t)file_len) return -2;
    for (int64_t i = 0; i < n; i++) status[i] = 7;
    for (int64_t i = 0; i < n; i++) {
        if (row_from[i] < 0 || row_n[i] < 0 || row_from[i] + row_n[i] > (int64_t)P || slot_at[i] < 0 || slot_at[i] + row_n[i] > total_rows)
            return -2;
        for (int64_t r = 0; r < row_n[i]; r++)
            if (slots[slot_at[i] + r] < 0) return -2;
    }
    rp_job job = {n, paths, file_len, keys32, P, L, row_kv, row_idx, payload, hdr, row_from, row_n, slot_at, slots, kbase, vbase, idx_dst,
                  total_rows, status, 0, 0, 0};
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 64) nthreads = 64;
    if ((int64_t)nthreads > n) nthreads = (int32_t)n;
    pthread_t tids[64];
    int started[64] = {0};
    for (int32_t t = 1; t < nthreads; t++) started[t] = pthread_create(&tids[t], NULL, rp_worker, &job) == 0;
    rp_worker(&job);           /* a thread that did not start: its share goes to the others (work stealing) */
    for (int32_t t = 1; t < nthreads; t++)
        if (started[t]) pthread_join(tids[t], NULL);
    return job.ok;
}

/* The times of n existing files, one after the other in this order, and only forward: a file that has a later one keeps it (it belongs to another conversation as well). ``fresh``: but one whose time does not say that it is ours
 * gets this one in any case: it has just been written, and its time is that of the writing. status 0 ok, 1 failed. Returns the count of 0. */
int64_t l3d_touch(int64_t n, const char **paths, const int64_t *whens, int8_t *status, int32_t fresh) {
    int64_t ok = 0;
    for (int64_t i = 0; i < n; i++) {
        struct timespec ts[2];
        struct stat st;
        int there = stat(paths[i], &st) == 0;
        times_of(whens[i], ts);
        if (there && ns_of(st.st_mtim) >= whens[i] && !(fresh && ns_of(st.st_atim) != ns_of(st.st_mtim) - L3D_SEC)) status[i] = 0;
        else status[i] = there && utimensat(AT_FDCWD, paths[i], ts, 0) == 0 ? 0 : 1;
        if (!status[i]) ok++;
    }
    return ok;
}

int64_t l3d_unlink(int64_t n, const char **paths, int8_t *status) {
    int64_t ok = 0;
    for (int64_t i = 0; i < n; i++) {
        status[i] = (unlink(paths[i]) == 0 || errno == ENOENT) ? 0 : 1;
        if (!status[i]) ok++;
    }
    return ok;
}

/* Whoever goes through another model's files can be told to leave off (NULL: never): the server ends, and has some seconds for what is not on the disk yet. */
static inline int left_off(const volatile int32_t *stop) { return stop && *stop; }

/* ... those among them nobody has used since ``since`` (ns): status 0 gone, 1 the disk does not let go of it, 2 it is younger and stays, 3 left off before it. Returns the bytes that have gone. */
int64_t l3d_unlink_unused(int64_t n, const char **paths, int64_t since, int8_t *status, const int32_t *stop) {
    int64_t gone = 0;
    for (int64_t i = 0; i < n; i++) {
        struct stat st;
        if (left_off(stop)) { status[i] = 3; continue; }
        if (stat(paths[i], &st) != 0) { status[i] = errno == ENOENT ? 0 : 1; continue; }
        if (ns_of(st.st_mtim) >= since) { status[i] = 2; continue; }
        status[i] = (unlink(paths[i]) == 0 || errno == ENOENT) ? 0 : 1;
        if (!status[i]) gone += (int64_t)st.st_size;
    }
    return gone;
}

static int64_t below(int fd, int depth, int64_t *files, const int32_t *stop) {
    DIR *d = fdopendir(fd);
    if (!d) { close(fd); return 0; }
    int64_t bytes = 0;
    struct dirent *de;
    struct stat st;
    while (!left_off(stop) && (de = readdir(d)) != NULL) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..") || fstatat(dirfd(d), de->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            int sub = depth < 16 ? openat(dirfd(d), de->d_name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW) : -1;
            if (sub >= 0) bytes += below(sub, depth + 1, files, stop);
        } else {
            bytes += (int64_t)st.st_size;
            (*files)++;
        }
    }
    closedir(d);
    return bytes;
}

/* The bytes of all files below a folder, whatever they are (left off: of those it has seen). */
int64_t l3d_bytes_below(const char *dir, int64_t *files, const int32_t *stop) {
    int fd = open(dir, O_RDONLY | O_DIRECTORY);
    *files = 0;
    return fd < 0 ? 0 : below(fd, 0, files, stop);
}

/* ------------------------------------------------------------------------------------------------------- the key index */
typedef struct {
    uint64_t key;   /* 0 = empty; a key of 0 is stored as 1 */
    int64_t when;   /* the file's time (ns) */
    uint32_t pages4k;
} ient;

typedef struct {
    ient *t;
    int64_t cap, mask, count, bytes4k;
} l3d_idx;

static inline uint64_t fix_key(uint64_t k) { return k ? k : 1; }
static inline int64_t slot_of(const l3d_idx *x, uint64_t k) { return (int64_t)((k * 0x9E3779B97F4A7C15ull) >> 11) & x->mask; }

void *l3d_idx_new(int64_t cap_pow2) {
    if (cap_pow2 < 1024 || (cap_pow2 & (cap_pow2 - 1))) return NULL;
    l3d_idx *x = (l3d_idx *)calloc(1, sizeof(l3d_idx));
    if (!x) return NULL;
    x->t = (ient *)calloc((size_t)cap_pow2, sizeof(ient));
    if (!x->t) { free(x); return NULL; }
    x->cap = cap_pow2;
    x->mask = cap_pow2 - 1;
    return x;
}

void l3d_idx_free(void *h) {
    l3d_idx *x = (l3d_idx *)h;
    if (!x) return;
    free(x->t);
    free(x);
}

int64_t l3d_idx_count(void *h) { return ((l3d_idx *)h)->count; }
int64_t l3d_idx_bytes(void *h) { return ((l3d_idx *)h)->bytes4k * 4096; }
int64_t l3d_idx_cap(void *h) { return ((l3d_idx *)h)->cap; }

/* put (insert or update size / time). Returns the number newly inserted; -1 when the table is full beyond 7/8. */
int64_t l3d_idx_put(void *h, int64_t n, const uint64_t *keys, const int64_t *bytes, const int64_t *whens) {
    l3d_idx *x = (l3d_idx *)h;
    int64_t added = 0;
    for (int64_t i = 0; i < n; i++) {
        uint64_t k = fix_key(keys[i]);
        int64_t s = slot_of(x, k);
        while (x->t[s].key && x->t[s].key != k) s = (s + 1) & x->mask;
        uint32_t p4 = (uint32_t)((bytes[i] + 4095) / 4096);
        if (x->t[s].key == k) {
            x->bytes4k += (int64_t)p4 - (int64_t)x->t[s].pages4k;
            x->t[s].pages4k = p4;
            x->t[s].when = whens[i];
            continue;
        }
        if ((x->count + 1) * 8 > x->cap * 7) return -1;
        x->t[s].key = k;
        x->t[s].pages4k = p4;
        x->t[s].when = whens[i];
        x->count++;
        x->bytes4k += p4;
        added++;
    }
    return added;
}

/* out[i] = 1 present, 0 absent. Returns the count present. */
int64_t l3d_idx_has(void *h, int64_t n, const uint64_t *keys, int8_t *out) {
    l3d_idx *x = (l3d_idx *)h;
    int64_t c = 0;
    for (int64_t i = 0; i < n; i++) {
        uint64_t k = fix_key(keys[i]);
        int64_t s = slot_of(x, k);
        while (x->t[s].key && x->t[s].key != k) s = (s + 1) & x->mask;
        out[i] = x->t[s].key == k;
        c += out[i];
    }
    return c;
}

/* the leading run of present keys (the chain from its root): the count of keys[0..run) present. */
int64_t l3d_idx_run(void *h, int64_t n, const uint64_t *keys) {
    l3d_idx *x = (l3d_idx *)h;
    for (int64_t i = 0; i < n; i++) {
        uint64_t k = fix_key(keys[i]);
        int64_t s = slot_of(x, k);
        while (x->t[s].key && x->t[s].key != k) s = (s + 1) & x->mask;
        if (x->t[s].key != k) return i;
    }
    return n;
}

/* The present keys get the times ``whens``. ``forward`` != 0: only where that is later -- a page that belongs to several conversations keeps the time of the one that needs it longest.
 * Returns the count that changed. */
int64_t l3d_idx_set(void *h, int64_t n, const uint64_t *keys, const int64_t *whens, int32_t forward) {
    l3d_idx *x = (l3d_idx *)h;
    int64_t c = 0;
    for (int64_t i = 0; i < n; i++) {
        uint64_t k = fix_key(keys[i]);
        int64_t s = slot_of(x, k);
        while (x->t[s].key && x->t[s].key != k) s = (s + 1) & x->mask;
        if (x->t[s].key != k || (forward ? x->t[s].when >= whens[i] : x->t[s].when == whens[i])) continue;
        x->t[s].when = whens[i];
        c++;
    }
    return c;
}

/* delete with backward shift (no tombstones). Returns the count removed. */
int64_t l3d_idx_del(void *h, int64_t n, const uint64_t *keys) {
    l3d_idx *x = (l3d_idx *)h;
    int64_t c = 0;
    for (int64_t i = 0; i < n; i++) {
        uint64_t k = fix_key(keys[i]);
        int64_t s = slot_of(x, k);
        while (x->t[s].key && x->t[s].key != k) s = (s + 1) & x->mask;
        if (x->t[s].key != k) continue;
        x->bytes4k -= x->t[s].pages4k;
        x->count--;
        c++;
        int64_t hole = s, j = s;
        for (;;) {
            j = (j + 1) & x->mask;
            if (!x->t[j].key) break;
            int64_t home = slot_of(x, x->t[j].key);
            /* move j into the hole when its home lies cyclically at or before the hole */
            int64_t dh = (hole - home) & x->mask, dj = (j - home) & x->mask;
            if (dh < dj) {
                x->t[hole] = x->t[j];
                hole = j;
            }
        }
        x->t[hole].key = 0;
        x->t[hole].pages4k = 0;
        x->t[hole].when = 0;
    }
    return c;
}

typedef struct {
    int64_t when;
    uint64_t key;
} aged;

static int cmp_aged(const void *a, const void *b) {
    const aged *x = (const aged *)a, *y = (const aged *)b;
    return (x->when > y->when) - (x->when < y->when);
}

/* the ``want`` oldest entries: keys and times out, returns the count. All that are as old as the last of them come with it, as many as ``cap`` allows: they are one section and go together. One
 * pass + one sort. */
int64_t l3d_idx_oldest(void *h, int64_t want, int64_t cap, uint64_t *out_keys, int64_t *out_whens) {
    l3d_idx *x = (l3d_idx *)h;
    if (want <= 0 || x->count == 0) return 0;
    aged *all = (aged *)malloc(sizeof(aged) * (size_t)x->count);
    if (!all) return 0;
    int64_t m = 0;
    for (int64_t s = 0; s < x->cap; s++)
        if (x->t[s].key) all[m++] = (aged){x->t[s].when, x->t[s].key};
    qsort(all, (size_t)m, sizeof(aged), cmp_aged);
    int64_t k = want < m ? want : m;
    while (k < m && k < cap && all[k].when == all[k - 1].when) k++;
    for (int64_t i = 0; i < k; i++) {
        out_whens[i] = all[i].when;
        out_keys[i] = all[i].key;
    }
    free(all);
    return k;
}

/* ------------------------------------------------------------------------------------------------------------ census */
static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

/* One walk of <dir>/<xx>/<16 hex><suffix> into the index: key = the 16 hex digits (the first 64 bits of the page's SHA-256 chain
 * hash; the file's header carries all 256 bits and the reader compares them, so a 64-bit collision is a refused read, never a
 * wrong page). Nothing else in there is ours: no file of another name, and nothing behind a link. A page half written
 * (``<16 hex><suffix>.part``, a crash's leftover) is removed; with ``parts_removed`` NULL it stays (another server may be at it).
 * Returns the files indexed, -1 when the table filled, -2 when it was left off. */
int64_t l3d_census(void *h, const char *dir, const char *suffix, int64_t *parts_removed, const int32_t *stop) {
    size_t sl = strlen(suffix);
    int64_t n = 0;
    if (parts_removed) *parts_removed = 0;
    DIR *top = opendir(dir);
    if (!top) return 0;
    struct dirent *de;
    while ((de = readdir(top)) != NULL) {
        if (left_off(stop)) { closedir(top); return -2; }
        if (strlen(de->d_name) != 2 || hexval(de->d_name[0]) < 0 || hexval(de->d_name[1]) < 0) continue;
        int dfd = openat(dirfd(top), de->d_name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        DIR *d = dfd < 0 ? NULL : fdopendir(dfd);
        if (!d) { if (dfd >= 0) close(dfd); continue; }
        struct dirent *fe;
        while ((fe = readdir(d)) != NULL) {
            const char *nm = fe->d_name;
            if (strlen(nm) < 16 + sl || strncmp(nm + 16, suffix, sl) != 0) continue;
            uint64_t k = 0;
            int bad = 0;
            for (int i = 0; i < 16; i++) {
                int v = hexval(nm[i]);
                if (v < 0) { bad = 1; break; }
                k = (k << 4) | (uint64_t)v;
            }
            if (bad) continue;
            if (nm[16 + sl]) {
                if (parts_removed && !strcmp(nm + 16 + sl, ".part") && unlinkat(dfd, nm, 0) == 0) (*parts_removed)++;
                continue;
            }
            struct stat st;
            if (fstatat(dfd, nm, &st, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(st.st_mode)) continue;
            int64_t b = (int64_t)st.st_size, mt = time_of(&st);
            if (l3d_idx_put(h, 1, &k, &b, &mt) < 0) {
                closedir(d);
                closedir(top);
                return -1;
            }
            n++;
        }
        closedir(d);
    }
    closedir(top);
    return n;
}

/* ------------------------------------------------------------------------------- the files of a store of the file backend */
/* What lies in <dir>/<xx>/ (HiCacheFile: ``<64 hex><rest>``, the hash of a page and what the file holds of it), a file each: the hash, which of the ``rests`` stands behind it, the file's time (:c:func:`time_of`) and its size.
 * A name that begins with no hash has the rest -1, and so has one that is still being written. */
#define L3D_RESTS 1024
typedef struct {
    int64_t n, cap;
    char *hash;                                                          /* 64 a file, no end mark */
    int32_t *rest;
    int64_t *when, *size;
    char *rests[L3D_RESTS];
    int32_t n_rests;
} l3d_list;

void l3d_list_free(void *h) {
    l3d_list *x = (l3d_list *)h;
    if (!x) return;
    for (int32_t i = 0; i < x->n_rests; i++) free(x->rests[i]);
    free(x->hash); free(x->rest); free(x->when); free(x->size); free(x);
}

static int32_t rest_of(l3d_list *x, const char *nm) {
    for (int i = 0; i < 64; i++) if (hexval(nm[i]) < 0) return -1;       /* (the end mark is none either) */
    const char *r = nm + 64;
    if (strstr(r, ".tmp.") || strstr(r, ".part")) return -1;
    for (int32_t i = 0; i < x->n_rests; i++) if (!strcmp(x->rests[i], r)) return i;
    if (x->n_rests == L3D_RESTS || !(x->rests[x->n_rests] = strdup(r))) return -1;
    return x->n_rests++;
}

static int list_add(l3d_list *x, const char *nm, const struct stat *st) {
    if (x->n == x->cap) {
        int64_t cap = x->cap ? 2 * x->cap : 1 << 14;
        void *a = realloc(x->hash, (size_t)cap * 64), *b, *c, *d;
        if (a) x->hash = a;
        if ((b = realloc(x->rest, (size_t)cap * sizeof *x->rest))) x->rest = b;
        if ((c = realloc(x->when, (size_t)cap * sizeof *x->when))) x->when = c;
        if ((d = realloc(x->size, (size_t)cap * sizeof *x->size))) x->size = d;
        if (!a || !b || !c || !d) return -1;
        x->cap = cap;
    }
    int32_t r = rest_of(x, nm);
    if (r < 0) memset(x->hash + 64 * x->n, '0', 64);
    else memcpy(x->hash + 64 * x->n, nm, 64);
    x->rest[x->n] = r;
    x->when[x->n] = time_of(st);
    x->size[x->n++] = (int64_t)st->st_size;
    return 0;
}

/* -> the list (:c:func:`l3d_list_get`, :c:func:`l3d_list_free`), NULL when it was left off or there is no memory for it. */
void *l3d_list_new(const char *dir, const int32_t *stop) {
    l3d_list *x = calloc(1, sizeof *x);
    DIR *top = x ? opendir(dir) : NULL;
    struct dirent *de, *fe;
    struct stat st;
    int bad = !x;
    while (!bad && top && (de = readdir(top)) != NULL) {
        if (left_off(stop)) { bad = 1; break; }
        if (strlen(de->d_name) != 2 || de->d_name[0] == '.') continue;
        int fd = openat(dirfd(top), de->d_name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
        DIR *d = fd < 0 ? NULL : fdopendir(fd);
        if (!d) { if (fd >= 0) close(fd); continue; }
        while (!bad && (fe = readdir(d)) != NULL)
            if (fe->d_name[0] != '.' && fstatat(dirfd(d), fe->d_name, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(st.st_mode)) bad = list_add(x, fe->d_name, &st) != 0;
        closedir(d);
    }
    if (top) closedir(top);
    if (bad) { l3d_list_free(x); return NULL; }
    return x;
}

int64_t l3d_list_n(void *h) { return ((l3d_list *)h)->n; }
/* What stands behind the hash in the names of rest ``i``; NULL: there are no more. */
const char *l3d_list_rest(void *h, int32_t i) { l3d_list *x = (l3d_list *)h; return i < x->n_rests ? x->rests[i] : NULL; }
void l3d_list_get(void *h, char *hash, int32_t *rest, int64_t *when, int64_t *size) {
    l3d_list *x = (l3d_list *)h;
    if (!x->n) return;
    memcpy(hash, x->hash, (size_t)x->n * 64);
    memcpy(rest, x->rest, (size_t)x->n * sizeof *rest);
    memcpy(when, x->when, (size_t)x->n * sizeof *when);
    memcpy(size, x->size, (size_t)x->n * sizeof *size);
}

/* Files from before anybody said when their conversation was last used (:c:func:`times_of`): one that was used later than its own time says gets that later one, without the sign that it is ours. Returns how many. */
int64_t l3d_age(int64_t n, const char **paths, const int64_t *whens) {
    int64_t set = 0;
    for (int64_t i = 0; i < n; i++) {
        struct stat st;
        if (stat(paths[i], &st) != 0 || ns_of(st.st_atim) == ns_of(st.st_mtim) - L3D_SEC || ns_of(st.st_mtim) >= whens[i]) continue;
        struct timespec t = {(time_t)(whens[i] / L3D_SEC), (long)(whens[i] % L3D_SEC)}, ts[2] = {t, t};
        if (utimensat(AT_FDCWD, paths[i], ts, 0) == 0) set++;
    }
    return set;
}
