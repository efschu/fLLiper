/* #1402: batched page I/O for the HiCache file backend.
 *
 * WHY C. Every os.* call in Python releases and re-acquires the GIL, and in a
 * scheduler process whose main thread is busy the re-acquire waits up to the
 * interpreter's switch interval (5 ms by default). Measured 2026-09-15 against
 * boot xsn133's store: a page read of six syscalls costs 13 us alone and
 * 20.6 ms beside a busy Python thread. One ctypes call releases the GIL ONCE
 * for a whole batch, so 128 pages cost one hand-off instead of ~800.
 *
 * Both entry points are plain loops over plain syscalls; nothing here decides
 * anything about keys, windows or readability -- that stays in Python.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/xattr.h>
#include <unistd.h>

#include "crc32c.h"

/* To read, and nothing else: a file's two times say when its conversation was last used (l3d.c, times_of), and a file system that notes reads would write over one of them. Only the owner may ask for that; where he may not, it is
 * read the ordinary way. */
static int pio_open_read(const char *path, int flags) {
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOATIME | flags);
    return fd < 0 && errno == EPERM ? open(path, O_RDONLY | O_CLOEXEC | flags) : fd;
}

/* ---------------------------------------------------------------------------
 * PAGE-SUM (qwen-1226): a page that comes back from the disk is the page that was written.
 *
 * WHY. A recurrent state has a checksum in a file beside it (L3-CSUM, hicache_storage.py); the K/V and index pages had none. One wrong byte of
 * them on the disk, on the way or in a mixed-up file is no error for anybody: the prompt is continued from numbers it never had, and the answer is
 * wrong. The store of the Mistral models has a header for this (formhp_l3d.py); a header here would change every page's size, and with it who may
 * share the store, and a second file a page would double the files.
 *
 * WHAT. An attribute of the file, ``user.flliper.sum``: crc32c of its bytes, their number, a hash of the file's own name. It is set on the part file,
 * so it is there when the page is published, and goes where the file goes. On XFS it lies in the inode, which every read opens anyway (0.5 us, no
 * block more). Size and bytes of a page are those of before: an older server reads it, and a page of an older server is read and counted (``bare``).
 *
 * WHO CHECKS. The thread that read the page, before anybody is told that it came: 811 008 bytes at some 8 GB/s, 0.1 ms, on as many threads as read.
 * Wrong bytes, another number of them or another page's name: status 5, and the caller treats the page as one that is not there. A read past the page
 * cache that is wrong is read once more the ordinary way first: then it is known whether the disk or the way is at fault.
 *
 * WHICH. Pages of fewer than ``pio_sum_below`` bytes (hicache_sum_set; 0 = switched off) that are written, or read, whole and in one piece. A page put
 * together by several writers has no sum, a read of a part of one is not checked (``part``).
 * ------------------------------------------------------------------------- */
#define PIO_SUM_NAME "user.flliper.sum"
#define PIO_SUM_MAGIC 0x314D5553u /* "SUM1" */
typedef struct {
    uint32_t magic, crc;
    uint64_t total, name;
} pio_sum;
enum { PIO_SUM_SET = 0, PIO_SUM_UNSET, PIO_SUM_RIGHT, PIO_SUM_BARE, PIO_SUM_WRONG, PIO_SUM_AGAIN, PIO_SUM_PART, PIO_SUM_COUNTS };
static int64_t pio_sum_below = 0;
static int64_t pio_sum_n[PIO_SUM_COUNTS];

/* FORMHP-L3-RETURN: the numbers of the request this thread reads for, counted besides (PIO_SUM_COUNTS of them); NULL = for nobody. The threads a read is shared out among count for whom their caller reads. */
static __thread int64_t *pio_sum_mine;
void hicache_sum_mine(int64_t *mine) { pio_sum_mine = mine; }

static void pio_sum_note(int which) {
    __atomic_fetch_add(&pio_sum_n[which], 1, __ATOMIC_RELAXED);
    if (pio_sum_mine) __atomic_fetch_add(&pio_sum_mine[which], 1, __ATOMIC_RELAXED);
}

/* Pages of fewer bytes than this carry a sum and are checked, from the next call on; 0 = none. */
void hicache_sum_set(int64_t below) { __atomic_store_n(&pio_sum_below, below, __ATOMIC_RELAXED); }

/* since the library was loaded: sums set / pages the filesystem took none for / read and right / read, without one / read and wrong / wrong past the
 * page cache and right the ordinary way / parts read */
int64_t hicache_sum_counts(int64_t *out, int64_t n) {
    for (int64_t i = 0; i < n && i < PIO_SUM_COUNTS; i++) out[i] = __atomic_load_n(&pio_sum_n[i], __ATOMIC_RELAXED);
    return PIO_SUM_COUNTS;
}

/* FNV-1a over the last part of the path: a page's file is named after its key */
uint64_t hicache_sum_name(const char *path) {
    const char *p = strrchr(path, '/');
    uint64_t h = 0xcbf29ce484222325ull;
    for (p = p ? p + 1 : path; *p; p++) h = (h ^ (uint8_t)*p) * 0x100000001b3ull;
    return h;
}

/* the extents are the page, front to back */
static int pio_whole(int64_t k, const int64_t *ext_off, const int64_t *ext_len, int64_t total) {
    int64_t at = 0;
    for (int64_t j = 0; j < k; j++) {
        if (ext_off[j] != at) return 0;
        at += ext_len[j];
    }
    return at == total && total > 0;
}

static int pio_sum_wanted(int64_t total) {
    int64_t below = __atomic_load_n(&pio_sum_below, __ATOMIC_RELAXED);
    return below > 0 && total < below;
}

/* on the part file, before it is published: ``bytes`` = the page, ``whole`` or a part of it. A filesystem without attributes: the page goes without. A page that gets none must not show one, either: a part file is taken over
 * from a writer that did not get as far as the rename. */
static void pio_sum_put(int fd, const char *final_path, const uint8_t *bytes, int64_t total, int whole) {
    if (!whole || !pio_sum_wanted(total)) {
        (void)fremovexattr(fd, PIO_SUM_NAME);
        return;
    }
    pio_sum s = {PIO_SUM_MAGIC, crc32c_of(bytes, total, 0), (uint64_t)total, hicache_sum_name(final_path)};
    pio_sum_note(fsetxattr(fd, PIO_SUM_NAME, &s, sizeof s, 0) == 0 ? PIO_SUM_SET : PIO_SUM_UNSET);
}

/* 1 = these are the bytes that were written, or nobody can say; 0 = they are not. ``name`` = hicache_sum_name of the page that was asked for. */
static int pio_sum_right(int fd, uint64_t name, const uint8_t *bytes, int64_t total) {
    pio_sum s;
    ssize_t r = fgetxattr(fd, PIO_SUM_NAME, &s, sizeof s);
    if (r != (ssize_t)sizeof s || s.magic != PIO_SUM_MAGIC) {
        pio_sum_note(PIO_SUM_BARE);
        return 1;
    }
    if (s.total != (uint64_t)total || s.name != name || s.crc != crc32c_of(bytes, total, 0)) return 0;
    pio_sum_note(PIO_SUM_RIGHT);
    return 1;
}

/* FORMHP-L2-ROOM: may the page in host RAM go because this file is there? Then nobody has the bytes any more that could speak against the file, so a read of it has to be able to tell: it is as long as a page, and it has a sum. Nothing
 * of the page itself is read here. status[i]: 0 it can tell, 1 it has no sum (a page from before there were any), 2 there is no such file, 3 the filesystem takes none, 4 it is no page: another length. Returns how many can tell. */
int64_t hicache_sum_files(int64_t n, const char **paths, int64_t total, int8_t *status) {
    int64_t can = 0;
    for (int64_t i = 0; i < n; i++) {
        struct stat st;
        pio_sum s;
        if (stat(paths[i], &st) != 0) {
            status[i] = 2;
        } else if ((int64_t)st.st_size != total) {
            status[i] = 4;
        } else {
            ssize_t r = getxattr(paths[i], PIO_SUM_NAME, &s, sizeof s);
            if (r < 0 && errno == ENOTSUP) status[i] = 3;
            else status[i] = !(r == (ssize_t)sizeof s && s.magic == PIO_SUM_MAGIC && s.total == (uint64_t)total && s.name == hicache_sum_name(paths[i]));
        }
        can += status[i] == 0;
    }
    return can;
}

/* sizes[i] = st_size of paths[i], or -1 when it cannot be stat'ed.
 * Returns the number of paths found. */
int64_t hicache_stat_sizes(int64_t n, const char **paths, int64_t *sizes) {
    struct stat st;
    int64_t found = 0;
    for (int64_t i = 0; i < n; i++) {
        if (stat(paths[i], &st) == 0) {
            sizes[i] = (int64_t)st.st_size;
            found++;
        } else {
            sizes[i] = -1;
        }
    }
    return found;
}

/* WAKEEXT-1023 (write path, qwen-schreibpfad-stat-1023): bump the mtime of n EXISTING page files in one call --
 * the LRU recency the sibling eviction owner reads (LRUFileEvictor._touch_mtime), without one Python os.utime
 * (one GIL hand-off) per page. status[i]: 0 ok, 1 failed (missing / read-only; best effort like the Python touch).
 * Returns the number touched. */
int64_t hicache_touch_paths(int64_t n, const char **paths, int8_t *status) {
    int64_t ok = 0;
    for (int64_t i = 0; i < n; i++) {
        if (utimensat(AT_FDCWD, paths[i], NULL, 0) == 0) {
            status[i] = 0;
            ok++;
        } else {
            status[i] = 1;
        }
    }
    return ok;
}

/* Read the extents of n canonical blobs into n caller buffers.
 *
 * For page i: expect_total[i] >= 0 demands that exact file size (a blob of
 * another width is refused, status 2); n_ext[i] extents follow in ext_off /
 * ext_len (flattened over all pages, in page order) and land back to back in
 * out[i]. touch != 0 bumps the mtime through the open fd (the LRU recency the
 * evictor's sibling owner reads). status[i]: 0 ok, 1 missing, 2 size
 * mismatch, 3 short read, 4 other error, 5 not the bytes that were written
 * (PAGE-SUM). Returns the number of ok pages. */
static int8_t pio_read_one(const char *path, int64_t expect_total, int64_t k,
                           const int64_t *ext_off, const int64_t *ext_len, uint8_t *out,
                           int32_t touch) {
    int8_t s = 0;
    int fd = pio_open_read(path, 0);
    if (fd < 0)
        return (errno == ENOENT) ? 1 : 4;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        s = 4;
    } else if (expect_total >= 0 && (int64_t)st.st_size != expect_total) {
        s = 2;
    } else {
        int64_t taken = 0;
        for (int64_t j = 0; j < k && s == 0; j++) {
            int64_t off = ext_off[j], len = ext_len[j], got = 0;
            while (got < len) {
                ssize_t r = pread(fd, out + taken + got, (size_t)(len - got),
                                  (off_t)(off + got));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    s = 4;
                    break;
                }
                if (r == 0) {
                    s = 3;
                    break;
                }
                got += r;
            }
            taken += len;
        }
        if (s == 0 && pio_sum_wanted((int64_t)st.st_size)) {
            if (!pio_whole(k, ext_off, ext_len, (int64_t)st.st_size)) {
                pio_sum_note(PIO_SUM_PART);
            } else if (!pio_sum_right(fd, hicache_sum_name(path), out, (int64_t)st.st_size)) {
                pio_sum_note(PIO_SUM_WRONG);
                s = 5;
            }
        }
        if (s == 0 && touch) {
            struct timespec ts[2] = {{0, UTIME_NOW}, {0, UTIME_NOW}};
            (void)futimens(fd, ts);
        }
    }
    close(fd);
    return s;
}

/* ---------------------------------------------------------------------------
 * L3-DIRECT (qwen-1225): the same page read past the page cache.
 *
 * WHY. A buffered read has to find a page-cache page for every 4 KiB it brings,
 * on a host whose RAM is full of the model, and it pushes other memory out for
 * bytes that are copied into the arena once and never looked at again there.
 * The store of the Mistral models reads this way, at 2.0 to 2.5 GB/s; the
 * Qwen's conversations came back on the same host at 0.57 and 0.62 GB/s (1 567
 * and 2 751 pages). How much of that is the page cache is not measured: most
 * went into calls made once a page AROUND the read (hicache_storage.py,
 * L3-ONE-CALL). The fill's line in the log says GB/s= and direct=; the switch
 * FLLIPER_HICACHE_L3_READ_DIRECT turns while the server runs.
 *
 * HOW. Its way (l3d.c read_one / l3d_restore_pages_mt, after Basalt's
 * read_parts, MIT): O_DIRECT, an aligned target in place, any other through an
 * aligned buffer of the reader's own. Offsets and lengths may be odd, a file
 * may end inside a block: what is read is the blocks around, what is copied is
 * the extent.
 *
 * NEVER A PAGE LESS. A filesystem that refuses O_DIRECT (at open or at the
 * read), a read that ends early and a reader without its buffer take
 * pio_read_one for that page: its status is the page's. *direct = 1 only for a
 * page that came this way.
 * ------------------------------------------------------------------------- */
#define PIO_BLOCK 4096
#define PIO_DIRECT_BUF (4 << 20)

/* 0 = all of [off, off + len) is in dst, 3 = the file ended before, -errno */
static int pio_direct_extent(int fd, int64_t off, int64_t len, uint8_t *dst, uint8_t *buf) {
    int64_t end = off + len, at = off;
    if (len <= 0) return 0;
    if (((((uintptr_t)dst) | (uintptr_t)off | (uintptr_t)len) % PIO_BLOCK) == 0) {
        while (at < end) {
            ssize_t r = pread(fd, dst + (at - off), (size_t)(end - at), (off_t)at);
            if (r < 0) {
                if (errno == EINTR) continue;
                return -errno;
            }
            if (r == 0) return 3;
            at += r;
        }
        return 0;
    }
    at = off - off % PIO_BLOCK;
    while (at < end) {
        int64_t want = end - at;
        want = (want + PIO_BLOCK - 1) / PIO_BLOCK * PIO_BLOCK;
        if (want > PIO_DIRECT_BUF) want = PIO_DIRECT_BUF;
        ssize_t r = pread(fd, buf, (size_t)want, (off_t)at);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        int64_t lo = at > off ? at : off, hi = at + r < end ? at + r : end;
        if (hi > lo) memcpy(dst + (lo - off), buf + (lo - at), (size_t)(hi - lo));
        if (at + r >= end) return 0;
        if (r == 0 || r % PIO_BLOCK) return 3;   /* the file ends here */
        at += r;
    }
    return 0;
}

static int8_t pio_read_one_direct(const char *path, int64_t expect_total, int64_t k,
                                  const int64_t *ext_off, const int64_t *ext_len, uint8_t *out,
                                  int32_t touch, uint8_t *buf, int8_t *direct) {
    *direct = 0;
    int fd = buf ? pio_open_read(path, O_DIRECT) : -1;
    if (fd < 0) return pio_read_one(path, expect_total, k, ext_off, ext_len, out, touch);
    struct stat st;
    int rc = fstat(fd, &st) != 0 ? -errno : 0;
    if (rc == 0 && expect_total >= 0 && (int64_t)st.st_size != expect_total) {
        close(fd);
        return 2;
    }
    int64_t taken = 0;
    for (int64_t j = 0; j < k && rc == 0; j++) {
        rc = pio_direct_extent(fd, ext_off[j], ext_len[j], out + taken, buf);
        taken += ext_len[j];
    }
    int wrong = 0;
    if (rc == 0 && pio_sum_wanted((int64_t)st.st_size)) {
        if (!pio_whole(k, ext_off, ext_len, (int64_t)st.st_size)) pio_sum_note(PIO_SUM_PART);
        else wrong = !pio_sum_right(fd, hicache_sum_name(path), out, (int64_t)st.st_size);
    }
    if (rc == 0 && !wrong && touch) {
        struct timespec ts[2] = {{0, UTIME_NOW}, {0, UTIME_NOW}};
        (void)futimens(fd, ts);
    }
    close(fd);
    if (wrong) {   /* once more, the ordinary way: its word counts */
        int8_t s = pio_read_one(path, expect_total, k, ext_off, ext_len, out, touch);
        if (s == 0) pio_sum_note(PIO_SUM_AGAIN);
        return s;
    }
    if (rc != 0) return pio_read_one(path, expect_total, k, ext_off, ext_len, out, touch);
    *direct = 1;
    return 0;
}

int64_t hicache_read_pages(int64_t n, const char **paths, const int64_t *expect_total,
                           const int64_t *n_ext, const int64_t *ext_off,
                           const int64_t *ext_len, uint8_t **out, int32_t touch,
                           int8_t *status) {
    int64_t ok = 0, e = 0;
    for (int64_t i = 0; i < n; i++) {
        int64_t k = n_ext[i];
        int8_t s = pio_read_one(paths[i], expect_total[i], k, ext_off + e, ext_len + e, out[i], touch);
        status[i] = s;
        if (s == 0) ok++;
        e += k;
    }
    return ok;
}

/* ---------------------------------------------------------------------------
 * STOREREAD-1023: the same page reads on nthreads C threads in ONE call.
 *
 * Boot 15 of the 27B duo line (1023_114625, P PP0): L3 -> L2
 * fills of 1024 pages took 3.2-5.1 s (200-316 pages/s, 6-10 MB/s) while the
 * disk gives 38.7k pages/s cold to the same reader (storeread probe, 1023).
 * Every return from a ctypes call into Python re-acquires the GIL; beside a
 * busy Python thread (the scheduler loop, the background L3 evictor) each
 * re-acquire waits up to the switch interval. The pool path returned to
 * Python after every 16 pages on each of 16 threads (plus a per-page Python
 * os.stat in the caller). Here the whole batch is read by C threads that pull
 * page indices from one atomic counter; Python is re-entered once. ``done``
 * (optional) counts finished pages, so a Python caller can report the read's
 * progress (the S23 JOIN-IDLE witness) only when bytes actually moved.
 * ------------------------------------------------------------------------- */
#include <pthread.h>

typedef struct {
    int64_t n;
    const char **paths;
    const int64_t *expect_total;
    const int64_t *n_ext;
    const int64_t *ext_start;
    const int64_t *ext_off;
    const int64_t *ext_len;
    uint8_t **out;
    int32_t touch;
    int8_t *status;
    int64_t next;
    int64_t ok;
    int64_t *done;
    int8_t *direct;   /* NULL = buffered; else L3-DIRECT, one flag a page */
    int64_t *mine;    /* pio_sum_mine of the calling thread */
} pio_mt_job;

static void *pio_mt_worker(void *arg) {
    pio_mt_job *j = (pio_mt_job *)arg;
    int64_t ok = 0;
    uint8_t *buf = NULL;   /* (its pages come into being where an extent needs them) */
    pio_sum_mine = j->mine;
    if (j->direct && posix_memalign((void **)&buf, PIO_BLOCK, PIO_DIRECT_BUF) != 0) buf = NULL;
    for (;;) {
        int64_t i = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED);
        if (i >= j->n) break;
        int64_t e = j->ext_start[i];
        int8_t s = j->direct
            ? pio_read_one_direct(j->paths[i], j->expect_total[i], j->n_ext[i], j->ext_off + e,
                                  j->ext_len + e, j->out[i], j->touch, buf, &j->direct[i])
            : pio_read_one(j->paths[i], j->expect_total[i], j->n_ext[i], j->ext_off + e,
                           j->ext_len + e, j->out[i], j->touch);
        j->status[i] = s;
        if (s == 0) ok++;
        if (j->done) __atomic_fetch_add(j->done, 1, __ATOMIC_RELAXED);
    }
    free(buf);
    __atomic_fetch_add(&j->ok, ok, __ATOMIC_RELAXED);
    return NULL;
}

/* direct == NULL: buffered; else L3-DIRECT with direct[i] = 1 for every page that came past the page cache. */
int64_t hicache_read_pages_direct_mt(int64_t n, const char **paths, const int64_t *expect_total,
                                     const int64_t *n_ext, const int64_t *ext_off,
                                     const int64_t *ext_len, uint8_t **out, int32_t touch,
                                     int8_t *status, int32_t nthreads, int64_t *done, int8_t *direct) {
    if (n <= 0) return 0;
    int64_t *ext_start = (int64_t *)malloc(sizeof(int64_t) * (size_t)n);
    if (direct) memset(direct, 0, (size_t)n);
    if (!ext_start) return hicache_read_pages(n, paths, expect_total, n_ext, ext_off, ext_len, out, touch, status);
    int64_t e = 0;
    for (int64_t i = 0; i < n; i++) {
        ext_start[i] = e;
        e += n_ext[i];
        status[i] = 4;
    }
    pio_mt_job job = {n, paths, expect_total, n_ext, ext_start, ext_off, ext_len, out, touch, status, 0, 0, done, direct, pio_sum_mine};
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 64) nthreads = 64;
    if ((int64_t)nthreads > n) nthreads = (int32_t)n;
    pthread_t tids[64];
    int started = 0;
    for (int t = 1; t < nthreads; t++) {
        if (pthread_create(&tids[started], NULL, pio_mt_worker, &job) == 0) started++;
    }
    pio_mt_worker(&job); /* the calling thread reads too; a failed create only costs parallelism */
    for (int t = 0; t < started; t++) pthread_join(tids[t], NULL);
    free(ext_start);
    return job.ok;
}

int64_t hicache_read_pages_mt(int64_t n, const char **paths, const int64_t *expect_total,
                              const int64_t *n_ext, const int64_t *ext_off,
                              const int64_t *ext_len, uint8_t **out, int32_t touch,
                              int8_t *status, int32_t nthreads, int64_t *done) {
    return hicache_read_pages_direct_mt(n, paths, expect_total, n_ext, ext_off, ext_len, out, touch, status, nthreads, done, NULL);
}

/* ---------------------------------------------------------------------------
 * Batched canonical extent WRITE: the same protocol as canonical_page_store's
 * write_extents / _open_part_locked, page by page, under one GIL release.
 *
 *   final exists                    -> status 2 (already complete, untouched)
 *   open(part, O_RDWR|O_CREAT) + flock(EX); final exists now -> 2; the fd's
 *     inode must be the path's inode (a writer that renamed it away between
 *     open and lock is detected and the open retried, 8 attempts -> 4)
 *   part not empty: read the marker sidecar and decode it; a missing or
 *     foreign marker (wrong magic/total/bounds) resets the part to 0 bytes
 *   ftruncate(part, total) when its size differs; pwrite each extent
 *   coverage = merge(recorded + written); not full -> write marker -> 1
 *   full -> optional fsync, rename(part, final), unlink(marker) -> 0
 *
 * Marker format (Python: _MARKER_MAGIC + struct "<QH" + count * "<QQ"):
 *   "SGL706\x02" | u64 total | u16 count | count x (u64 lo, u64 hi), LE.
 * ------------------------------------------------------------------------- */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>

#define PIO_MAGIC "SGL706\x02"
#define PIO_MAGIC_LEN 7
#define PIO_MAX_IVALS 4096

typedef struct { int64_t lo, hi; } pio_ival;

static int pio_cmp(const void *a, const void *b) {
    int64_t x = ((const pio_ival *)a)->lo, y = ((const pio_ival *)b)->lo;
    return (x > y) - (x < y);
}

/* sort + merge in place; returns the merged count */
static int64_t pio_merge(pio_ival *v, int64_t n) {
    if (n <= 1) return n;
    qsort(v, (size_t)n, sizeof(pio_ival), pio_cmp);
    int64_t w = 0;
    for (int64_t i = 1; i < n; i++) {
        if (v[i].lo <= v[w].hi) {
            if (v[i].hi > v[w].hi) v[w].hi = v[i].hi;
        } else {
            v[++w] = v[i];
        }
    }
    return w + 1;
}

static void pio_put_u64(uint8_t *p, uint64_t x) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(x >> (8 * i));
}
static uint64_t pio_get_u64(const uint8_t *p) {
    uint64_t x = 0;
    for (int i = 0; i < 8; i++) x |= (uint64_t)p[i] << (8 * i);
    return x;
}

/* decode the marker at `path` into v (capacity cap); -1 = unusable/missing */
static int64_t pio_read_marker(const char *path, int64_t total, pio_ival *v, int64_t cap) {
    int fd = pio_open_read(path, 0);
    if (fd < 0) return -1;
    size_t max = (size_t)(PIO_MAGIC_LEN + 10 + 16 * cap);
    uint8_t *buf = (uint8_t *)malloc(max + 1);
    if (!buf) { close(fd); return -1; }
    ssize_t got = 0, r;
    while ((size_t)got < max + 1) {
        r = read(fd, buf + got, max + 1 - (size_t)got);
        if (r < 0) { if (errno == EINTR) continue; got = -1; break; }
        if (r == 0) break;
        got += r;
    }
    close(fd);
    int64_t n = -1;
    if (got >= PIO_MAGIC_LEN + 10 && memcmp(buf, PIO_MAGIC, PIO_MAGIC_LEN) == 0) {
        uint64_t rec_total = pio_get_u64(buf + PIO_MAGIC_LEN);
        uint64_t count = (uint64_t)buf[PIO_MAGIC_LEN + 8] | ((uint64_t)buf[PIO_MAGIC_LEN + 9] << 8);
        if (rec_total == (uint64_t)total && count <= (uint64_t)cap &&
            (uint64_t)got == (uint64_t)(PIO_MAGIC_LEN + 10) + 16 * count) {
            n = (int64_t)count;
            for (uint64_t i = 0; i < count; i++) {
                const uint8_t *p = buf + PIO_MAGIC_LEN + 10 + 16 * i;
                v[i].lo = (int64_t)pio_get_u64(p);
                v[i].hi = (int64_t)pio_get_u64(p + 8);
                if (!(0 <= v[i].lo && v[i].lo < v[i].hi && v[i].hi <= total)) { n = -1; break; }
            }
        }
    }
    free(buf);
    return n;
}

static int pio_write_marker(const char *path, int64_t total, const pio_ival *v, int64_t n) {
    size_t len = (size_t)(PIO_MAGIC_LEN + 10 + 16 * n);
    uint8_t *buf = (uint8_t *)malloc(len);
    if (!buf) return -1;
    memcpy(buf, PIO_MAGIC, PIO_MAGIC_LEN);
    pio_put_u64(buf + PIO_MAGIC_LEN, (uint64_t)total);
    buf[PIO_MAGIC_LEN + 8] = (uint8_t)(n & 0xff);
    buf[PIO_MAGIC_LEN + 9] = (uint8_t)((n >> 8) & 0xff);
    for (int64_t i = 0; i < n; i++) {
        pio_put_u64(buf + PIO_MAGIC_LEN + 10 + 16 * i, (uint64_t)v[i].lo);
        pio_put_u64(buf + PIO_MAGIC_LEN + 10 + 16 * i + 8, (uint64_t)v[i].hi);
    }
    int rc = 0;
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) rc = -1;
    else {
        size_t done = 0;
        while (done < len) {
            ssize_t w = write(fd, buf + done, len - done);
            if (w < 0) { if (errno == EINTR) continue; rc = -1; break; }
            done += (size_t)w;
        }
        close(fd);
    }
    free(buf);
    return rc;
}

/* open the part locked; 0 ok (fd out), 2 final complete, 4 failed */
static int pio_open_part_locked(const char *part, const char *final_path, int *fd_out) {
    struct stat on_disk, mine;
    for (int attempt = 0; attempt < 8; attempt++) {
        int fd = open(part, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0) return 4;
        if (flock(fd, LOCK_EX) != 0) { close(fd); return 4; }
        if (access(final_path, F_OK) == 0) { flock(fd, LOCK_UN); close(fd); return 2; }
        if (stat(part, &on_disk) != 0) { flock(fd, LOCK_UN); close(fd); continue; }
        if (fstat(fd, &mine) == 0 && on_disk.st_ino == mine.st_ino) { *fd_out = fd; return 0; }
        flock(fd, LOCK_UN);
        close(fd);
    }
    return 4;
}

/* status per page: 0 completed+published, 1 partial (marker written),
 * 2 already complete, 3 payload shape error, 4 io/lock error.
 * Returns the number of pages with status 0 or 1. */
int64_t hicache_write_pages(int64_t n, const char **finals, const char **parts,
                            const char **markers, const int64_t *totals,
                            const int64_t *n_ext, const int64_t *ext_off,
                            const int64_t *ext_len, const uint8_t **payload,
                            int32_t do_fsync, int8_t *status) {
    int64_t ok = 0, e = 0;
    pio_ival *cov = (pio_ival *)malloc(sizeof(pio_ival) * (PIO_MAX_IVALS + 64));
    if (!cov) { for (int64_t i = 0; i < n; i++) status[i] = 4; return 0; }
    for (int64_t i = 0; i < n; i++) {
        int64_t k = n_ext[i], total = totals[i];
        int8_t s = 0;
        int fd = -1;
        if (k > 64) { status[i] = 3; e += k; continue; }
        if (access(finals[i], F_OK) == 0) { status[i] = 2; e += k; continue; }
        int rc = pio_open_part_locked(parts[i], finals[i], &fd);
        if (rc != 0) { status[i] = (int8_t)rc; e += k; continue; }
        struct stat st;
        int64_t ncov = 0;
        if (fstat(fd, &st) != 0) s = 4;
        else {
            if (st.st_size != 0) {
                ncov = pio_read_marker(markers[i], total, cov, PIO_MAX_IVALS);
                if (ncov < 0) { ncov = 0; if (ftruncate(fd, 0) != 0) s = 4; st.st_size = 0; }
            }
            if (s == 0 && st.st_size != total && ftruncate(fd, total) != 0) s = 4;
        }
        int64_t taken = 0;
        for (int64_t j = 0; j < k && s == 0; j++) {
            int64_t off = ext_off[e + j], len = ext_len[e + j], done = 0;
            while (done < len) {
                ssize_t w = pwrite(fd, payload[i] + taken + done, (size_t)(len - done), (off_t)(off + done));
                if (w < 0) { if (errno == EINTR) continue; s = 4; break; }
                done += w;
            }
            taken += len;
            if (s == 0) { cov[ncov].lo = off; cov[ncov].hi = off + len; ncov++; }
        }
        if (s == 0) {
            ncov = pio_merge(cov, ncov);
            int full = (ncov == 1 && cov[0].lo == 0 && cov[0].hi == total);
            if (!full) {
                if (pio_write_marker(markers[i], total, cov, ncov) != 0) s = 4; else s = 1;
            } else {
                pio_sum_put(fd, finals[i], payload[i], total, pio_whole(k, ext_off + e, ext_len + e, total));
                if (do_fsync && fsync(fd) != 0) s = 4;
                else if (rename(parts[i], finals[i]) != 0) s = 4;
                else { if (unlink(markers[i]) != 0 && errno != ENOENT) { /* best effort */ } s = 0; }
            }
        }
        flock(fd, LOCK_UN);
        close(fd);
        status[i] = s;
        if (s == 0 || s == 1) ok++;
        e += k;
    }
    free(cov);
    return ok;
}

/* ---------------------------------------------------------------------------
 * PAGES BY NAME. A store under `root` keeps page `name` in <root>/<shard>/<name>.bin, shard = its first two hex digits, or zz
 * (hicache_storage.page_shard). Who has many names hands them over as they are: no path is put together in Python, whose lock the
 * thread that launches the kernels waits for.
 * ------------------------------------------------------------------------- */
#define PIO_PATH 4096

/* the page's path with `tail` behind it; returns the length up to the shard, -1 = too long */
static int pio_name(char *out, const char *root, const char *name, const char *tail) {
    size_t r = strlen(root);
    while (r > 1 && root[r - 1] == '/') r--;
    int hex = 1;
    for (int i = 0; i < 2 && hex; i++) hex = (name[i] >= '0' && name[i] <= '9') || (name[i] >= 'a' && name[i] <= 'f');
    int n = snprintf(out, PIO_PATH, "%.*s/%.2s/%s.bin%s", (int)r, root, hex ? name : "zz", name, tail);
    return n > 0 && n < PIO_PATH ? (int)r + 3 : -1;
}

/* st_size per page, -1 where there is no such file; returns how many there are */
int64_t hicache_stat_names(int64_t n, const char *root, const char **names, int64_t *sizes) {
    char p[PIO_PATH];
    struct stat st;
    int64_t found = 0;
    for (int64_t i = 0; i < n; i++) {
        sizes[i] = pio_name(p, root, names[i], "") > 0 && stat(p, &st) == 0 ? (int64_t)st.st_size : -1;
        found += sizes[i] >= 0;
    }
    return found;
}

/* hicache_touch_paths by name; returns how many were touched */
int64_t hicache_touch_names(int64_t n, const char *root, const char **names) {
    char p[PIO_PATH];
    int64_t ok = 0;
    for (int64_t i = 0; i < n; i++) ok += pio_name(p, root, names[i], "") > 0 && utimensat(AT_FDCWD, p, NULL, 0) == 0;
    return ok;
}

/* hicache_write_pages for pages of `total` bytes, each whole in payload[i], by name; a shard's folder is made when it is missing.
 * And a look at every file behind its write: when it was written (seconds), and what it occupies on the disk, the larger of its
 * blocks and its length (LRUFileEvictor._allocated_size says why); -1 = it is not there. Returns the pages with status 0. */
int64_t hicache_write_names(int64_t n, const char *root, const char **names, int64_t total, const uint8_t **payload,
                            int32_t do_fsync, int8_t *status, double *mtime, int64_t *occupied) {
    char final_path[PIO_PATH], part[PIO_PATH], marker[PIO_PATH];
    const char *f = final_path, *p = part, *m = marker;
    const int64_t one = 1, zero = 0;
    struct stat st;
    int64_t done = 0;
    for (int64_t i = 0; i < n; i++) {
        status[i] = 4;
        mtime[i] = 0;
        occupied[i] = -1;
        int dir = pio_name(final_path, root, names[i], "");
        if (dir < 0 || pio_name(part, root, names[i], ".part706") < 0 || pio_name(marker, root, names[i], ".slots706") < 0) continue;
        hicache_write_pages(1, &f, &p, &m, &total, &one, &zero, &total, payload + i, do_fsync, status + i);
        if (status[i] == 4) {
            final_path[dir] = 0;
            int made = mkdir(final_path, 0777) == 0 || errno == EEXIST;      /* (another writer may have been first) */
            final_path[dir] = '/';
            if (made) hicache_write_pages(1, &f, &p, &m, &total, &one, &zero, &total, payload + i, do_fsync, status + i);
        }
        done += status[i] == 0;
        if (stat(final_path, &st) != 0) continue;
        int64_t blocks = (int64_t)st.st_blocks * 512, size = (int64_t)st.st_size;
        mtime[i] = (double)st.st_mtim.tv_sec + 1e-9 * (double)st.st_mtim.tv_nsec;
        occupied[i] = blocks > size ? blocks : size;
    }
    return done;
}

/* ---------------------------------------------------------------------------
 * S36 (18.10.) KV-DURCHLAUF: read whole canonical pages out of file
 * descriptors the caller HOLDS (the L3 file was opened when the store read
 * resolved the page; an fd keeps the inode alive even if the L3 LRU unlinks
 * the path meanwhile -- the page is still the page its key names, writers
 * publish by rename). fds[i] may be an O_DIRECT descriptor (XFS): a pread
 * that the kernel refuses for alignment (EINVAL) is repeated through a
 * buffered descriptor of the SAME inode (/proc/self/fd/<fd>), so a misaligned
 * target never fails the page. status[i]: 0 ok, 3 short, 4 error, 5 not
 * the bytes that were written (PAGE-SUM; ``paths``: where the files were
 * opened, NULL = not checked), read a second time before it is said.
 * direct_out[i]: 1 when the page went through O_DIRECT, 0 buffered.
 * ------------------------------------------------------------------------- */
static int pio_pread_full(int fd, uint8_t *dst, int64_t len, int64_t off) {
    int64_t got = 0;
    while (got < len) {
        ssize_t r = pread(fd, dst + got, (size_t)(len - got), (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (r == 0) return 3;
        got += r;
    }
    return 0;
}

/* The bytes of a held file against its sum. 0 = wrong, and wrong again when read a second time, the ordinary way. */
static int pio_fd_right(int fd, uint64_t name, uint8_t *out, int64_t len, int64_t off) {
    struct stat st;
    if (!pio_sum_wanted(len) || fstat(fd, &st) != 0) return 1;
    if (off != 0 || (int64_t)st.st_size != len) {
        pio_sum_note(PIO_SUM_PART);
        return 1;
    }
    if (pio_sum_right(fd, name, out, len)) return 1;
    char p[64];
    snprintf(p, sizeof p, "/proc/self/fd/%d", fd);
    int bfd = pio_open_read(p, 0);
    int right = bfd >= 0 && pio_pread_full(bfd, out, len, 0) == 0 && pio_sum_right(bfd, name, out, len);
    if (bfd >= 0) close(bfd);
    pio_sum_note(right ? PIO_SUM_AGAIN : PIO_SUM_WRONG);
    return right;
}

int64_t hicache_read_fds(int64_t n, const int32_t *fds, const int64_t *offs,
                         const int64_t *lens, uint8_t **out, int8_t *status,
                         int8_t *direct_out, const char **paths) {
    int64_t ok = 0;
    for (int64_t i = 0; i < n; i++) {
        int8_t s = 0, d = 0;
        int fd = fds[i];
        if (fd < 0) { status[i] = 4; direct_out[i] = 0; continue; }
        int fl = fcntl(fd, F_GETFL);
        int is_direct = (fl >= 0) && (fl & O_DIRECT);
        int rc = pio_pread_full(fd, out[i], lens[i], offs[i]);
        if (rc == -EINVAL && is_direct) {
            char p[64];
            snprintf(p, sizeof p, "/proc/self/fd/%d", fd);
            int bfd = pio_open_read(p, 0);
            if (bfd < 0) rc = -errno;
            else { rc = pio_pread_full(bfd, out[i], lens[i], offs[i]); close(bfd); }
        } else if (rc == 0 && is_direct) {
            d = 1;
        }
        if (rc == 3) s = 3; else if (rc != 0) s = 4;
        if (s == 0 && paths && !pio_fd_right(fd, hicache_sum_name(paths[i]), out[i], lens[i], offs[i])) s = 5;
        status[i] = s;
        direct_out[i] = d;
        if (s == 0) ok++;
    }
    return ok;
}

/* L3-ONE-CALL (qwen-1225): the files of a read's disk pages opened in one call, and
 * closed in one. An open or a close a page in Python lets go of the interpreter's
 * lock each time; beside a busy thread it comes back after up to 5 ms.
 * fds[i] = the descriptor, -1 = none (its errno in err[i]); direct[i] = 1 when it is
 * an O_DIRECT one. A filesystem that knows no O_DIRECT gives a buffered one. */
int64_t hicache_open_fds(int64_t n, const char **paths, int32_t want_direct, int32_t *fds,
                         int8_t *direct, int32_t *err) {
    int64_t ok = 0;
    for (int64_t i = 0; i < n; i++) {
        int fd = -1;
        fds[i] = -1; direct[i] = 0; err[i] = 0;
        if (want_direct) {
            fd = pio_open_read(paths[i], O_DIRECT);
            if (fd < 0 && errno != EINVAL && errno != EOPNOTSUPP) { err[i] = errno; continue; }
            direct[i] = fd >= 0;
        }
        if (fd < 0) fd = pio_open_read(paths[i], 0);
        if (fd < 0) { err[i] = errno; continue; }
        fds[i] = fd;
        ok++;
    }
    return ok;
}

int64_t hicache_close_fds(int64_t n, const int32_t *fds) {
    int64_t ok = 0;
    for (int64_t i = 0; i < n; i++) ok += fds[i] >= 0 && close(fds[i]) == 0;
    return ok;
}

/* S36 Soll 2: the canonical extent WRITE of hicache_write_pages, with every
 * extent that is aligned for O_DIRECT (payload address, file offset and
 * length multiples of 4096) written through an O_DIRECT descriptor of the
 * locked part file -- the L2 -> L3 copy bypasses the page cache on XFS. An
 * extent that is not aligned, a filesystem without O_DIRECT (tmpfs: EINVAL at
 * open) or a refused pwrite goes through the buffered descriptor as before.
 * direct_out[i] counts the extents of page i that went direct. */
#define PIO_ALIGN 4096
int64_t hicache_write_pages_direct(int64_t n, const char **finals, const char **parts,
                                   const char **markers, const int64_t *totals,
                                   const int64_t *n_ext, const int64_t *ext_off,
                                   const int64_t *ext_len, const uint8_t **payload,
                                   int32_t do_fsync, int8_t *status, int32_t *direct_out) {
    int64_t ok = 0, e = 0;
    pio_ival *cov = (pio_ival *)malloc(sizeof(pio_ival) * (PIO_MAX_IVALS + 64));
    if (!cov) { for (int64_t i = 0; i < n; i++) { status[i] = 4; direct_out[i] = 0; } return 0; }
    for (int64_t i = 0; i < n; i++) {
        int64_t k = n_ext[i], total = totals[i];
        int8_t s = 0;
        int fd = -1, dfd = -1, dfd_tried = 0;
        direct_out[i] = 0;
        if (k > 64) { status[i] = 3; e += k; continue; }
        if (access(finals[i], F_OK) == 0) { status[i] = 2; e += k; continue; }
        int rc = pio_open_part_locked(parts[i], finals[i], &fd);
        if (rc != 0) { status[i] = (int8_t)rc; e += k; continue; }
        struct stat st;
        int64_t ncov = 0;
        if (fstat(fd, &st) != 0) s = 4;
        else {
            if (st.st_size != 0) {
                ncov = pio_read_marker(markers[i], total, cov, PIO_MAX_IVALS);
                if (ncov < 0) { ncov = 0; if (ftruncate(fd, 0) != 0) s = 4; st.st_size = 0; }
            }
            if (s == 0 && st.st_size != total && ftruncate(fd, total) != 0) s = 4;
        }
        int64_t taken = 0;
        for (int64_t j = 0; j < k && s == 0; j++) {
            int64_t off = ext_off[e + j], len = ext_len[e + j], done = 0;
            const uint8_t *src = payload[i] + taken;
            int aligned = ((((uintptr_t)src) | (uintptr_t)off | (uintptr_t)len) % PIO_ALIGN) == 0 && len > 0;
            if (aligned && !dfd_tried) {
                dfd_tried = 1;
                dfd = open(parts[i], O_WRONLY | O_DIRECT | O_CLOEXEC);
            }
            int use = (aligned && dfd >= 0) ? dfd : fd;
            while (done < len) {
                ssize_t w = pwrite(use, src + done, (size_t)(len - done), (off_t)(off + done));
                if (w < 0) {
                    if (errno == EINTR) continue;
                    if (use == dfd && errno == EINVAL) { use = fd; continue; }
                    s = 4;
                    break;
                }
                done += w;
            }
            if (s == 0 && use == dfd) direct_out[i]++;
            taken += len;
            if (s == 0) { cov[ncov].lo = off; cov[ncov].hi = off + len; ncov++; }
        }
        if (dfd >= 0) close(dfd);
        if (s == 0) {
            ncov = pio_merge(cov, ncov);
            int full = (ncov == 1 && cov[0].lo == 0 && cov[0].hi == total);
            if (!full) {
                if (pio_write_marker(markers[i], total, cov, ncov) != 0) s = 4; else s = 1;
            } else {
                pio_sum_put(fd, finals[i], payload[i], total, pio_whole(k, ext_off + e, ext_len + e, total));
                if (do_fsync && fsync(fd) != 0) s = 4;
                else if (rename(parts[i], finals[i]) != 0) s = 4;
                else { if (unlink(markers[i]) != 0 && errno != ENOENT) { /* best effort */ } s = 0; }
            }
        }
        flock(fd, LOCK_UN);
        close(fd);
        status[i] = s;
        if (s == 0 || s == 1) ok++;
        e += k;
    }
    free(cov);
    return ok;
}
