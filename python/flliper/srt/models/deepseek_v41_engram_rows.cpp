// SPDX-License-Identifier: Apache-2.0
// deepseek_v41_engram_rows.cpp -- the Engram rows of a round of DeepSeek-V4.1 in one call: hashes, reads, fp8 -> fp32 (deepseek_v41_engram_rows.py says why).
//
// A token has 48 rows (two tables, 2- to 4-grams, 8 heads), a row is 256 codes and 8 scales that lie apart in the file: 96 reads of a page each. They go to the drive together, by one io_submit past the page cache
// (Linux AIO: a container's usual filter lets it through, io_uring not), and the calling thread is the only one that wakes. Where that cannot be had: announced to the page cache all at once, then read.
//
// The row cache is Basalt's (src/ngram/ple_reader.cpp at 5ef17e2, MIT License, Copyright (c) 2026 Jesus Gulfo), by way of qwen4_exp_ple_direct_reader.cpp. The hashes are those of deepseek_v41.Engram.hashes.
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr int64_t PAGE = 4096;
constexpr int DEPTH = 1024;                          // reads under way at once at the most (10 tokens)
constexpr uint32_t WAYS = 8;
constexpr uint64_t EMPTY = ~0ull;

uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/// 8 ways per set, round-robin replacement inside a set, bounded by construction.
struct RowCache {
    uint64_t sets = 0;
    uint32_t rb = 0;
    std::vector<uint64_t> keys;
    std::vector<uint8_t> data, next;

    void init(uint64_t rows, uint32_t row_bytes) {
        sets = rows / WAYS, rb = row_bytes;
        keys.assign(sets * WAYS, EMPTY), data.assign(sets * WAYS * rb, 0), next.assign(sets, 0);
    }
    static uint64_t mix(uint64_t r) {
        const uint64_t x = r * 0x9E3779B97F4A7C15ull;
        return x ^ (x >> 29);
    }
    const uint8_t* find(uint64_t key) const {
        if (sets == 0) return nullptr;
        const uint64_t s = mix(key) % sets;
        for (uint32_t w = 0; w < WAYS; ++w)
            if (keys[s * WAYS + w] == key) return &data[(s * WAYS + w) * rb];
        return nullptr;
    }
    /// Room for ``key``, which is not there; null = there is no cache.
    uint8_t* room(uint64_t key) {
        if (sets == 0) return nullptr;
        const uint64_t s = mix(key) % sets;
        const uint32_t w = next[s];
        next[s] = (uint8_t) ((w + 1) % WAYS);
        keys[s * WAYS + w] = key;
        return &data[(s * WAYS + w) * rb];
    }
};

struct Miss {
    uint64_t key;
    float* dst;
};

struct Read {
    int file;
    int64_t from;                                    // the first page's place in the file
    int32_t skip, want, len;                         // the row begins ``skip`` bytes into the pages and has ``want``; ``len`` = the pages
};

/// Rows somebody has asked for and goes on: the reader's own thread fetches them.
struct Asked {
    std::vector<int64_t> seq;
    std::vector<int32_t> tokens, row;
    float* out;
    int64_t* word;                                   // gets ``number`` when all of them are there; null = nobody looks at one
    int64_t number;
};

struct Rows {
    int blocks = 0, n = 0, heads = 0, per = 0, dim = 0, groups = 0;
    int64_t pad = 0, dead = -1;
    std::vector<int64_t> at, mult, primes, offs;     // [blocks][2], [blocks][n], [blocks][n - 1][heads], the same
    std::vector<int> direct, paged;                  // the files past the page cache and through it, [blocks][2]
    float code[256], scale[256];
    RowCache cache;
    aio_context_t ring = 0;
    bool together = false;                           // io_submit serves
    uint8_t* pages = nullptr;
    size_t room = 0;                                 // bytes of ``pages``
    std::vector<Miss> miss;
    std::vector<Read> reads;
    std::vector<iocb> cbs;
    std::vector<iocb*> cbp;
    std::vector<io_event> done;
    std::mutex mu;                                   // one lookup at a time
    std::mutex line;                                 // what stands below: who has asked, how many of them were served, with which errno (of the last LAST)
    std::condition_variable come, served;
    std::deque<Asked> asked;
    static constexpr int64_t LAST = 64;
    int64_t begun = 0, over = 0;
    int err_of[LAST] = {};
    bool stop = false;
    std::thread own;
    uint64_t st[10] = {};                            // calls, rows, of them from the cache, reads, ns in all, ns until the reads were out, ns waiting for them, calls that went through the page cache; calls for the cache alone, rows they read

    ~Rows() {
        if (own.joinable()) {
            {
                std::lock_guard<std::mutex> l(line);
                stop = true;
            }
            come.notify_all();
            own.join();
        }
        if (ring) syscall(SYS_io_destroy, ring);
        if (pages) munmap(pages, room);
        for (int f : direct) if (f >= 0) ::close(f);
        for (int f : paged) if (f >= 0) ::close(f);
    }

    void unpack(const uint8_t* row, float* dst) const {
        if (!dst) return;
        const uint8_t* sc = row + dim;
        for (int g = 0; g < groups; ++g) {
            const float s = scale[sc[g]];
            for (int i = 32 * g; i < 32 * g + 32; ++i) dst[i] = code[row[i]] * s;
        }
    }

    /// Buckets of the grams that end at seq[n - 1] (seq = that token and the n - 1 in front of it) in block ``b``.
    void hash(const int64_t* seq, int b, int64_t* rows) const {
        uint64_t roll = 0;
        bool image = false;
        for (int i = 0; i < n; ++i) {
            int64_t t = seq[n - 1 - i];
            image |= t == dead;                      // (from the first token of an image on that the look-back meets)
            if (image) t = pad;
            const uint64_t p = (uint64_t) t * (uint64_t) mult[(size_t) (b * n + i)];
            roll = i == 0 ? p : roll ^ p;
            if (i == 0) continue;
            for (int h = 0; h < heads; ++h) {
                const size_t k = (size_t) (b * per + (i - 1) * heads + h);
                int64_t r = (int64_t) roll % primes[k];
                if (r < 0) r += primes[k];
                rows[(i - 1) * heads + h] = r + offs[k];
            }
        }
    }

    /// -> 0 or an errno. The reads a..e are out, all of them; what comes back is counted in ``out``.
    int submit(size_t a, size_t e, size_t& out) {
        while (a < e) {
            const long k = syscall(SYS_io_submit, ring, (long) (e - a), cbp.data() + a);
            if (k > 0) {
                a += (size_t) k, out += (size_t) k;
                continue;
            }
            const int err = k < 0 ? errno : EAGAIN;
            if (err == EINTR) continue;
            if (err != EAGAIN || out == 0) return err;
            if (const int w = collect(out, 1)) return w;
        }
        return 0;
    }
    int collect(size_t& out, size_t least) {
        int bad = 0;
        while (out > 0 && least > 0) {
            const long k = syscall(SYS_io_getevents, ring, (long) std::min(least, out), (long) done.size(), done.data(), nullptr);
            if (k < 0) {
                if (errno == EINTR) continue;
                return errno;
            }
            for (long i = 0; i < k; ++i) {
                const Read& r = reads[(size_t) done[(size_t) i].data];
                if (done[(size_t) i].res < 0) bad = (int) -done[(size_t) i].res;
                else if (done[(size_t) i].res < r.skip + r.want) bad = EIO;                // (short inside the table)
            }
            out -= (size_t) k, least -= std::min(least, (size_t) k);
        }
        return bad;
    }

    /// Read ``k`` stands at pages + k * 2 pages, by io_submit.
    int all_at_once(uint64_t& sent) {
        size_t out = 0;
        int err = 0;
        cbs.assign(reads.size(), iocb{}), cbp.resize(reads.size());
        for (size_t k = 0; k < reads.size(); ++k) {
            iocb& c = cbs[k];
            c.aio_data = k, c.aio_lio_opcode = IOCB_CMD_PREAD, c.aio_fildes = (uint32_t) direct[(size_t) reads[k].file];
            c.aio_buf = (uint64_t) (uintptr_t) (pages + k * 2 * PAGE), c.aio_nbytes = (uint64_t) reads[k].len, c.aio_offset = reads[k].from;
            cbp[k] = &c;
        }
        for (size_t a = 0; a < reads.size() && err == 0; a += DEPTH) {
            err = submit(a, std::min(reads.size(), a + DEPTH), out);
            sent = now_ns();
            const int late = collect(out, out);
            err = err ? err : late;
        }
        return err;
    }
    int by_the_page_cache() {
        for (const Read& r : reads) posix_fadvise(paged[(size_t) r.file], r.from + r.skip, r.want, POSIX_FADV_WILLNEED);
        for (size_t k = 0; k < reads.size(); ++k) {
            const Read& r = reads[k];
            int32_t got = 0;
            while (got < r.want) {
                const ssize_t m = pread(paged[(size_t) r.file], pages + k * 2 * PAGE + r.skip + got, (size_t) (r.want - got), r.from + r.skip + got);
                if (m < 0 && errno == EINTR) continue;
                if (m <= 0) return m < 0 ? errno : EIO;
                got += (int32_t) m;
            }
        }
        return 0;
    }

    void serve() {
        std::unique_lock<std::mutex> l(line);
        for (;;) {
            come.wait(l, [&] { return stop || !asked.empty(); });
            if (asked.empty()) return;
            const Asked a = std::move(asked.front());
            asked.pop_front();
            l.unlock();
            const int err = look_up(a.seq.data(), a.tokens.data(), a.row.data(), (int) a.tokens.size(), a.out);
            if (err == 0 && a.word) __atomic_store_n(a.word, a.number, __ATOMIC_RELEASE);
            l.lock();
            err_of[(over + 1) % LAST] = err, ++over;
            served.notify_all();
        }
    }

    int look_up(const int64_t* seq, const int32_t* tokens, const int32_t* row, int parts, float* out) {
        std::lock_guard<std::mutex> one(mu);
        const uint64_t t0 = now_ns();
        std::vector<int64_t> rows((size_t) per);
        std::vector<std::pair<const uint8_t*, float*>> here;
        miss.clear(), reads.clear();
        for (int b = 0; b < blocks; ++b) {
            const int64_t* text = seq;
            for (int i = 0; i < parts; text += n - 1 + tokens[i], ++i)
                for (int t = 0; t < tokens[i]; ++t) {
                    hash(text + t, b, rows.data());
                    for (int p = 0; p < per; ++p) {
                        const uint64_t key = ((uint64_t) b << 56) | (uint64_t) rows[(size_t) p];
                        float* dst = !out ? nullptr : out + ((size_t) ((row[i] + t) * blocks + b) * (size_t) per + (size_t) p) * (size_t) dim;
                        if (const uint8_t* hit = cache.find(key)) {
                            here.emplace_back(hit, dst);
                            continue;
                        }
                        miss.push_back({key, dst});
                        for (int k = 0; k < 2; ++k) {
                            const int32_t want = k ? groups : dim;
                            const int64_t off = at[(size_t) (2 * b + k)] + rows[(size_t) p] * want, from = off / PAGE * PAGE;
                            reads.push_back({2 * b + k, from, (int32_t) (off - from), want, (int32_t) (off - from + want > PAGE ? 2 * PAGE : PAGE)});
                        }
                    }
                }
        }
        uint64_t sent = now_ns(), came = sent;
        if (!reads.empty()) {
            const size_t need = reads.size() * 2 * (size_t) PAGE;
            if (need > room) {
                if (pages) munmap(pages, room);
                void* p = mmap(nullptr, need, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                pages = p == MAP_FAILED ? nullptr : (uint8_t*) p, room = pages ? need : 0;
                if (!pages) return ENOMEM;
            }
            int err = together ? all_at_once(sent) : 0;
            if (!together || err) err = by_the_page_cache(), ++st[7];            // (a read that failed is asked for once more, the ordinary way)
            came = now_ns();
            if (err) return err;
        }
        for (const auto& [bytes, dst] : here) unpack(bytes, dst);                // (before a new row takes the place of one of them)
        std::vector<uint8_t> own_row((size_t) (dim + groups));
        for (size_t m = 0; m < miss.size(); ++m) {
            uint8_t* to = cache.find(miss[m].key) ? nullptr : cache.room(miss[m].key);          // (twice in one call: the first one has put it there)
            to = to ? to : own_row.data();
            const Read &c = reads[2 * m], &s = reads[2 * m + 1];
            std::memcpy(to, pages + 2 * m * 2 * PAGE + c.skip, (size_t) c.want);
            std::memcpy(to + dim, pages + (2 * m + 1) * 2 * PAGE + s.skip, (size_t) s.want);
            unpack(to, miss[m].dst);
        }
        if (!out) return st[8] += 1, st[9] += miss.size(), 0;
        st[0] += 1, st[1] += here.size() + miss.size(), st[2] += here.size(), st[3] += reads.size();
        st[4] += now_ns() - t0, st[5] += sent - t0, st[6] += came - sent;
        return 0;
    }
};

}  // namespace

extern "C" {

/// ``paths`` [blocks][2]: the files of the codes and of the scales, ``at`` where the tables begin in them. ``cache_rows`` of 264 bytes stay in RAM. ``way``: 1 = only through the page cache.
/// Null and ``*err`` = an errno, else ``*err`` = 0: the reads go out together, or why they do not.
void* ds41_er_open(const char** paths, const int64_t* at, int blocks, int n, int heads, int dim, const int64_t* mult, const int64_t* primes, const int64_t* offs, int64_t pad, int64_t dead, const float* code,
                   const float* scale, int64_t cache_rows, int way, int* err) {
    *err = 0;
    if (blocks <= 0 || n < 2 || heads <= 0 || dim <= 0 || dim % 32 || dim > PAGE) return *err = EINVAL, nullptr;
    Rows* r = new Rows();
    r->blocks = blocks, r->n = n, r->heads = heads, r->per = (n - 1) * heads, r->dim = dim, r->groups = dim / 32, r->pad = pad, r->dead = dead;
    r->at.assign(at, at + 2 * blocks), r->mult.assign(mult, mult + blocks * n), r->primes.assign(primes, primes + blocks * r->per), r->offs.assign(offs, offs + blocks * r->per);
    std::memcpy(r->code, code, sizeof r->code), std::memcpy(r->scale, scale, sizeof r->scale);
    int why = way == 1 ? ECANCELED : 0;
    for (int k = 0; k < 2 * blocks; ++k) {
        const int fd = ::open(paths[k], O_RDONLY | O_CLOEXEC);
        if (fd < 0) return *err = errno ? errno : EIO, delete r, nullptr;
        posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);  // (no read-ahead: the rows of a token stand anywhere)
        r->paged.push_back(fd);
        r->direct.push_back(why ? -1 : ::open(paths[k], O_RDONLY | O_DIRECT | O_CLOEXEC));
        if (!why && r->direct.back() < 0) why = errno ? errno : EIO;
    }
    if (!why && syscall(SYS_io_setup, DEPTH, &r->ring) != 0) why = errno, r->ring = 0;
    r->together = why == 0, *err = why;
    r->done.resize(DEPTH);
    r->cache.init((uint64_t) std::max<int64_t>(0, cache_rows), (uint32_t) (dim + r->groups));
    r->own = std::thread([r] { r->serve(); });       // (here, at the start: made by the thread that launches the rounds it would stay on that one's core until formhp_sched_core finds it there)
    pthread_setname_np(r->own.native_handle(), "ds41-engramrows");
    return r;
}

void ds41_er_close(void* h) { delete (Rows*) h; }

/// ``parts`` texts, one behind the other in ``seq``: each the n - 1 mapped tokens in front of its first, then its ``tokens[i]`` own ones, whose rows go to ``out`` [..][blocks][per][dim] from place ``row[i]`` on.
/// 0 or an errno: then nothing of ``out`` counts. ``out`` null = nobody wants them yet: they are read into the cache.
int ds41_er_rows(void* h, const int64_t* seq, const int32_t* tokens, const int32_t* row, int parts, float* out) { return ((Rows*) h)->look_up(seq, tokens, row, parts, out); }

/// The same by the reader's own thread: -> at once, with the number :c:func:`ds41_er_end` wants. ``word`` gets ``number`` behind the last row (null = no word), and never if they could not be had.
int64_t ds41_er_start(void* h, const int64_t* seq, const int32_t* tokens, const int32_t* row, int parts, float* out, int64_t* word, int64_t number) {
    Rows& r = *(Rows*) h;
    Asked a;
    a.tokens.assign(tokens, tokens + parts), a.row.assign(row, row + parts);
    size_t many = 0;
    for (int i = 0; i < parts; ++i) many += (size_t) (r.n - 1 + tokens[i]);
    a.seq.assign(seq, seq + many), a.out = out, a.word = word, a.number = number;
    int64_t mine;
    {
        std::lock_guard<std::mutex> l(r.line);
        r.asked.push_back(std::move(a));
        mine = ++r.begun;
    }
    r.come.notify_one();
    return mine;
}

/// Waits for what :c:func:`ds41_er_start` began: 0 or an errno. (Asked for within the next 64 of them.)
int ds41_er_end(void* h, int64_t mine) {
    Rows& r = *(Rows*) h;
    std::unique_lock<std::mutex> l(r.line);
    r.served.wait(l, [&] { return r.over >= mine; });
    return r.over - mine >= Rows::LAST ? ESTALE : r.err_of[mine % Rows::LAST];
}

/// The rows' numbers alone, [tokens][blocks][per]: for a test and the check at the start.
void ds41_er_hashes(void* h, const int64_t* seq, int tokens, int64_t* out) {
    const Rows& r = *(const Rows*) h;
    for (int t = 0; t < tokens; ++t)
        for (int b = 0; b < r.blocks; ++b) r.hash(seq + t, b, out + (size_t) (t * r.blocks + b) * (size_t) r.per);
}

void ds41_er_stats(void* h, uint64_t* out10) {
    Rows& r = *(Rows*) h;
    std::lock_guard<std::mutex> one(r.mu);
    std::memcpy(out10, r.st, sizeof r.st);
}

}  // extern "C"
