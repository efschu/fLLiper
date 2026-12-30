// SPDX-License-Identifier: Apache-2.0
// What followed the last time the end of a text stood in it (speculative/formhp_text_repeat.py).
//
// Adapted from Basalt v0.10.0 (https://github.com/jesdga95/basalt), src/spec/suffix_drafter.cpp and
// include/basalt/spec/suffix_drafter.hpp, MIT, Copyright (c) 2026 Jesús Gulfo (licenses/basalt-MIT.txt). Taken: the two
// tables (every trigram and every 8-gram of the text -> its eight newest places), the search for the longest repeat, the
// place the last proposal read from. Different: one way to ask, for the text with more tokens behind it that are not taken in
// yet; an end that can be taken back (cut): a place behind it stays in the tables and is told by the tokens that stand
// there, as every place is; nothing outside the vocabulary is proposed (a text has numbers of its own where an image
// stands, far above it); a C interface; no copies of prepared tables. New: of every token proposed, whether the other places
// with the same end go on with it, too.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

namespace {

constexpr int kWays = 8, kLong = 8;

uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

struct Slot {
    uint64_t key = 0;              // the n-gram's hash, 0 = empty
    uint32_t at[kWays] = {};       // where it ends, the newest first
    uint32_t n = 0;
};

struct Table {
    std::vector<Slot> slots;
    size_t used = 0;

    Table() : slots(size_t(1) << 13) {}

    size_t find(uint64_t key) const {
        const size_t mask = slots.size() - 1;
        size_t i = key & mask;
        while (slots[i].key != 0 && slots[i].key != key) i = (i + 1) & mask;
        return i;                  // (at most half of them are taken: there is an empty one)
    }
    void put(uint64_t key, uint32_t end) {
        if (used * 2 >= slots.size()) {
            std::vector<Slot> was(slots.size() * 2);
            was.swap(slots);
            for (const Slot& s : was)
                if (s.key) slots[find(s.key)] = s;
        }
        Slot& s = slots[find(key)];
        if (s.key == 0) s.key = key, ++used;
        for (int w = kWays - 1; w > 0; --w) s.at[w] = s.at[w - 1];
        s.at[0] = end;
        if (s.n < kWays) ++s.n;
    }
};

struct Text {
    int least, most;               // the shortest repeat that counts, the longest that is measured
    int32_t vocab;                 // tokens from here on are nobody's to propose
    std::vector<int32_t> tokens;
    Table tri, gram;
    size_t next = 0;               // where the last proposal began to read, as far as the text has followed it; 0 = nowhere

    Text(int least_, int most_, int32_t vocab_) : least(std::max(3, least_)), most(std::max(std::max(3, least_), most_)), vocab(vocab_) {}

    template <typename At>
    static uint64_t tri_key(const At& at, size_t end) {
        const uint64_t a = uint32_t(at(end - 2)), b = uint32_t(at(end - 1)), c = uint32_t(at(end));
        return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
    }
    template <typename At>
    static uint64_t gram_key(const At& at, size_t end) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < kLong; ++i) h = mix(h ^ uint32_t(at(end - size_t(i)))) + uint64_t(i);
        return h | 1ull;
    }

    void append(const int32_t* t, size_t n) {
        const auto at = [&](size_t i) { return tokens[i]; };
        for (size_t i = 0; i < n; ++i) {
            if (next != 0) next = next < tokens.size() && tokens[next] == t[i] ? next + 1 : 0;
            tokens.push_back(t[i]);
            const size_t end = tokens.size() - 1;
            if (end >= 2) tri.put(tri_key(at, end), uint32_t(end));
            if (end + 1 >= size_t(kLong)) gram.put(gram_key(at, end), uint32_t(end));
        }
    }

    // The tokens that followed the longest repeat of the end of (the text, then `more`), into `out`. -> how many; `match` = how long the repeat is.
    // `alike`: of each of them, what the other places say whose repeat is as long, or eight tokens long: 2 = all of them go on with it, 0 = not all, 1 = there is no other. (A list of records: what every record has stands in all
    // of them, a number of its own in none.)
    int follow(const int32_t* more, size_t n_more, int want, int32_t* out, int* match, int32_t* alike) {
        const size_t base = tokens.size(), all = base + n_more;
        *match = 0;
        if (all < 4 || want <= 0) return 0;
        const size_t cur = all - 1;
        const auto at = [&](size_t i) { return i < base ? tokens[i] : more[i - base]; };
        const auto same = [&](size_t p) {      // how many tokens up to `p` are those up to the end
            int len = 0;
            while (len < most && size_t(len) <= p && at(p - size_t(len)) == at(cur - size_t(len))) ++len;
            return len;
        };
        const auto read = [&](size_t from) {   // (it may run into the end itself, where the text goes round in a circle)
            int k = 0;
            for (size_t q = from; q <= cur && k < want && at(q) >= 0 && at(q) < vocab; ++q) out[k++] = at(q);
            return k;
        };
        // On from where the last proposal read while the text does as it said, whatever other places have the same end: those are only asked what they say of its tokens.
        size_t from = next, best_at = 0;
        int best = 0;
        for (size_t i = 0; i < n_more && from != 0; ++i) from = from < base + i && at(from) == more[i] ? from + 1 : 0;
        if (from != 0 && from <= cur) {
            const int len = same(from - 1);
            if (len >= least) best = len, best_at = from - 1;
        }
        const bool on = best != 0;
        size_t places[4 * kWays];
        int lens[4 * kWays], n = 0;
        const auto look = [&](size_t p) {
            if (p >= cur) return;
            const int len = same(p);
            if (!on && (len > best || (len == best && len > 0 && p > best_at))) best = len, best_at = p;      // (the newest of equals)
            if (len >= least && n < 4 * kWays && std::find(places, places + n, p) == places + n) places[n] = p, lens[n++] = len;
        };
        for (size_t p = std::max(base, size_t(2)); p < cur; ++p) look(p);                            // what is not in the tables yet
        const Table* tables[2] = {all >= size_t(kLong) ? &gram : nullptr, &tri};
        for (int i = 0; i < 2; ++i) {
            if (!tables[i]) continue;
            const Slot& s = tables[i]->slots[tables[i]->find(i == 0 ? gram_key(at, cur) : tri_key(at, cur))];
            for (uint32_t w = 0; w < (s.key ? s.n : 0u); ++w) look(s.at[w]);
        }
        if (n_more == 0 && !on) next = best < least ? 0 : best_at + 1;
        if (best < least) return 0;
        *match = best;
        const int k = read(best_at + 1);
        for (int j = 0; j < k; ++j) {
            alike[j] = 1;
            for (int i = 0; i < n && alike[j] != 0; ++i) {
                const size_t q = places[i] + 1 + size_t(j);
                if (places[i] != best_at && lens[i] >= std::min(kLong, best) && q <= cur) alike[j] = at(q) == out[j] ? 2 : 0;
            }
        }
        return k;
    }
};

}  // namespace

extern "C" {

int formhp_text_repeat_abi() { return 3; }

void* formhp_text_new(int least, int most, int32_t vocab) { return new (std::nothrow) Text(least, most, vocab); }
void formhp_text_free(void* t) { delete static_cast<Text*>(t); }
int64_t formhp_text_size(const void* t) { return int64_t(static_cast<const Text*>(t)->tokens.size()); }
void formhp_text_append(void* t, const int32_t* tokens, int64_t n) { static_cast<Text*>(t)->append(tokens, size_t(std::max<int64_t>(0, n))); }

void formhp_text_cut(void* t, int64_t n) {
    Text& x = *static_cast<Text*>(t);
    if (n < 0 || size_t(n) >= x.tokens.size()) return;
    x.tokens.resize(size_t(n));
    x.next = 0;
}

// How many tokens at the beginning of `tokens` are the text's own.
int64_t formhp_text_common(const void* t, const int32_t* tokens, int64_t n) {
    const std::vector<int32_t>& x = static_cast<const Text*>(t)->tokens;
    const size_t m = std::min(x.size(), size_t(std::max<int64_t>(0, n)));
    return int64_t(std::mismatch(x.begin(), x.begin() + ptrdiff_t(m), tokens).first - x.begin());
}

int formhp_text_follow(void* t, const int32_t* more, int64_t n_more, int want, int32_t* out, int* match, int32_t* alike) {
    return static_cast<Text*>(t)->follow(more, size_t(std::max<int64_t>(0, n_more)), want, out, match, alike);
}

}  // extern "C"
