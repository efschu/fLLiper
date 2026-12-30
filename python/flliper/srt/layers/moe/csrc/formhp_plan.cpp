// SPDX-License-Identifier: Apache-2.0
// formhp-plancpp-1027: one layer's swap plan of the Form B cascade (formhp_swap_cascade.plan_lfu_layer) in C++.
//
// Why: py-spy of formb124 TP0 (27.10.): 40 % of the scheduler thread's GIL time was the swap PLAN
// (plan_programs -> plan_lfu -> plan_lfu_layer / take / ladder_pairs), run at every idle round boundary inside the
// pre-replay stretch where the card waits for the host. This is the per-layer core, bit-exact to the Python rule:
// Basalt's adaptation (jesdga95/basalt @31aacda2, MIT -- rank_swaps src/program/generate.cpp:5836-5866,
// PeerExperts::adapt src/core/peer_experts.cpp:308-345) on the strict tier order 5090 > 3080s > CPU, with CHAINS.
// No Python, no allocation per call beyond small vectors; the caller holds no GIL during the call (ctypes releases it).
//
// Tiers: 0 = 5090 (host), 1/2 = 3080 peers, 3 = CPU. Classes (tier_class[tier]): 0 = 5090, 1 = 3080, 2 = CPU.
// formhp-peertier-1110: the class of the CPU tier is read from the table (tier_class[3]: 2 in the v2 table, 4 in the five-class table 5090 0 / 3080 1 /
// v100a 2 / v100b 3 / CPU 4), the partner classes are 1 .. cpu_cls-1. `allowed` bits: 1 = (0,1), 2 = (0,cpu), 4 = (last partner class, cpu),
// 8 = the partner<->partner boundaries (k, k+1). Step 16 + k = ONLY the partner<->partner exchange of the pair (k, k+1) (step 0 does every boundary).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int64_t TIER_HOST = 0;
constexpr int64_t TIER_CPU = 3;

// one planned item; kind 0 = pair (c <-> v), kind 1 = chain (c -> 5090, v -> 3080 t, w -> CPU)
struct PlanItem {
  int32_t kind;
  int32_t c, v, cf, vf;
  int32_t w, t;
  int32_t pad;
  double gain;   // pair / chain gain (candidate score - victim usage)
  double gain2;  // chain hop 2: u[v] - u[w]
};

}  // namespace

extern "C" {

int formhp_plan_item_size() { return (int)sizeof(PlanItem); }

// formhp-obscpp-1028: one decode drain [L, n] into the cascade executor's usage arrays (row stride E) -- what
// CascadeExecutor.observe_rows does with ~20 numpy passes when no row is a prompt, in the same order per element:
// heat, block and since_move += R; the lookups per tier (tl[l * K + tier] += R, element order as np.bincount); the fresh
// usage of layer l decayed by fac[l] over its whole row (fac[l] < 0: never seen, no decay), then += R on heat_fresh and
// heat_fresh_dec. Plain IEEE double adds and multiplies (ISO C++, no contraction): bit-identical to the numpy path.
void formhp_observe_rows(int L, int n, int E, const double* R, const unsigned char* tiers, int K, double* heat,
                         double* block, double* since_move, double* hf, double* hfd, const double* fac, double* tl) {
  for (int l = 0; l < L; ++l) {
    const double* r = R + (long)l * n;
    const unsigned char* tr = tiers + (long)l * n;
    double* h = heat + (long)l * E;
    double* b = block + (long)l * E;
    double* sm = since_move + (long)l * E;
    double* f1 = hf + (long)l * E;
    double* f2 = hfd + (long)l * E;
    double* t = tl + (long)l * K;
    for (int i = 0; i < n; ++i) {
      const double x = r[i];
      h[i] += x;
      b[i] += x;
      sm[i] += x;
      t[tr[i]] += x;
    }
    const double f = fac[l];
    if (f >= 0.0) {
      for (int i = 0; i < E; ++i) {
        f1[i] *= f;
        f2[i] *= f;
      }
    }
    for (int i = 0; i < n; ++i) {
      f1[i] += r[i];
      f2[i] += r[i];
    }
  }
}

// Returns the number of items written to `out` (<= out_cap), or -1 when out_cap is too small.
// counters[0..2] += gap, pingpong, chain bumps.
//   u[E], tier_row[E]: usage + tier of each expert; tier_class[n_tc]
//   allowed: bit0 = (0,1), bit1 = (0,2), bit2 = (1,2) class pairs
//   keep[E]: 0 = pinned; touched_in[E]: 1 = excluded / already touched
//   peers[n_peers] (tiers present in the row, PEER_TIERS order), bw[n_peers], load[n_peers] (numpy sums, in/out)
//   rev_up[E] / rev_dn[E]: reversing(e, +1) / reversing(e, -1); boost != 0: gap_boost > 1 and a reversing fn exists
//   step: 0 = all, 1 = host, 2 = peers
// formhp-v100-bpfix-1106: margin_tier[n_mt] (may be null) = the host step's peer margin PER TIER CODE -- the Python rule's
// margin_scale (formhp_swap_cascade.plan_lfu_layer, S7: a partner's margin x its relative link rate): score = u - margin_tier[tier]
// for a tier code below n_mt, else the scalar rule (margin on class 1, 0 otherwise). Null = the scalar rule bit for bit.
static int plan_lfu_layer_core(const double* u, const int64_t* tier_row, int E, const int64_t* tier_class, int n_tc,
                               int allowed, const uint8_t* keep, const uint8_t* touched_in, const int64_t* peers, int n_peers,
                               const double* bw, double* load, const uint8_t* rev_up, const uint8_t* rev_dn, int boost,
                               double gap_boost, double gap, double margin, double umin, int step, PlanItem* out, int out_cap,
                               int64_t* counters, const double* margin_tier, int n_mt);

int formhp_plan_lfu_layer(const double* u, const int64_t* tier_row, int E, const int64_t* tier_class, int n_tc,
                          int allowed, const uint8_t* keep, const uint8_t* touched_in, const int64_t* peers, int n_peers,
                          const double* bw, double* load, const uint8_t* rev_up, const uint8_t* rev_dn, int boost,
                          double gap_boost, double gap, double margin, double umin, int step, PlanItem* out, int out_cap,
                          int64_t* counters) {
  return plan_lfu_layer_core(u, tier_row, E, tier_class, n_tc, allowed, keep, touched_in, peers, n_peers, bw, load, rev_up,
                             rev_dn, boost, gap_boost, gap, margin, umin, step, out, out_cap, counters, nullptr, 0);
}

static int plan_lfu_layer_core(const double* u, const int64_t* tier_row, int E, const int64_t* tier_class, int n_tc,
                               int allowed, const uint8_t* keep, const uint8_t* touched_in, const int64_t* peers, int n_peers,
                               const double* bw, double* load, const uint8_t* rev_up, const uint8_t* rev_dn, int boost,
                               double gap_boost, double gap, double margin, double umin, int step, PlanItem* out, int out_cap,
                               int64_t* counters, const double* margin_tier, int n_mt) {
  std::vector<int64_t> cls(E);
  for (int e = 0; e < E; ++e) {
    int64_t t = tier_row[e];
    cls[e] = (t >= 0 && t < n_tc) ? tier_class[t] : -1;
  }
  std::vector<uint8_t> touched(touched_in, touched_in + E);
  int n_out = 0;
  bool overflow = false;
  auto emit = [&](const PlanItem& it) {
    if (n_out >= out_cap) {
      overflow = true;
      return;
    }
    out[n_out++] = it;
  };
  const bool a01 = allowed & 1, a02 = allowed & 2, a12 = allowed & 4, a_pp = allowed & 8;
  const int64_t cpu_cls = (TIER_CPU >= 0 && TIER_CPU < n_tc) ? tier_class[TIER_CPU] : 2;
  auto peer_idx = [&](int64_t t) -> int {
    for (int i = 0; i < n_peers; ++i)
      if (peers[i] == t) return i;
    return -1;
  };
  // the coldest of tier t (usage asc, id asc), not pinned, not touched
  auto coldest = [&](int64_t t) {
    std::vector<int32_t> m;
    for (int e = 0; e < E; ++e)
      if (tier_row[e] == t && keep[e] && !touched[e]) m.push_back(e);
    std::stable_sort(m.begin(), m.end(), [&](int32_t a, int32_t b) {
      if (u[a] != u[b]) return u[a] < u[b];
      return a < b;
    });
    return m;
  };
  auto front = [&](std::vector<int32_t>& lst, size_t& head) -> int32_t {
    while (head < lst.size() && touched[lst[head]]) ++head;
    return head < lst.size() ? lst[head] : -1;
  };
  // (peer index, its coldest) with the lowest load per bandwidth; ties: the colder victim, then the tier id
  auto lightest = [&](const std::vector<std::pair<int, int32_t>>& adm) {
    size_t best = 0;
    for (size_t i = 1; i < adm.size(); ++i) {
      const auto& a = adm[i];
      const auto& b = adm[best];
      double la = load[a.first] / bw[a.first], lb = load[b.first] / bw[b.first];
      if (la < lb || (la == lb && (u[a.second] < u[b.second] ||
                                    (u[a.second] == u[b.second] && peers[a.first] < peers[b.first]))))
        best = i;
    }
    return adm[best];
  };
  const bool boosted = boost != 0;

  if (step == 0 || step == 1) {
    const bool from1 = a01, from2 = a02;
    const bool chain_ok = a02 && a12 && n_peers > 0;
    if (from1 || from2) {
      std::vector<double> score(E);
      for (int e = 0; e < E; ++e) {
        const int64_t t = tier_row[e];
        score[e] = u[e] - ((margin_tier != nullptr && t >= 0 && t < n_mt) ? margin_tier[t] : (cls[e] == 1 ? margin : 0.0));
      }
      std::vector<int32_t> cands, victs;
      for (int e = 0; e < E; ++e) {
        bool fc = (cls[e] == 1 && from1) || (cls[e] == cpu_cls && from2);
        if (fc && keep[e] && !touched[e] && u[e] >= umin) cands.push_back(e);
        if (cls[e] == 0 && keep[e] && !touched[e]) victs.push_back(e);
      }
      std::stable_sort(cands.begin(), cands.end(), [&](int32_t a, int32_t b) {
        if (score[a] != score[b]) return score[a] > score[b];
        return a < b;
      });
      std::stable_sort(victs.begin(), victs.end(), [&](int32_t a, int32_t b) {
        if (u[a] != u[b]) return u[a] < u[b];
        return a < b;
      });
      std::vector<std::vector<int32_t>> pv(n_peers);
      std::vector<size_t> ph(n_peers, 0);
      if (chain_ok)
        for (int i = 0; i < n_peers; ++i) pv[i] = coldest(peers[i]);
      size_t ci = 0, vi = 0;
      while (ci < cands.size() && vi < victs.size()) {
        int32_t c = cands[ci], v = victs[vi];
        if (touched[c]) {
          ++ci;
          continue;
        }
        double sc_c = score[c], u_v = u[v];
        if (sc_c < u_v + gap) {
          counters[0]++;  // gap: exact end
          break;
        }
        if (boosted) {
          bool rc = rev_up[c], rv = rev_dn[v];
          if ((rc || rv) && sc_c < u_v + gap * gap_boost) {
            counters[1]++;  // pingpong: only this expert waits
            if (rv)
              ++vi;
            else
              ++ci;
            continue;
          }
        }
        if (cls[c] == 1) {  // 3080 -> 5090: the victim takes the candidate's slot on that 3080
          int64_t t = tier_row[c];
          touched[c] = touched[v] = 1;
          emit(PlanItem{0, c, v, (int32_t)t, (int32_t)TIER_HOST, -1, -1, 0, sc_c - u_v, 0.0});
          int pi = peer_idx(t);
          if (pi >= 0) load[pi] += u_v - u[c];
          ++ci;
          ++vi;
          continue;
        }
        // CPU -> 5090: the victim goes onto a 3080 holding a colder expert, else to the CPU
        std::vector<std::pair<int, int32_t>> adm;
        for (int i = 0; i < n_peers; ++i) {
          int32_t w = chain_ok ? front(pv[i], ph[i]) : -1;
          // formhp-gaproute-1104 F7: this hop sends the victim down (route peer_cpu); it is priced with the host
          // scalar (= gap_host_cpu) -- named, one scalar per call stays (bj: hc 0.86 vs pc 0.91 us/lookup)
          if (w >= 0 && w != c && u[w] + gap <= u_v) adm.push_back({i, w});
        }
        touched[c] = touched[v] = 1;
        if (!adm.empty()) {
          auto tw = lightest(adm);
          int i = tw.first;
          int32_t w = tw.second;
          touched[w] = 1;
          ++ph[i];  // pv[t].pop(0): w was the front
          emit(PlanItem{1, c, v, (int32_t)TIER_CPU, (int32_t)TIER_HOST, w, (int32_t)peers[i], 0, sc_c - u_v,
                        u_v - u[w]});
          load[i] += u_v - u[w];
          counters[2]++;  // chain
        } else {
          emit(PlanItem{0, c, v, (int32_t)TIER_CPU, (int32_t)TIER_HOST, -1, -1, 0, sc_c - u_v, 0.0});
        }
        ++ci;
        ++vi;
      }
    }
  }

  if ((step == 0 || step == 2) && a12 && n_peers > 0) {
    std::vector<std::vector<int32_t>> pv(n_peers);
    std::vector<size_t> ph(n_peers, 0);
    for (int i = 0; i < n_peers; ++i) pv[i] = coldest(peers[i]);
    std::vector<int32_t> cands;
    for (int e = 0; e < E; ++e)
      if (cls[e] == cpu_cls && keep[e] && !touched[e] && u[e] >= umin) cands.push_back(e);
    std::stable_sort(cands.begin(), cands.end(), [&](int32_t a, int32_t b) {
      if (u[a] != u[b]) return u[a] > u[b];
      return a < b;
    });
    for (int32_t c : cands) {
      double uc = u[c];
      bool rc = boosted && rev_up[c];
      std::vector<std::pair<int, int32_t>> adm;
      bool blocked = false;
      for (int i = 0; i < n_peers; ++i) {
        int32_t w = front(pv[i], ph[i]);
        while (w >= 0 && boosted && rev_dn[w] && uc < u[w] + gap * gap_boost && uc >= u[w] + gap) {
          counters[1]++;  // pingpong: that 3080 expert's unpaid promotion is protected
          ++ph[i];
          w = front(pv[i], ph[i]);
        }
        if (w < 0 || uc < u[w] + gap) continue;
        if (rc && uc < u[w] + gap * gap_boost) {
          blocked = true;
          continue;
        }
        adm.push_back({i, w});
      }
      if (adm.empty()) {
        if (blocked) {
          counters[1]++;
          continue;
        }
        counters[0]++;
        break;  // exact end
      }
      auto tw = lightest(adm);
      int i = tw.first;
      int32_t w = tw.second;
      touched[c] = touched[w] = 1;
      ++ph[i];
      emit(PlanItem{0, c, w, (int32_t)TIER_CPU, (int32_t)peers[i], -1, -1, 0, uc - u[w], 0.0});
      load[i] += uc - u[w];
    }
  }
  // formhp-peertier-1110 (decision 10.11.): the partner<->partner boundaries (k, k+1) of the five-class order (3080 | v100a | v100b): Basalt's rank_swaps again --
  // the i-th hottest expert of the slower class against the i-th coldest of the faster class while it out-heats it by `gap` (the host step's loop without margin and chain).
  // A hot expert of v100b climbs to v100a, the cold v100a expert takes its place: the victim chain 3080 -> v100a -> v100b -> CPU hop by hop, no class skipped.
  if ((step == 0 || step >= 16) && a_pp) {
    int64_t k_lo = 1, k_hi = cpu_cls - 2;  // the pair (k, k+1) with both classes partner classes
    if (step >= 16) k_lo = k_hi = step - 16;
    for (int64_t k = k_lo; k <= k_hi; ++k) {
      std::vector<int32_t> cands, victs;
      for (int e = 0; e < E; ++e) {
        if (cls[e] == k + 1 && keep[e] && !touched[e] && u[e] >= umin) cands.push_back(e);
        if (cls[e] == k && keep[e] && !touched[e]) victs.push_back(e);
      }
      std::stable_sort(cands.begin(), cands.end(), [&](int32_t a, int32_t b) {
        if (u[a] != u[b]) return u[a] > u[b];
        return a < b;
      });
      std::stable_sort(victs.begin(), victs.end(), [&](int32_t a, int32_t b) {
        if (u[a] != u[b]) return u[a] < u[b];
        return a < b;
      });
      size_t ci = 0, vi = 0;
      while (ci < cands.size() && vi < victs.size()) {
        int32_t c = cands[ci], v = victs[vi];
        if (touched[c]) {
          ++ci;
          continue;
        }
        if (touched[v]) {
          ++vi;
          continue;
        }
        double u_c = u[c], u_v = u[v];
        if (u_c < u_v + gap) {
          counters[0]++;  // gap: exact end
          break;
        }
        if (boosted) {
          bool rc = rev_up[c], rv = rev_dn[v];
          if ((rc || rv) && u_c < u_v + gap * gap_boost) {
            counters[1]++;  // pingpong: only this expert waits
            if (rv)
              ++vi;
            else
              ++ci;
            continue;
          }
        }
        touched[c] = touched[v] = 1;
        emit(PlanItem{0, c, v, (int32_t)tier_row[c], (int32_t)tier_row[v], -1, -1, 0, u_c - u_v, 0.0});
        ++ci;
        ++vi;
      }
    }
  }
  return overflow ? -1 : n_out;
}

// formhp-plancpp-1027 (2/2): every busy layer in ONE call. Per layer l the inputs are row l of the [L, E] matrices and
// row l of load[L, n_pt] (the numpy sums of the partner tiers, the Python rule's order); the peers of a layer are the PEER tiers
// present in its row, in `peer_tiers` order. Items carry their layer in `pad`. Returns the item count or -1 (capacity).
// formhp-v100-1106: the partner tiers are an argument (peer_tiers[n_pt], the swapping partners in seat order: (1, 2) for two 3080s;
// N partners: formhp_swap_cascade.peer_tiers_of(tier_class)) -- no fixed "tiers 1 / 2" any more. bw_pt[n_pt] / LOADP[L, n_pt] follow it.
// formhp-v100-bpfix-1106: margin_tier[n_mt] (null = the scalar margin) -- the host step's margin per tier code (see plan_lfu_layer_core).
int formhp_plan_lfu_layers(int L, const uint8_t* busy, const double* U, const int64_t* TR, int E, const int64_t* tier_class,
                           int n_tc, int allowed, const uint8_t* KEEP, const uint8_t* TOUCHED, const int64_t* peer_tiers, int n_pt,
                           const double* bw_pt, double* LOADP, const uint8_t* REV_UP, const uint8_t* REV_DN, int boost, double gap_boost,
                           double gap, double margin, double umin, int step, PlanItem* out, int out_cap, int64_t* counters,
                           const double* margin_tier, int n_mt) {
  int n = 0;
  if (n_pt < 0) return -1;
  std::vector<int64_t> peers((size_t)(n_pt > 0 ? n_pt : 1));
  std::vector<int> col((size_t)(n_pt > 0 ? n_pt : 1));
  std::vector<double> bw((size_t)(n_pt > 0 ? n_pt : 1)), load((size_t)(n_pt > 0 ? n_pt : 1));
  for (int l = 0; l < L; ++l) {
    if (!busy[l]) continue;
    const int64_t* tr = TR + (size_t)l * E;
    int np = 0;
    for (int j = 0; j < n_pt; ++j) {
      const int64_t t = peer_tiers[j];
      bool present = false;
      for (int e = 0; e < E && !present; ++e) present = tr[e] == t;
      if (present) {
        peers[np] = t;
        col[np] = j;
        bw[np] = bw_pt[j];
        load[np] = LOADP[(size_t)l * n_pt + j];
        ++np;
      }
    }
    int k = plan_lfu_layer_core(U + (size_t)l * E, tr, E, tier_class, n_tc, allowed, KEEP + (size_t)l * E,
                                TOUCHED + (size_t)l * E, peers.data(), np, bw.data(), load.data(), REV_UP + (size_t)l * E,
                                REV_DN + (size_t)l * E, boost, gap_boost, gap, margin, umin, step, out + n, out_cap - n,
                                counters, margin_tier, n_mt);
    if (k < 0) return -1;
    for (int i = 0; i < k; ++i) out[n + i].pad = l;
    for (int i = 0; i < np; ++i) LOADP[(size_t)l * n_pt + col[i]] = load[i];
    n += k;
  }
  return n;
}

}  // extern "C"
