// Radix-select fast top-k with the AOT fast_topk_v2 semantics: for each row b,
// select the kTopK largest scores in [row_starts[b], row_starts[b] + lengths[b])
// and write their indices relative to row_starts[b]; order within a row is unspecified.
#include <sgl_kernel_next/tensor.h>
#include <sgl_kernel_next/utils.h>

#include <sgl_kernel_next/utils.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

namespace fast_topk_detail {

constexpr uint32_t kThreadsPerBlock = 1024;
// Each radix pass needs at most ~kTopK candidates in the threshold bin, so
// 4K entries per round (2 rounds = 8K entries = 32KB) is sufficient.
// for more than 512 of a row 2 x 10K entries (80KB; a block may have 96KB on every card since Volta): room for five
// times K = 2048, which is what the sample's way below needs. Up to 512 everything is as it was.
template <int kTopK>
struct Room {
  static constexpr bool kWide = kTopK > 512;
  static constexpr size_t kBytes = (kWide ? 20 : 8) * 1024 * sizeof(uint32_t);
  // the row's scores a sample's line is to let through: far enough above K that a sample of one in 64 (one in 103 at a million)
  // seldom falls short of it, far enough below the buffer that it seldom overflows
  static constexpr int kAim = kWide ? 4608 : 1792;
  static constexpr bool kSampled = kAim > kTopK && 2 * kAim <= int(kBytes / (2 * sizeof(int)));
};

// A row of `sampled_from` scores or more looks at a sample of them first, one of kStride, and takes the score that about Room::kAim of the row reach for its line. One scan then collects what reaches the line: if
// that is more than kTopK and no more than the staging buffer holds, the row's best are among it, whatever the sample was like -- counted, not assumed. If not, the row goes the way of the shorter
// ones, two scans and the look behind the threshold bin where that overflows.
// Why: every scan reads the whole row from the card's memory. The bins of the first pass are a quarter of a power of two wide, so scores that lie close together overflowed the buffer and cost two to
// three scans more. The sample's bins lie between its own smallest and largest score.
// The method is that of "Sample-Guided Exact Top-K Selection for Long-Context Sparse Attention" (Liu et al. 2026, arXiv 2609.08450), after the sampled selections of Floyd and Rivest (1975); no
// line of its code is here. There the target is 1.5 K with a second line; the buffer has room for eight times K = 512, so one line far enough below the K-th best does.
constexpr int kStride = 64;

// What rows leave behind (the QSA selection's count, qsa/topk_room.py): [0] rows longer than the staging buffer; of those that went through two scans [1] rows with more candidates in the threshold
// bin than it holds, [2] candidates among their best the buffer would have cost them (expected value), [3] kSeenLength - the shortest such row, [4] the most candidates in a bin; [5] rows that
// looked at a sample, [6] those it did not serve.
constexpr unsigned long long kSeenLength = 1ull << 40;

struct FastTopKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B]
  int32_t* __restrict__ indices;           // [B, kTopK]
  const int32_t* __restrict__ lengths;     // [B]
  int64_t input_stride;
  unsigned long long* seen;  // [8] or nullptr
  int32_t sampled_from;      // rows this long take their candidates by a sample; 0 = none does
};

SGL_DEVICE auto convert_to_uint8(float x) -> uint8_t {
  const __half h = __float2half_rn(x);
  const uint16_t bits = __half_as_ushort(h);
  const uint16_t key = (bits & 0x8000) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000);
  return static_cast<uint8_t>(key >> 8);
}

SGL_DEVICE auto convert_to_uint32(float x) -> uint32_t {
  const uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// When length <= kTopK, write the indices directly.
template <int kTopK>
SGL_DEVICE void naive_topk(int32_t* __restrict__ indice, int32_t length) {
  const auto tid = threadIdx.x;
  for (int i = tid; i < kTopK; i += kThreadsPerBlock) {
    indice[i] = (i < length) ? i : -1;
  }
}

// Radix-select top-k. Assumes length > kTopK (checked by the caller).
// kFirstOfEqual: scores equal to the k-th one are taken in the row's order (-0 equals 0), as torch.topk does on a card; otherwise those
// whose threads come first are.
template <int kTopK, bool kFirstOfEqual>
SGL_DEVICE void radix_select_topk(
    const float* __restrict__ input, int* __restrict__ index, int row_start, int length, unsigned long long* seen, int sampled_from) {
  int topk = kTopK;
  constexpr auto BLOCK_SIZE = kThreadsPerBlock;
  constexpr auto RADIX = 256;
  constexpr auto SMEM_INPUT_SIZE = Room<kTopK>::kBytes / (2 * sizeof(int));
  constexpr int kAim = Room<kTopK>::kAim;

  alignas(128) __shared__ int s_histogram_buf[2][RADIX + 128];
  alignas(128) __shared__ int s_counter;
  alignas(128) __shared__ int s_threshold_bin_id;
  // Exact-fallback path: refined radix digit selected in each previous
  // round (digit p of convert_to_uint32, bits [24 - 8p, 32 - 8p)).
  alignas(128) __shared__ int s_prefix_bins[4];
  alignas(128) __shared__ int s_num_input[2];
  alignas(128) __shared__ uint32_t s_range[2];  // a sample's smallest and largest key

  auto& s_histogram = s_histogram_buf[0];
  // allocate for two rounds
  extern __shared__ int s_input_idx[][SMEM_INPUT_SIZE];

  const int tx = threadIdx.x;

  const auto valued = [](float score) {
    if constexpr (kFirstOfEqual) score += 0.0f;  // (-0 becomes 0, every other score stays)
    return score;
  };

  // f(place, score) for every score of the row, four a load where the row lies on a border of sixteen bytes
  const float* const __restrict__ row = input + row_start;
  const int head = ::min(length, static_cast<int>(((16 - (reinterpret_cast<uintptr_t>(row) & 15)) & 15) / sizeof(float)));
  const int fours = (length - head) / 4;
  const auto scan = [&](auto&& f) {
    const int tail = head + 4 * fours;
    if (tx < head) f(tx, valued(row[tx]));
    if (tail + tx < length) f(tail + tx, valued(row[tail + tx]));
    for (int i = tx; i < fours; i += BLOCK_SIZE) {
      const float4 v = *reinterpret_cast<const float4*>(row + head + 4 * i);
      const int at = head + 4 * i;
      f(at, valued(v.x));
      f(at + 1, valued(v.y));
      f(at + 2, valued(v.z));
      f(at + 3, valued(v.w));
    }
  };

  const auto run_cumsum = [&] {
#pragma unroll 8
    for (int i = 0; i < 8; ++i) {
      static_assert(1 << 8 == RADIX);
      if (tx < RADIX) {
        const auto j = 1 << i;
        const auto k = i & 1;
        auto value = s_histogram_buf[k][tx];
        if (tx < RADIX - j) {
          value += s_histogram_buf[k][tx + j];
        }
        s_histogram_buf[k ^ 1][tx] = value;
      }
      __syncthreads();
    }
  };

  const bool counts = seen != nullptr && tx == 0 && length > int(SMEM_INPUT_SIZE);
  if (counts) ::atomicAdd(seen, 1ull);

  // The candidates by a sample. -> true: they are staged with their first histogram, as the two scans leave them; false: nothing is, the two scans begin with their own.
  [[maybe_unused]] const auto by_sample = [&]() -> bool {
    const int stride = ::max(kStride, (length + int(SMEM_INPUT_SIZE) - 1) / int(SMEM_INPUT_SIZE));
    const int n = length / stride;
    const int want = (kAim + stride - 1) / stride, most = 3 * want / 2;
    auto* const s_key = reinterpret_cast<uint32_t*>(s_input_idx[1]);
    if (tx < RADIX + 1) s_histogram[tx] = 0;
    if (tx == 0) s_range[0] = 0xffffffffu, s_range[1] = 0;
    __syncthreads();

    uint32_t low = 0xffffffffu, high = 0;
    for (int i = tx; i < n; i += BLOCK_SIZE) {
      // (a place of its own inside every stride: scores may repeat with the places)
      const auto key = convert_to_uint32(valued(row[i * stride + static_cast<int>(((static_cast<uint32_t>(i) * 2654435769u) >> 16) % stride)]));
      s_key[i] = key;
      low = ::min(low, key);
      high = ::max(high, key);
    }
    low = __reduce_min_sync(0xffffffffu, low);
    high = __reduce_max_sync(0xffffffffu, high);
    if ((tx & 31) == 0) {
      ::atomicMin(&s_range[0], low);
      ::atomicMax(&s_range[1], high);
    }
    __syncthreads();

    // 256 bins from the smallest to the largest of the sample; as long as the one the line falls into holds too many, 256 more inside it (one score far from the others makes the first ones wide)
    uint32_t line = s_range[0];
    int above = 0, reach = n, width = 32;
    int shift = ::max(0, 24 - __clz(s_range[1] - s_range[0]));
    for (;;) {
      for (int i = tx; i < n; i += BLOCK_SIZE) {
        const uint32_t key = s_key[i], from = key - line;
        if (key >= line && (width >= 32 || (from >> width) == 0)) ::atomicAdd(&s_histogram[from >> shift], 1);
      }
      __syncthreads();
      run_cumsum();
      if (tx < RADIX && above + s_histogram[tx] >= want && above + s_histogram[tx + 1] < want) s_threshold_bin_id = tx;
      __syncthreads();
      const int bin = s_threshold_bin_id;
      reach = above + s_histogram[bin];
      above += s_histogram[bin + 1];
      line += static_cast<uint32_t>(bin) << shift;
      __syncthreads();
      if (tx < RADIX + 1) s_histogram[tx] = 0;
      if (reach <= most || shift == 0) break;
      width = shift;
      shift = ::max(0, shift - 8);
      __syncthreads();
    }
    if (tx == 0) s_num_input[0] = s_counter = 0;
    __syncthreads();
    if (reach > most) return false;  // (too many equal scores: they would not fit)

    scan([&](int at, float score) {
      const auto key = convert_to_uint32(score);
      if (key >= line) {
        const auto pos = ::atomicAdd(&s_num_input[0], 1);
        if (pos < int(SMEM_INPUT_SIZE)) {
          s_input_idx[0][pos] = at;
          ::atomicAdd(&s_histogram[key >> 24], 1);
        }
      }
    });
    __syncthreads();
    const int found = s_num_input[0];
    __syncthreads();
    return found > kTopK && found <= int(SMEM_INPUT_SIZE);
  };

  bool staged = false;
  if constexpr (Room<kTopK>::kSampled) {
    if (sampled_from > 0 && length >= ::max(sampled_from, int(SMEM_INPUT_SIZE))) {
      staged = by_sample();
      if (counts) {
        ::atomicAdd(seen + 5, 1ull);
        if (!staged) ::atomicAdd(seen + 6, 1ull);
      }
    }
  }

  int coarse_threshold_bin = -1;
  if (!staged) {
    // stage 1: 8bit coarse histogram
    if (tx < RADIX + 1) s_histogram[tx] = 0;
    __syncthreads();

    scan([&](int, float score) { ::atomicAdd(&s_histogram[convert_to_uint8(score)], 1); });
    __syncthreads();

    run_cumsum();
    if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
      s_threshold_bin_id = tx;
      s_num_input[0] = 0;
      s_counter = 0;
    }
    __syncthreads();

    coarse_threshold_bin = s_threshold_bin_id;
    topk -= s_histogram[coarse_threshold_bin + 1];

    if (topk == 0) {
      scan([&](int at, float score) {
        if (static_cast<int>(convert_to_uint8(score)) > coarse_threshold_bin) index[::atomicAdd(&s_counter, 1)] = at;
      });
      __syncthreads();
      return;
    }
    __syncthreads();
    if (tx < RADIX + 1) {
      s_histogram[tx] = 0;
    }
    __syncthreads();

    scan([&](int at, float score) {
      const auto bin = static_cast<int>(convert_to_uint8(score));
      if (bin > coarse_threshold_bin) {
        index[::atomicAdd(&s_counter, 1)] = at;
      } else if (bin == coarse_threshold_bin) {
        const auto pos = ::atomicAdd(&s_num_input[0], 1);
        // fuse the histogram computation here
        if (pos < int(SMEM_INPUT_SIZE)) {
          s_input_idx[0][pos] = at;
          ::atomicAdd(&s_histogram[convert_to_uint32(score) >> 24], 1);
        }
      }
    });
    __syncthreads();
  }

  // The staging buffer is a capacity bound, not a correctness bound: a
  // concentrated row can place far more than SMEM_INPUT_SIZE candidates in
  // the threshold bin (sgl-project/sglang#36807). Overflowing candidates
  // were dropped above *together with* their fused histogram contributions,
  // so the staged subset no longer represents the threshold-bin population.
  // Detect the overflow and refine from a full-row rescan instead; the fast
  // path below is unchanged.
  const bool overflow = s_num_input[0] > int(SMEM_INPUT_SIZE);
  if (overflow && counts) {
    const auto found = static_cast<unsigned long long>(s_num_input[0]);
    ::atomicAdd(seen + 1, 1ull);
    ::atomicAdd(seen + 2, ((found - SMEM_INPUT_SIZE) * topk + found / 2) / found);
    ::atomicMax(seen + 3, kSeenLength - static_cast<unsigned long long>(length));
    ::atomicMax(seen + 4, found);
  }
  if (overflow) {
    if (tx < RADIX + 1) {
      s_histogram[tx] = 0;
    }
    __syncthreads();
    scan([&](int, float score) {
      if (static_cast<int>(convert_to_uint8(score)) == coarse_threshold_bin) ::atomicAdd(&s_histogram[convert_to_uint32(score) >> 24], 1);
    });
    __syncthreads();
  }

  bool tied = false;  // more scores equal the k-th one than there are places left (kFirstOfEqual)

  // stage 2: refine with 8bit radix passes
#pragma unroll 4
  for (int round = 0; round < 4; ++round) {
    __shared__ int s_last_remain;
    const auto r_idx = round % 2;

    // clip here to prevent overflow
    const auto _raw_num_input = s_num_input[r_idx];
    const auto num_input = (_raw_num_input < int(SMEM_INPUT_SIZE)) ? _raw_num_input : int(SMEM_INPUT_SIZE);

    run_cumsum();
    if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
      s_threshold_bin_id = tx;
      s_prefix_bins[round] = tx;
      s_num_input[r_idx ^ 1] = 0;
      s_last_remain = topk - s_histogram[tx + 1];
    }
    __syncthreads();

    const auto threshold_bin = s_threshold_bin_id;
    topk -= s_histogram[threshold_bin + 1];

    // Overflow fallback: rescan the full row; a candidate qualifies iff its
    // coarse fp16 bin and its refined radix digits so far all match.
    const int scan_len = overflow ? length : num_input;
    if (topk == 0) {
      for (int i = tx; i < scan_len; i += BLOCK_SIZE) {
        int idx;
        if (overflow) {
          idx = i;
          const auto raw = valued(input[idx + row_start]);
          if (static_cast<int>(convert_to_uint8(raw)) != coarse_threshold_bin) continue;
          const auto key = convert_to_uint32(raw);
          bool ok = true;
          for (int p = 0; p < round; ++p) {
            if (((key >> (24 - 8 * p)) & 0xFF) != s_prefix_bins[p]) {
              ok = false;
              break;
            }
          }
          if (!ok) continue;
        } else {
          idx = s_input_idx[r_idx][i];
        }
        const auto offset = 24 - round * 8;
        const auto bin = (convert_to_uint32(valued(input[idx + row_start])) >> offset) & 0xFF;
        if (bin > threshold_bin) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        }
      }
      __syncthreads();
      break;
    } else {
      __syncthreads();
      if (tx < RADIX + 1) {
        s_histogram[tx] = 0;
      }
      __syncthreads();
      for (int i = tx; i < scan_len; i += BLOCK_SIZE) {
        int idx;
        float raw_input;
        if (overflow) {
          idx = i;
          raw_input = valued(input[idx + row_start]);
          if (static_cast<int>(convert_to_uint8(raw_input)) != coarse_threshold_bin) continue;
          const auto key = convert_to_uint32(raw_input);
          bool ok = true;
          for (int p = 0; p < round; ++p) {
            if (((key >> (24 - 8 * p)) & 0xFF) != s_prefix_bins[p]) {
              ok = false;
              break;
            }
          }
          if (!ok) continue;
        } else {
          idx = s_input_idx[r_idx][i];
          raw_input = valued(input[idx + row_start]);
        }
        const auto offset = 24 - round * 8;
        const auto bin = (convert_to_uint32(raw_input) >> offset) & 0xFF;
        if (bin > threshold_bin) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        } else if (bin == threshold_bin) {
          if (round == 3) {
            if constexpr (!kFirstOfEqual) {  // (else below, all passes behind it)
              const auto pos = ::atomicAdd(&s_last_remain, -1);
              if (pos > 0) {
                index[kTopK - pos] = idx;
              }
            }
          } else if (overflow) {
            // Next round rescans the full row: only the fused histogram
            // contribution is needed, no staging.
            const auto key = convert_to_uint32(raw_input);
            const auto sub_bin = (key >> (offset - 8)) & 0xFF;
            ::atomicAdd(&s_histogram[sub_bin], 1);
          } else {
            const auto pos = ::atomicAdd(&s_num_input[r_idx ^ 1], 1);
            if (pos < int(SMEM_INPUT_SIZE)) {
              // fuse the histogram computation here
              s_input_idx[r_idx ^ 1][pos] = idx;
              const auto bin = convert_to_uint32(raw_input);
              const auto sub_bin = (bin >> (offset - 8)) & 0xFF;
              ::atomicAdd(&s_histogram[sub_bin], 1);
            }
          }
        }
      }
      __syncthreads();
      tied = kFirstOfEqual && round == 3;
    }
  }

  // All passes are through and `topk` places are left for the scores of the k-th one's size, of which there are more. Their places in the row are
  // looked at the way the scores were, 256 stretches at a time: every one in front of `end` is taken.
  if constexpr (kFirstOfEqual) {
    if (tied) {
      const uint32_t last = (static_cast<uint32_t>(s_prefix_bins[0]) << 24) | (static_cast<uint32_t>(s_prefix_bins[1]) << 16) |
                            (static_cast<uint32_t>(s_prefix_bins[2]) << 8) | static_cast<uint32_t>(s_prefix_bins[3]);
      const int waiting = ::min(s_num_input[1], int(SMEM_INPUT_SIZE));
      const auto each = [&](auto&& f) {
        if (overflow) {
          scan([&](int at, float score) {
            if (convert_to_uint32(score) == last) f(at);
          });
        } else {
          for (int i = tx; i < waiting; i += BLOCK_SIZE) {
            const int at = s_input_idx[1][i];
            if (convert_to_uint32(valued(row[at])) == last) f(at);
          }
        }
      };
      int end = 0;
      for (int shift = ::max(0, 24 - __clz(static_cast<uint32_t>(length)));; shift = ::max(0, shift - 8)) {
        if (tx < RADIX + 1) s_histogram[tx] = 0;
        __syncthreads();
        each([&](int at) {
          const int stretch = (at - end) >> shift;
          if (at >= end && stretch < RADIX) ::atomicAdd(&s_histogram[RADIX - 1 - stretch], 1);
        });
        __syncthreads();
        run_cumsum();
        if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) s_threshold_bin_id = tx;
        __syncthreads();
        const int bin = s_threshold_bin_id;
        topk -= s_histogram[bin + 1];
        end += (RADIX - 1 - bin) << shift;
        __syncthreads();
        if (topk == 0) break;  // (a stretch of one place holds one of them: at the latest then)
      }
      each([&](int at) {
        if (at < end) index[::atomicAdd(&s_counter, 1)] = at;
      });
      __syncthreads();
    }
  }
}

template <int kTopK, bool kUsePDL, bool kFirstOfEqual = false>
__global__ __launch_bounds__(fast_topk_detail::kThreadsPerBlock) void fast_topk_kernel(
    const fast_topk_detail::FastTopKParams __grid_constant__ params) {
  using namespace fast_topk_detail;
  device::PDLWaitPrimary<kUsePDL>();

  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto row_start = params.row_starts[bid];
  const auto length = params.lengths[bid];
  const auto indice = params.indices + bid * kTopK;
  const auto score = params.input + bid * params.input_stride;
  if (length <= kTopK) {
    naive_topk<kTopK>(indice, length);
  } else {
    radix_select_topk<kTopK, kFirstOfEqual>(score, indice, row_start, length, params.seen, params.sampled_from);
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace fast_topk_detail

/**
 * \brief Per-row top-k selection over ragged rows of a fp32 score matrix.
 *
 * Row b selects the kTopK largest values in
 * score[b, row_starts[b] : row_starts[b] + lengths[b]) and writes their
 * indices (relative to row_starts[b]) into indices[b]. Unfilled slots are
 * -1 when lengths[b] < kTopK. seen: int64 [8] that rows add to (kSeenLength
 * above), or an empty tensor. sampled_from: the length from which a row takes its
 * candidates by a sample and one scan (0 = never); the choice is exact either way.
 * kFirstOfEqual: of equal scores at the last place those that come first in the row,
 * otherwise any of them.
 */
template <int kTopK, bool kUsePDL, bool kFirstOfEqual = false>
struct FastTopKKernel {
  static constexpr auto kernel = fast_topk_detail::fast_topk_kernel<kTopK, kUsePDL, kFirstOfEqual>;

  static void
  run(const tvm::ffi::TensorView score,
      const tvm::ffi::TensorView row_starts,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView lengths,
      const tvm::ffi::TensorView seen,
      const int64_t sampled_from) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto L = SymbolicSize{"length"};
    auto S = SymbolicSize{"input_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(score);
    TensorMatcher({B})  // row_starts
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(row_starts);
    TensorMatcher({B, kTopK})  // indices
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(indices);
    TensorMatcher({B})  // lengths
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(lengths);
    if (seen.numel() > 0) {
      TensorMatcher({8}).with_dtype<int64_t>().with_device(device).verify(seen);
    }

    const auto params = fast_topk_detail::FastTopKParams{
        .input = static_cast<const float*>(score.data_ptr()),
        .row_starts = static_cast<const int32_t*>(row_starts.data_ptr()),
        .indices = static_cast<int32_t*>(indices.data_ptr()),
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .input_stride = S.unwrap(),
        .seen = seen.numel() > 0 ? static_cast<unsigned long long*>(seen.data_ptr()) : nullptr,
        .sampled_from = static_cast<int32_t>(::min(::max(sampled_from, int64_t{0}), int64_t{1} << 30)),
    };

    const auto num_rows = static_cast<uint32_t>(B.unwrap());
    if constexpr (fast_topk_detail::Room<kTopK>::kWide) {
      // more than the 48KB a kernel may have unasked; idempotent, a few hundred ns
      RuntimeDeviceCheck(cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(fast_topk_detail::Room<kTopK>::kBytes)));
    }
    LaunchKernel(num_rows, fast_topk_detail::kThreadsPerBlock, device.unwrap(), fast_topk_detail::Room<kTopK>::kBytes)
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
