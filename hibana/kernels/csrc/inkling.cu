// Inkling 2 decode kernels: a layer visit's steps for a few rows (a request each, or a request's verified rows) around
// its experts' products, inside captured graphs (fixed grids, sizes from the tensors). A visit is bound by memory
// traffic, and one block draws only about 5 GB/s of cold weights, so whatever reads more than a few tens of KB spreads
// over many blocks.

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

namespace cg = cooperative_groups;

__device__ __forceinline__ float bf16_to_float(uint16_t h) { return __uint_as_float(static_cast<uint32_t>(h) << 16); }

__device__ __forceinline__ uint16_t float_to_bf16(float f) {
  const uint32_t u = __float_as_uint(f);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);  // round to nearest even
}

__device__ __forceinline__ float round_bf16(float v) { return bf16_to_float(float_to_bf16(v)); }

constexpr int kHeadDim = 128;

// ---------------------------------------------------------------------------------------------------- decode glue
//
// The steps between a decode row's projections: `mix` (four launches when gated, else one), `conv`, `prep` and `route`.

constexpr int kMixThreads = 256;
constexpr int kMixPer = 9;  // values a thread holds: a row of 2,304 over the block
constexpr float kEps = 1e-6f;

// A glue kernel's time is its threads' chains of dependent loads, not its arithmetic, so each reads what it needs in
// runs of independent loads into registers before computing (the mix: 13 us an output value by value, 2-3 in runs).

// The sum of every thread's `v`, returned to all of them. scratch: one float a warp.
__device__ __forceinline__ float block_sum(float v, float* scratch) {
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  if ((threadIdx.x & 31) == 0) {
    scratch[threadIdx.x >> 5] = v;
  }
  __syncthreads();
  float total = 0.f;
  for (int w = 0; w < static_cast<int>(blockDim.x) / 32; ++w) {
    total += scratch[w];
  }
  __syncthreads();
  return total;
}

// The sums of every thread's v[0 .. N) over a block of kMixThreads, in place. scratch: [warps][N], which no other
// reduction of the kernel uses (so one barrier serves).
template <int N>
__device__ __forceinline__ void block_sums(float (&v)[N], float* scratch) {
#pragma unroll
  for (int n = 0; n < N; ++n) {
    for (int off = 16; off > 0; off >>= 1) {
      v[n] += __shfl_xor_sync(0xffffffffu, v[n], off);
    }
    if ((threadIdx.x & 31) == 0) {
      scratch[(threadIdx.x >> 5) * N + n] = v[n];
    }
  }
  __syncthreads();
  float part[kMixThreads / 32][N];
#pragma unroll
  for (int w = 0; w < kMixThreads / 32; ++w) {
#pragma unroll
    for (int n = 0; n < N; ++n) {
      part[w][n] = scratch[w * N + n];
    }
  }
#pragma unroll
  for (int n = 0; n < N; ++n) {
    v[n] = 0.f;
#pragma unroll
    for (int w = 0; w < kMixThreads / 32; ++w) {
      v[n] += part[w][n];
    }
  }
}

// grid (rows, outputs), a block an output, over the row's kCount normalized states and rms(partial):
//   m = sum_n softmax_n(S_n . query / sqrt(H)) S_n
//   out = BF16(rms(m) * weight);
//   or, for a gated input (`gated` given): m, the message msg (the same mix of the row's two message sources by
//   message query g0 + j) and `pair` = BF16 [rms(m) | rms(msg)], for the gate kernels below.
// states [rows, slots, H] FP32; partial [rows, H] BF16 or FP32; queries [Q, H] (output j reads min(j, Q - 1));
// sources [rows, 2, H], message queries [G, H]; gated, message [outputs, rows, H]; pair [outputs, rows, 2 H].
template <bool kPartialBf16, int kCount>
__global__ void __launch_bounds__(kMixThreads) mix_kernel(
    const float* __restrict__ states, int slots, const void* __restrict__ partial, const float* __restrict__ queries, int nq,
    const float* __restrict__ sources, const float* __restrict__ msg_queries, int g0, float* __restrict__ gated,
    float* __restrict__ message, uint16_t* __restrict__ pair, const float* __restrict__ weight, uint16_t* __restrict__ out) {
  constexpr int hidden = kMixThreads * kMixPer, terms = kCount + 4;
  __shared__ float scratch[kMixThreads / 32 * terms];
  __shared__ float scratch2[kMixThreads / 32 * 2];
  const int row = blockIdx.x, j = blockIdx.y, t = threadIdx.x, rows = gridDim.x;
  const bool merge = gated != nullptr;
  const float* S = states + static_cast<int64_t>(row) * slots * hidden + t;
  const float* q = queries + static_cast<int64_t>(min(j, nq - 1)) * hidden + t;
  const int64_t own_at = static_cast<int64_t>(row) * hidden + t;
  float own[kMixPer], qv[kMixPer], s[kCount + 1][kMixPer], a[kMixPer], b[kMixPer], mq[kMixPer];
#pragma unroll
  for (int i = 0; i < kMixPer; ++i) {
    if constexpr (kPartialBf16) {
      own[i] = bf16_to_float(reinterpret_cast<const uint16_t*>(partial)[own_at + i * kMixThreads]);
    } else {
      own[i] = reinterpret_cast<const float*>(partial)[own_at + i * kMixThreads];
    }
    qv[i] = q[i * kMixThreads];
#pragma unroll
    for (int n = 0; n < kCount; ++n) {
      s[n][i] = S[n * hidden + i * kMixThreads];
    }
    a[i] = b[i] = mq[i] = 0.f;
  }
  if (merge) {
    const float* src = sources + static_cast<int64_t>(row) * 2 * hidden + t;
    const float* mqp = msg_queries + static_cast<int64_t>(g0 + j) * hidden + t;
#pragma unroll
    for (int i = 0; i < kMixPer; ++i) {
      a[i] = src[i * kMixThreads];
      b[i] = src[hidden + i * kMixThreads];
      mq[i] = mqp[i * kMixThreads];
    }
  }
  float sums[terms];  // own . own, own . query, the message sources . message query, then each state . query
#pragma unroll
  for (int n = 0; n < terms; ++n) {
    sums[n] = 0.f;
  }
#pragma unroll
  for (int i = 0; i < kMixPer; ++i) {
    sums[0] = fmaf(own[i], own[i], sums[0]);
    sums[1] = fmaf(own[i], qv[i], sums[1]);
    sums[2] = fmaf(a[i], mq[i], sums[2]);
    sums[3] = fmaf(b[i], mq[i], sums[3]);
#pragma unroll
    for (int n = 0; n < kCount; ++n) {
      sums[4 + n] = fmaf(s[n][i], qv[i], sums[4 + n]);
    }
  }
  block_sums(sums, scratch);
  const float inv_h = 1.f / static_cast<float>(hidden), root = rsqrtf(static_cast<float>(hidden));
  const float own_scale = rsqrtf(sums[0] * inv_h + kEps);
  float share[kCount + 1];
  float top = share[kCount] = sums[1] * own_scale * root, total = 0.f;
#pragma unroll
  for (int n = 0; n < kCount; ++n) {
    share[n] = sums[4 + n] * root;
    top = fmaxf(top, share[n]);
  }
#pragma unroll
  for (int n = 0; n <= kCount; ++n) {
    share[n] = expf(share[n] - top);
    total += share[n];
  }
  const float wa = 1.f / (1.f + expf((sums[3] - sums[2]) * root)), wb = 1.f - wa;
  float m[kMixPer], squares[2] = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < kMixPer; ++i) {
    float v = share[kCount] * own[i] * own_scale;
#pragma unroll
    for (int n = 0; n < kCount; ++n) {
      v = fmaf(share[n], s[n][i], v);
    }
    m[i] = v / total;
    a[i] = wa * a[i] + wb * b[i];  // the message
    squares[0] = fmaf(m[i], m[i], squares[0]);
    squares[1] = fmaf(a[i], a[i], squares[1]);
  }
  block_sums(squares, scratch2);
  const float scale = rsqrtf(squares[0] * inv_h + kEps);
  const int64_t at = (static_cast<int64_t>(j) * rows + row) * hidden + t;  // [outputs, rows, H]
  if (merge) {  // the gate kernels take it from here
    const float msg_scale = rsqrtf(squares[1] * inv_h + kEps);
#pragma unroll
    for (int i = 0; i < kMixPer; ++i) {
      gated[at + i * kMixThreads] = m[i];
      message[at + i * kMixThreads] = a[i];
      pair[2 * at - t + i * kMixThreads] = float_to_bf16(m[i] * scale);
      pair[2 * at - t + hidden + i * kMixThreads] = float_to_bf16(a[i] * msg_scale);
    }
    return;
  }
  const float* w = weight + static_cast<int64_t>(j) * hidden + t;
#pragma unroll
  for (int i = 0; i < kMixPer; ++i) {
    qv[i] = w[i * kMixThreads];
  }
#pragma unroll
  for (int i = 0; i < kMixPer; ++i) {
    out[at + i * kMixThreads] = float_to_bf16(m[i] * scale * qv[i]);
  }
}

// grid (rows): out = x rsqrt(mean(x^2) + eps) (* weight) over rows of `width` <= 2,304, as BF16 or FP32, row r written
// at out + r * out_stride elements.
template <bool kInBf16, bool kOutBf16>
__global__ void __launch_bounds__(kMixThreads) rms_kernel(const void* __restrict__ x, const float* __restrict__ weight,
                                                          void* __restrict__ out, int64_t out_stride, int width, float eps) {
  __shared__ float scratch[kMixThreads / 32];
  const int64_t row = blockIdx.x;
  const int t = threadIdx.x;
  float v[kMixPer], w[kMixPer];
#pragma unroll
  for (int i = 0; i < kMixPer; ++i) {
    const int h = t + i * kMixThreads;
    v[i] = 0.f;
    w[i] = 1.f;
    if (h < width) {
      if constexpr (kInBf16) {
        v[i] = bf16_to_float(reinterpret_cast<const uint16_t*>(x)[row * width + h]);
      } else {
        v[i] = reinterpret_cast<const float*>(x)[row * width + h];
      }
      if (weight != nullptr) {
        w[i] = weight[h];
      }
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < kMixPer; ++i) {
    ss = fmaf(v[i], v[i], ss);
  }
  const float scale = rsqrtf(block_sum(ss, scratch) / static_cast<float>(width) + eps);
#pragma unroll
  for (int i = 0; i < kMixPer; ++i) {
    const int h = t + i * kMixThreads;
    if (h < width) {
      const float value = weight != nullptr ? v[i] * scale * w[i] : v[i] * scale;
      if constexpr (kOutBf16) {
        reinterpret_cast<uint16_t*>(out)[row * out_stride + h] = float_to_bf16(value);
      } else {
        reinterpret_cast<float*>(out)[row * out_stride + h] = value;
      }
    }
  }
}
// grid (rows): a prefill block state as its BF16 row and the scale `rms_kernel` normalizes it by (the same sum, the same
// rsqrt), so value * scale is rms_kernel's FP32 output bit for bit: x [R, W] BF16 -> values[r * stride], scales[r * slots].
__global__ void __launch_bounds__(kMixThreads) state_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ values,
                                                            float* __restrict__ scales, int64_t stride, int64_t slots, int width,
                                                            float eps) {
  __shared__ float scratch[kMixThreads / 32];
  const int64_t row = blockIdx.x;
  const int t = threadIdx.x;
  float v[kMixPer];
#pragma unroll
  for (int i = 0; i < kMixPer; ++i) {
    const int h = t + i * kMixThreads;
    v[i] = 0.f;
    if (h < width) {
      const uint16_t raw = x[row * width + h];
      v[i] = bf16_to_float(raw);
      values[row * stride + h] = raw;
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < kMixPer; ++i) {
    ss = fmaf(v[i], v[i], ss);
  }
  const float scale = rsqrtf(block_sum(ss, scratch) / static_cast<float>(width) + eps);
  if (t == 0) {
    scales[row * slots] = scale;
  }
}
// The message gate, m <- (1 - tanh(forget low)) m + tanh(gain low) msg with low = down [rms(m); rms(msg)], then
// rms(m) * weight. A gate reads 1.2 MB of weights, so `low` runs on `gemv` (`bmm` past four rows) and the steps after
// it spread over many blocks (one block took 300 us).

// grid (H / 64, outputs, ceil(rows / R)): the gated values in place, and each (row, 64 channels)'s sum of their
// squares. Four threads a channel each hold a quarter of the channel's forget and gain rows (rank 64) in registers and
// run the block's R rows past them, so a gate's 0.6 MB of forget and gain weights are read once per R rows, not once
// per row (that took 0.28 ms at 128 rows of three gates). Each value is a quarter's 16 products in order, the quarters
// added in order, and each sum is in `block_sum`'s order, so a row's results do not depend on R.
// low: row r of gate j at low + r * low_row + j * low_out, BF16; forget, gain [G, H, 64] BF16; squares [outputs * rows, H / 64].
template <int R>
__global__ void __launch_bounds__(256) gate_apply_kernel(float* __restrict__ gated, const float* __restrict__ message,
                                                         const uint16_t* __restrict__ low, int64_t low_row, int64_t low_out,
                                                         const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain,
                                                         float* __restrict__ squares, int rows, int g0, int hidden) {
  constexpr int kRank = 64, kWidth = kRank / 4;
  __shared__ float scratch[R][8];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32, j = blockIdx.y, g = g0 + j;
  const int h = 64 * blockIdx.x + t / 4, run = t % 4;
  const int64_t wat = (static_cast<int64_t>(g) * hidden + h) * kRank + run * kWidth;
  float fw[kWidth], gw[kWidth];
  {
    const uint4* fp = reinterpret_cast<const uint4*>(forget + wat);
    const uint4* gp = reinterpret_cast<const uint4*>(gain + wat);
    const uint4 f0 = fp[0], f1 = fp[1], q0 = gp[0], q1 = gp[1];
    const uint32_t fv[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w}, gv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      fw[2 * i] = __uint_as_float(fv[i] << 16);
      fw[2 * i + 1] = __uint_as_float(fv[i] & 0xFFFF0000u);
      gw[2 * i] = __uint_as_float(gv[i] << 16);
      gw[2 * i + 1] = __uint_as_float(gv[i] & 0xFFFF0000u);
    }
  }
  const int first = blockIdx.z * R, count = min(R, rows - first);
  for (int i = 0; i < count; ++i) {
    const int row = first + i;
    const uint4* lp = reinterpret_cast<const uint4*>(low + row * low_row + j * low_out + run * kWidth);
    const uint4 l0 = lp[0], l1 = lp[1];
    const uint32_t lv[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
    float f = 0.f, m = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float a = __uint_as_float(lv[k] << 16), b = __uint_as_float(lv[k] & 0xFFFF0000u);
      f = fmaf(fw[2 * k], a, f);
      m = fmaf(gw[2 * k], a, m);
      f = fmaf(fw[2 * k + 1], b, f);
      m = fmaf(gw[2 * k + 1], b, m);
    }
    const float f1 = __shfl_down_sync(0xffffffffu, f, 1), f2 = __shfl_down_sync(0xffffffffu, f, 2), f3 = __shfl_down_sync(0xffffffffu, f, 3);
    const float m1 = __shfl_down_sync(0xffffffffu, m, 1), m2 = __shfl_down_sync(0xffffffffu, m, 2), m3 = __shfl_down_sync(0xffffffffu, m, 3);
    float square = 0.f;
    if (run == 0) {
      f = f + f1 + f2 + f3;
      m = m + m1 + m2 + m3;
      const int64_t at = (static_cast<int64_t>(j) * rows + row) * hidden + h;
      const float value = (1.f - tanhf(f)) * gated[at] + tanhf(m) * message[at];
      gated[at] = value;
      square = value * value;
    }
    for (int off = 16; off > 0; off >>= 1) {
      square += __shfl_xor_sync(0xffffffffu, square, off);
    }
    if (lane == 0) {
      scratch[i][warp] = square;
    }
  }
  __syncthreads();
  if (t < count) {
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      total += scratch[t][w];
    }
    squares[(static_cast<int64_t>(j) * rows + first + t) * (hidden / 64) + blockIdx.x] = total;
  }
}

// grid (outputs * rows, H / 256), a thread a channel: out = BF16(rms(gated) * weight[output]).
__global__ void __launch_bounds__(256) gate_norm_kernel(const float* __restrict__ gated, const float* __restrict__ squares,
                                                        const float* __restrict__ weight, uint16_t* __restrict__ out, int rows, int hidden) {
  __shared__ float scratch[8];
  const int po = blockIdx.x, parts = hidden / 64;
  const int64_t at = static_cast<int64_t>(po) * hidden + blockIdx.y * 256 + threadIdx.x;
  const float value = gated[at], w = weight[static_cast<int64_t>(po / rows) * hidden + blockIdx.y * 256 + threadIdx.x];
  const float total = block_sum(static_cast<int>(threadIdx.x) < parts ? squares[static_cast<int64_t>(po) * parts + threadIdx.x] : 0.f, scratch);
  out[at] = float_to_bf16(value * rsqrtf(total / static_cast<float>(hidden) + kEps) * w);
}
// Rows come `steps` to a sequence (decode: one; verification: the pending token and its drafts), and a stream's
// convolution reads the sequence's last three inputs before the row's own: this forward's rows where there are any,
// the sequence's stored window (oldest first) before them. `Stream` is one channel of one row's view of that.
struct Stream {
  const uint16_t* x;       // the channel in the sequence's first row
  int64_t stride;          // elements between rows of x
  const uint16_t* window;  // the channel in the stored window's oldest row
  int64_t width;           // elements between the window's rows
  __device__ __forceinline__ uint16_t at(int step) const { return step >= 0 ? x[step * stride] : window[(3 + step) * width]; }
};

// taps . the inputs at steps j - 3 .. j (taps: oldest first), and the window after step j written to `after`: the
// stored window itself for a decode row (each value is read before its place is written), a snapshot for a verified one.
__device__ __forceinline__ float conv_step(const Stream& in, int j, uint16_t* __restrict__ after, const float* __restrict__ taps) {
  const uint16_t v3 = in.at(j - 3), v2 = in.at(j - 2), v1 = in.at(j - 1), v0 = in.at(j);
  after[0] = v2;
  after[in.width] = v1;
  after[2 * in.width] = v0;
  return taps[0] * bf16_to_float(v3) + taps[1] * bf16_to_float(v2) + taps[2] * bf16_to_float(v1) + taps[3] * bf16_to_float(v0);
}

// grid (rows, H / 256), a thread a channel (one block a row took 14 us: its taps and window are 50 KB of cold reads).
// c = BF16((conv(x) + x) / sqrt(5)) on the visit's stream at `offset`; then by mode
//   0: residual = c                                                                (a layer that opens a block)
//   1: residual = hidden + c
//   2: out = BF16(residual + c)                                                    (the MLP stream: the next hidden)
// state: [slots, visits, 3, width] BF16; a sequence's window is at slots[sequence]. windows: null (the window after
// the row replaces the stored one) or [sequences, win_steps, visits, 3, width], the window after each row.
__global__ void __launch_bounds__(256) conv_kernel(
    const uint16_t* __restrict__ x, const float* __restrict__ taps, uint16_t* __restrict__ state, const int32_t* __restrict__ slots,
    int64_t slot_elems, int64_t at, int64_t width, uint16_t* __restrict__ windows, int steps, int win_steps,
    const uint16_t* __restrict__ hidden_in, float* __restrict__ residual, uint16_t* __restrict__ out, int mode, int hidden) {
  const int row = blockIdx.x, h = blockIdx.y * 256 + threadIdx.x;
  const int seq = row / steps, j = row % steps;
  uint16_t* window = state + slots[seq] * slot_elems + at;
  uint16_t* after = windows == nullptr ? window : windows + (static_cast<int64_t>(seq) * win_steps + j) * slot_elems + at;
  const int64_t base = static_cast<int64_t>(row) * hidden;
  const Stream in{x + static_cast<int64_t>(seq) * steps * hidden + h, hidden, window + h, width};
  const float c = round_bf16((conv_step(in, j, after + h, taps + 4 * h) + bf16_to_float(x[base + h])) * rsqrtf(5.f));
  if (mode == 2) {
    out[base + h] = float_to_bf16(residual[base + h] + c);
  } else {
    residual[base + h] = mode == 0 ? c : bf16_to_float(hidden_in[base + h]) + c;
  }
}
__device__ __forceinline__ uint8_t float_to_e4m3(float f) {
  const float a = fabsf(f);
  const uint32_t sign = f < 0.f ? 0x80u : 0u;
  if (!(a < 448.f)) {
    return static_cast<uint8_t>(sign | 0x7Eu);
  }
  int e = ilogbf(fmaxf(a, 1e-30f));
  uint32_t code;
  if (e < -6) {
    code = static_cast<uint32_t>(rintf(ldexpf(a, 9)));  // subnormals: steps of 2^-9; 8 carries into the first normal
  } else {
    uint32_t m = static_cast<uint32_t>(rintf(ldexpf(a, 3 - e)));  // [8, 16]
    if (m == 16u) {
      m = 8u;
      ++e;
    }
    code = (static_cast<uint32_t>(e + 7) << 3) | (m - 8u);
  }
  return static_cast<uint8_t>(sign | min(code, 0x7Eu));
}

constexpr int kPrepThreads = 1024;

// grid (rows, 3): tasks 0 queries, relative states and sinks, 1 keys, 2 values.
//   pq [rows, >= 2 heads*128 + heads*d_rel + heads] BF16 = q | relative states | output gate | sink
//   pk, pv [rows, kv (+ kv_heads * 4 dynamic taps)] BF16
//   q = clip(pq_q * q_scale) (* tau);  rel = clip(pq_r * r_scale) (* tau) rounded to BF16 (FP32 [rows, heads, d_rel]:
//   decode's attention, `inkling_attention.py`, multiplies it by the bias projection for the keys it reads);  sink FP32
//   k = clip(BF16((conv(pk) + pk) / n)),  v = rms(BF16((conv(pv) + pv) / n)), written to page `pages[row]` of the pools
//   (n = sqrt(5), sqrt(9) for full)
//   taps: [kv, 4] the current token last (sliding), or [kv, 4] by backward distance plus the row's dynamic taps (full)
template <bool kFp8>
__global__ void __launch_bounds__(kPrepThreads) prep_kernel(
    const uint16_t* __restrict__ pq, int64_t pq_stride, const uint16_t* __restrict__ pk, const uint16_t* __restrict__ pv,
    int64_t pkv_stride, const float* __restrict__ q_scale, const float* __restrict__ r_scale,
    const float* __restrict__ k_taps, const float* __restrict__ v_taps, const int64_t* __restrict__ positions,
    uint16_t* __restrict__ state, const int32_t* __restrict__ slots, int64_t slot_elems, int64_t at, int64_t width,
    uint16_t* __restrict__ windows, int steps, int win_steps, uint8_t* __restrict__ k_pool, uint8_t* __restrict__ v_pool, const int32_t* __restrict__ pages,
    uint16_t* __restrict__ q_out, float* __restrict__ rel_out, float* __restrict__ sink_out,
    int heads, int kv_heads, int d_rel, bool full, float tau_floor, float tau_alpha, float qk_clip, float rel_clip) {
  extern __shared__ float shared[];
  float* vals = shared;                    // up to heads * 128
  float* rels = vals + heads * kHeadDim;   // heads * d_rel
  float* scale = rels + heads * d_rel;     // per head: the queries', then the relative states'
  const int row = blockIdx.x, task = blockIdx.y, t = threadIdx.x;
  const int q_size = heads * kHeadDim, r_size = heads * d_rel, kv = kv_heads * kHeadDim;
  if (task == 0) {
    const float tau = full ? 1.f + tau_alpha * logf(fmaxf(static_cast<float>(positions[row] + 1) / tau_floor, 1.f)) : 1.f;
    const uint16_t* q_row = pq + row * pq_stride;
    for (int i = t; i < q_size; i += kPrepThreads) {
      vals[i] = bf16_to_float(q_row[i]) * q_scale[i];
    }
    if (t < r_size) {
      rels[t] = bf16_to_float(q_row[q_size + t]) * r_scale[t];
    }
    if (t < heads) {
      sink_out[row * heads + t] = bf16_to_float(q_row[2 * q_size + r_size + t]);
    }
    __syncthreads();
    if (t < heads) {
      float ss = 0.f;
      for (int d = 0; d < kHeadDim; ++d) {
        ss = fmaf(vals[t * kHeadDim + d], vals[t * kHeadDim + d], ss);
      }
      scale[t] = fminf(qk_clip / (sqrtf(ss) + 1e-6f), 1.f) * tau;
      ss = 0.f;
      for (int d = 0; d < d_rel; ++d) {
        ss = fmaf(rels[t * d_rel + d], rels[t * d_rel + d], ss);
      }
      scale[heads + t] = fminf(rel_clip / (sqrtf(ss) + 1e-6f), 1.f) * tau;
    }
    __syncthreads();
    for (int i = t; i < q_size; i += kPrepThreads) {
      q_out[static_cast<int64_t>(row) * q_size + i] = float_to_bf16(vals[i] * scale[i / kHeadDim]);
    }
    if (t < r_size) {
      rel_out[static_cast<int64_t>(row) * r_size + t] = round_bf16(rels[t] * scale[heads + t / d_rel]);
    }
  } else {
    const bool key = task == 1;
    const uint16_t* x = (key ? pk : pv) + row * pkv_stride;
    const float* taps = key ? k_taps : v_taps;
    const int seq = row / steps, j = row % steps;
    const int64_t stream_at = at + (key ? 0 : kv);
    uint16_t* window = state + slots[seq] * slot_elems + stream_at;
    uint16_t* after = windows == nullptr ? window : windows + (static_cast<int64_t>(seq) * win_steps + j) * slot_elems + stream_at;
    const uint16_t* first = (key ? pk : pv) + static_cast<int64_t>(seq) * steps * pkv_stride;
    const float norm = rsqrtf(full ? 9.f : 5.f);
    for (int i = t; i < kv; i += kPrepThreads) {
      const uint16_t xv = x[i];
      const Stream in{first + i, pkv_stride, window + i, width};
      float conv;
      if (full) {  // taps by backward distance: lag 0 is the row's own value
        const int head = i / kHeadDim;
        float tap[4];
        for (int lag = 0; lag < 4; ++lag) {
          tap[3 - lag] = taps[4 * i + lag] + bf16_to_float(x[kv + 4 * head + lag]);
        }
        conv = conv_step(in, j, after + i, tap);
      } else {
        conv = conv_step(in, j, after + i, taps + 4 * i);
      }
      vals[i] = round_bf16((conv + bf16_to_float(xv)) * norm);
    }
    __syncthreads();
    if (t < kv_heads) {
      float ss = 0.f;
      for (int d = 0; d < kHeadDim; ++d) {
        ss = fmaf(vals[t * kHeadDim + d], vals[t * kHeadDim + d], ss);
      }
      scale[t] = key ? fminf(qk_clip / (sqrtf(ss) + 1e-6f), 1.f) : rsqrtf(ss / kHeadDim + kEps);
    }
    __syncthreads();
    uint8_t* pool = (key ? k_pool : v_pool) + static_cast<int64_t>(pages[row]) * kv * (kFp8 ? 1 : 2);
    for (int i = t; i < kv; i += kPrepThreads) {
      const float value = vals[i] * scale[i / kHeadDim];
      if constexpr (kFp8) {
        pool[i] = float_to_e4m3(round_bf16(value));
      } else {
        reinterpret_cast<uint16_t*>(pool)[i] = float_to_bf16(value);
      }
    }
  }
}
// grid (ceil(rows / R), experts / 4), 128 threads: warp w scores expert 4 blockIdx.y + w on the block's R rows,
// sigmoid(router x). The last block of a row group to finish (`done`, which it resets) picks each row's `topk`
// largest scores + bias: ids int64 [rows, topk], weights = scale * score / their sum. router [E, H] BF16, H = 256 V.
// Cold, against a scoring and a selection kernel: one row 8.9 -> 7.3 us, 16 rows 20.5 -> 11.3. With kLogits it writes
// the router logits router x (FP32, the sum before the sigmoid) to `scores` and stops: expert sharing's input.
template <int V, int R, bool kLogits = false>
__global__ void __launch_bounds__(128) route_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ router,
                                                    const float* __restrict__ bias, float* __restrict__ scores, int* __restrict__ done,
                                                    int64_t* __restrict__ ids, float* __restrict__ weights, int rows, int experts,
                                                    int topk, float route_scale) {
  constexpr int kHidden = 256 * V;
  const int t = threadIdx.x, lane = t % 32, e = 4 * blockIdx.y + t / 32, first = blockIdx.x * R;
  const uint4* w = reinterpret_cast<const uint4*>(router + static_cast<int64_t>(e) * kHidden);
  uint4 wv[V];
#pragma unroll
  for (int i = 0; i < V; ++i) {
    wv[i] = __ldcs(w + lane + 32 * i);
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int row = first + r;
    if (row < rows) {
      const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * kHidden);
      uint4 xv[V];
#pragma unroll
      for (int i = 0; i < V; ++i) {
        xv[i] = xr[lane + 32 * i];
      }
      float v = 0.f;
#pragma unroll
      for (int i = 0; i < V; ++i) {
        const uint32_t a[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w}, b[4] = {xv[i].x, xv[i].y, xv[i].z, xv[i].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          v = fmaf(__uint_as_float(a[j] << 16), __uint_as_float(b[j] << 16), v);
          v = fmaf(__uint_as_float(a[j] & 0xFFFF0000u), __uint_as_float(b[j] & 0xFFFF0000u), v);
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
      }
      if (lane == 0) {
        scores[static_cast<int64_t>(row) * experts + e] = kLogits ? v : 1.f / (1.f + expf(-v));
      }
    }
  }
  if constexpr (kLogits) {
    return;
  }
  __shared__ int last;
  __threadfence();
  __syncthreads();
  if (t == 0) {
    last = atomicAdd(done + blockIdx.x, 1) == static_cast<int>(gridDim.y) - 1;
  }
  __syncthreads();
  if (!last) {
    return;
  }
  __threadfence();
  __shared__ __align__(16) float key[128];
  __shared__ float chosen[16];
  for (int r = 0; r < R && first + r < rows; ++r) {
    const int row = first + r;
    const float* score = scores + static_cast<int64_t>(row) * experts;
    const float mine = t < experts ? __ldcg(score + t) : 0.f;
    key[t] = t < experts ? mine + bias[t] : -INFINITY;  // absent experts rank last
    __syncthreads();
    if (t < experts) {
      const float k = key[t];
      int rank = 0;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const float4 q = reinterpret_cast<const float4*>(key)[j];
        rank += (q.x > k || (q.x == k && 4 * j < t)) + (q.y > k || (q.y == k && 4 * j + 1 < t)) +
                (q.z > k || (q.z == k && 4 * j + 2 < t)) + (q.w > k || (q.w == k && 4 * j + 3 < t));
      }
      if (rank < topk) {
        ids[static_cast<int64_t>(row) * topk + rank] = t;
        chosen[rank] = mine;
      }
    }
    __syncthreads();
    if (t < topk) {
      float total = 0.f;
      for (int k = 0; k < topk; ++k) {
        total += chosen[k];
      }
      weights[static_cast<int64_t>(row) * topk + t] = chosen[t] / (total + 1e-20f) * route_scale;
    }
    __syncthreads();
  }
  if (t == 0) {
    done[blockIdx.x] = 0;
  }
}

// ------------------------------------------------------------------------------------------------- projections

constexpr int kGemvRows = 4;      // activation rows a launch takes
constexpr int kGemvChunks = 3;    // 512-byte pieces of its row a warp loads up front (16 bytes a lane each)
constexpr int kGemvPerBlock = 2;  // output rows a block
constexpr int kGemvMaxSplit = 16;  // warps a row at most: a row of at most 16 x 1536 bytes

// Programmatic dependent launch: a kernel launched with it may start while the one before it finishes, and reads what
// that one wrote only after `grid_wait`; `grid_launch` lets the next one start once all of this one's blocks run.
__device__ __forceinline__ void grid_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void grid_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

constexpr int kBf16 = 0, kFp8 = 1, kNf12 = 2;  // how a projection's matrix is stored

// Eight BF16 values of an NF12 group (`kernels/nf12.py`): `meta` holds each value's sign and E3..E1, two values a
// byte, the odd value's at their BF16 places and the even one's in the places of the dropped 0111; `lo0` and `lo1`
// hold the eight low bytes. Value 2j is the low half of word j.
__device__ __forceinline__ uint4 nf12_decode(uint32_t meta, uint32_t lo0, uint32_t lo1) {
  const uint32_t odd = (meta & 0x87878787u) | 0x38383838u;
  const uint32_t even = ((meta << 1) & 0x80808080u) | ((meta >> 3) & 0x07070707u) | 0x38383838u;
  const uint32_t h03 = __byte_perm(even, odd, 0x1504), h47 = __byte_perm(even, odd, 0x3726);  // high bytes 1 0 3 2, 5 4 7 6
  return make_uint4(__byte_perm(h03, lo0, 0x0514), __byte_perm(h03, lo0, 0x2736), __byte_perm(h47, lo1, 0x0514), __byte_perm(h47, lo1, 0x2736));
}

// y[m, n] = BF16(s sum_k x[m, k] w[n, k]) in FP32 for a BF16 matrix, or an E4M3 one with an FP32 scale s (the
// activations stay BF16): decode's attention projections, head and message gates' low projection. An NF12 matrix is
// the BF16 one in 12 bits a value: a lane reads its group's 12 bytes of a 384-byte chunk, rebuilds the eight BF16
// values (an escaped group's from `escapes`) and the sums are scaled by s = 2^-shift, the BF16 matrix's result bit
// for bit. A row is split
// among ceil(row bytes / 1536) warps, each loading its bytes before anything else; the row's first warp adds the
// partial sums in order, so a row's result does not depend on M. Against a warp a row, BF16 at one row: a visit's
// projections 168 -> 162 us, the head 3.86 -> 3.70 ms. Up to three stacked matrices (from rows `first` and `second`)
// each read their own x ([S, M, K]) or all the same ([M, K]): a visit's query, key and value in one launch.
template <int M, int F>
__global__ void __launch_bounds__(kGemvMaxSplit * kGemvPerBlock * 32) gemv_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w,
                                                                                  const float* __restrict__ scales, uint16_t* __restrict__ out,
                                                                                  int n, int k, int first, int second, int64_t set_stride,
                                                                                  const uint4* __restrict__ escapes) {
  constexpr bool FP8 = F == kFp8, NF12 = F == kNf12;
  constexpr int kVec = FP8 ? 16 : 8;  // weights a 16-byte load holds (an NF12 group's 12 bytes hold 8)
  grid_launch();
  const int split = blockDim.x / (32 * kGemvPerBlock);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, part = warp % split;
  const int row = blockIdx.x * kGemvPerBlock + warp / split;
  const int c0 = part * kGemvChunks * 32 * kVec + lane * kVec;
  const uint8_t* wr = w + (static_cast<int64_t>(row < n ? row : n - 1) * k + c0) * (FP8 ? 1 : 2);
  float4 wv[kGemvChunks];
  uint32_t meta[kGemvChunks];
  uint2 low[kGemvChunks];
#pragma unroll
  for (int i = 0; i < kGemvChunks; ++i) {
    if constexpr (NF12) {
      const uint8_t* chunk = w + static_cast<int64_t>(row < n ? row : n - 1) * (k / 2 * 3) + (part * kGemvChunks + i) * 384;
      const bool in = c0 + i * 32 * kVec < k;
      meta[i] = in ? __ldcs(reinterpret_cast<const uint32_t*>(chunk) + lane) : 0x80808080u;  // past the row: no escape
      low[i] = in ? __ldcs(reinterpret_cast<const uint2*>(chunk + 128) + lane) : make_uint2(0u, 0u);
    } else {
      wv[i] = c0 + i * 32 * kVec < k ? __ldcs(reinterpret_cast<const float4*>(wr + i * 512)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
  grid_wait();
  const int segment = (row >= first) + (row >= second);
  const uint16_t* xs = x + segment * set_stride + c0;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    acc[m] = 0.f;
  }
#pragma unroll
  for (int i = 0; i < kGemvChunks; ++i) {
    if (c0 + i * 32 * kVec < k) {
      float wf[kVec];
      if constexpr (FP8) {
        const __nv_fp8x2_storage_t* pairs = reinterpret_cast<const __nv_fp8x2_storage_t*>(&wv[i]);
#pragma unroll
        for (int j = 0; j < kVec / 2; ++j) {
          const float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(pairs[j], __NV_E4M3)));
          wf[2 * j] = f.x;
          wf[2 * j + 1] = f.y;
        }
      } else {
        uint4 group;
        if constexpr (NF12) {
          group = nf12_decode(meta[i], low[i].x, low[i].y);
          if (__any_sync(0xffffffffu, meta[i] == 0u) && meta[i] == 0u) {
            group = __ldg(escapes + low[i].x);
          }
        }
        const uint16_t* wh = reinterpret_cast<const uint16_t*>(NF12 ? static_cast<const void*>(&group) : static_cast<const void*>(&wv[i]));
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          wf[j] = bf16_to_float(wh[j]);
        }
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int h = 0; h < kVec / 8; ++h) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xs + m * k + i * 32 * kVec + h * 8));
          const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xv);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            acc[m] = fmaf(wf[h * 8 + j], bf16_to_float(xh[j]), acc[m]);
          }
        }
      }
    }
  }
  __shared__ float partial[kGemvMaxSplit * kGemvPerBlock][M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = acc[m];
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      partial[warp][m] = v;
    }
  }
  __syncthreads();
  if (part == 0 && lane < M && row < n) {
    float v = 0.f;
    for (int p = 0; p < split; ++p) {
      v += partial[warp + p][lane];
    }
    out[static_cast<int64_t>(lane) * n + row] = float_to_bf16(FP8 || NF12 ? v * scales[segment] : v);
  }
}

// Query, key and value of 5-24 rows on the tensor cores (`qkv`): a block takes kQkvTile output rows of one segment,
// converts their E4M3 weights to BF16 in shared memory a kQkvK-column step at a time (the next step's bytes already in
// registers) and multiplies them with the rows' BF16 inputs (m16n8k16, FP32 accumulation, one 8-row group of inputs a
// product), kQkvSplit warp groups each taking a quarter of a step's columns and adding their sums in order at the end.
// Found by the kernel design agent. A call costs about one read of the matrix, less than three activation quantizations
// and FP8 GEMMs, and the activations stay BF16. The sum order differs from `gemv_kernel`'s, so a row's result depends
// on whether it runs here or there.
// A BF16 matrix's rows (RAW) are staged the same way, eight threads a row, each reading four 16-byte runs that are
// contiguous along the row; the products are the same. One to three segments. Its NF12 copy's rows too: a thread reads
// a 384-byte chunk's meta words 2 j, 2 j + 1 and 16 + 2 j, 17 + 2 j and their groups' low bytes, and rebuilds the BF16
// values on the way to shared memory, so the copy gives the matrix's bits from three quarters of the bytes.
constexpr int kQkvTile = 32;   // output rows a block
constexpr int kQkvK = 256;     // columns a step
constexpr int kQkvSplit = 4;   // warp groups splitting a step's columns
constexpr int kQkvThreads = kQkvTile * 2 * kQkvSplit;

__device__ __forceinline__ unsigned load_pair(const uint16_t* p) { return *reinterpret_cast<const unsigned*>(p); }
__device__ __forceinline__ void mma_bf16(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int NT, int F>  // 8-row groups of inputs: rows <= 8 NT; F: how the matrix is stored
__global__ void __launch_bounds__(kQkvThreads) qkv_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w,
                                                          const float* __restrict__ scales, uint16_t* __restrict__ y, int rows, int k,
                                                          int n, int first, int second, int64_t set_stride,
                                                          const uint4* __restrict__ escapes) {
  constexpr bool RAW = F == kBf16, NF12 = F == kNf12;
  grid_launch();
  int tile = blockIdx.x, seg = 0, begin = 0, end = first;
  const int tiles0 = (first + kQkvTile - 1) / kQkvTile, tiles1 = (second - first + kQkvTile - 1) / kQkvTile;
  if (tile >= tiles0) {
    tile -= tiles0, seg = 1, begin = first, end = second;
    if (tile >= tiles1) tile -= tiles1, seg = 2, begin = second, end = n;
  }
  const int base = begin + tile * kQkvTile;
  const int tid = threadIdx.x, warp = (tid / 32) % (kQkvTile / 16), part = tid / (kQkvTile * 2), lane = tid % 32;
  const int r = lane / 4, kp = lane % 4 * 2;
  const uint16_t* xs = x + seg * set_stride;
  __shared__ uint16_t sw[kQkvTile][kQkvK + 8];
  __shared__ uint16_t sx[NT * 8][kQkvK + 8];
  float c[NT][4] = {};
  constexpr int WP = NF12 ? 2 : RAW ? 4 : kQkvK / (32 * kQkvSplit);     // 16-byte weight loads a thread a step
  constexpr int XP = (NT * 8 * kQkvK + kQkvThreads * 8 - 1) / (kQkvThreads * 8);  // and input loads
  uint4 wr[WP], xr[XP];
  uint2 wm[2];  // NF12: the meta words of the groups in wr
  const int own = tid / (kQkvThreads / kQkvTile), j8 = tid % (kQkvThreads / kQkvTile);  // BF16, NF12: the thread's row, its place in it
  const int steps = k / kQkvK;
  for (int step = -1; step < steps; ++step) {
    const int kb = (step + 1) * kQkvK;
    if (kb < k) {  // the next step's bytes into registers
#pragma unroll
      for (int j = 0; j < WP; ++j) {
        const int i = tid * 16 + j * kQkvThreads * 16, rr = RAW || NF12 ? own : i / kQkvK, kk = i % kQkvK;
        uint4 v = make_uint4(0, 0, 0, 0);
        uint2 u = make_uint2(0, 0);
        if (base + rr < end) {
          const uint8_t* chunk = w + (static_cast<int64_t>(base + rr) * k + kb) / 2 * 3;  // NF12: 384 bytes a step
          const uint8_t* p = NF12 ? chunk + 128 + 128 * j + 16 * j8
                           : RAW ? w + (static_cast<int64_t>(base + rr) * k + kb) * 2 + 128 * j + 16 * j8
                                 : w + static_cast<int64_t>(base + rr) * k + kb + kk;
          asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
          if constexpr (NF12) {
            asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(u.x), "=r"(u.y) : "l"(chunk + 64 * j + 8 * j8));
          }
        }
        wr[j] = v;
        if constexpr (NF12) wm[j] = u;
      }
      if (step < 0) grid_wait();  // the inputs are the previous kernel's
#pragma unroll
      for (int j = 0; j < XP; ++j) {
        const int i = tid * 8 + j * kQkvThreads * 8, t = i / kQkvK, kk = i % kQkvK;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < rows) {
          const uint16_t* p = xs + static_cast<int64_t>(t) * k + kb + kk;
          asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
        }
        xr[j] = v;
      }
    }
    if (step >= 0) {  // this step's products from shared memory
#pragma unroll
      for (int ki = 0; ki < kQkvK / kQkvSplit; ki += 16) {
        const int kc = part * (kQkvK / kQkvSplit) + ki;
        const unsigned a0 = load_pair(&sw[warp * 16 + r][kc + kp]), a1 = load_pair(&sw[warp * 16 + r + 8][kc + kp]);
        const unsigned a2 = load_pair(&sw[warp * 16 + r][kc + kp + 8]), a3 = load_pair(&sw[warp * 16 + r + 8][kc + kp + 8]);
#pragma unroll
        for (int t = 0; t < NT; ++t) mma_bf16(c[t], a0, a1, a2, a3, load_pair(&sx[t * 8 + r][kc + kp]), load_pair(&sx[t * 8 + r][kc + kp + 8]));
      }
      __syncthreads();
    }
    if (kb < k) {  // the next step into shared memory, the weights as BF16 (exact from E4M3 and from NF12)
#pragma unroll
      for (int j = 0; j < WP; ++j) {
        if constexpr (NF12) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t meta = h ? wm[j].y : wm[j].x, lo0 = h ? wr[j].z : wr[j].x, lo1 = h ? wr[j].w : wr[j].y;
            uint4 d = nf12_decode(meta, lo0, lo1);
            if (meta == 0u) {  // an escaped group's values are in the side buffer; a row past the segment is zeros
              d = base + own < end ? __ldg(escapes + lo0) : make_uint4(0, 0, 0, 0);
            }
            *reinterpret_cast<uint4*>(&sw[own][8 * (16 * j + 2 * j8 + h)]) = d;
          }
        } else if constexpr (RAW) {
          *reinterpret_cast<uint4*>(&sw[own][64 * j + 8 * j8]) = wr[j];
        } else {
          const int i = tid * 16 + j * kQkvThreads * 16, rr = i / kQkvK, kk = i % kQkvK;
          const uint16_t* vp = reinterpret_cast<const uint16_t*>(&wr[j]);
#pragma unroll
          for (int p = 0; p < 8; ++p) {
            const float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(vp[p], __NV_E4M3)));
            *reinterpret_cast<__nv_bfloat162*>(&sw[rr][kk + 2 * p]) = __floats2bfloat162_rn(f.x, f.y);
          }
        }
      }
#pragma unroll
      for (int j = 0; j < XP; ++j) {
        const int i = tid * 8 + j * kQkvThreads * 8, t = i / kQkvK, kk = i % kQkvK;
        if (t < NT * 8) *reinterpret_cast<uint4*>(&sx[t][kk]) = xr[j];
      }
      __syncthreads();
    }
  }
  __shared__ float partial[kQkvSplit][NT * 8][kQkvTile];
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int token = t * 8 + lane % 4 * 2;
#pragma unroll
    for (int z = 0; z < 4; ++z) partial[part][token + z % 2][warp * 16 + r + (z / 2) * 8] = c[t][z];
  }
  __syncthreads();
  if (part != 0) return;
  const float scale = RAW ? 1.f : scales[seg];
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int token = t * 8 + lane % 4 * 2;
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      const int row = base + warp * 16 + r + (z / 2) * 8, tt = token + z % 2;
      if (row < end && tt < rows) {
        float v = partial[0][tt][row - base];
#pragma unroll
        for (int p = 1; p < kQkvSplit; ++p) v += partial[p][tt][row - base];
        y[static_cast<int64_t>(tt) * n + row] = float_to_bf16(v * scale);
      }
    }
  }
}

// -------------------------------------------------------------------------------------------------- experts
//
// The experts' products run on the tensor cores (`kernels/inkling_prefill.py`); `combine` sums each token's weighted
// expert outputs.

// grid (tokens, ceil(H / 256)), a thread a channel: out[t] = BF16(sum_k weights[t, k] down[where[t, k]]), the token's
// experts' outputs from their rows (where null: rows t topk .. t topk + topk - 1).
__global__ void __launch_bounds__(256) combine_kernel(const uint16_t* __restrict__ down, const int64_t* __restrict__ where,
                                                      const float* __restrict__ weights, uint16_t* __restrict__ out, int topk, int hidden) {
  const int64_t t = blockIdx.x;
  const int h = blockIdx.y * 256 + threadIdx.x;
  if (h >= hidden) {
    return;
  }
  float v = 0.f;
  for (int k = 0; k < topk; ++k) {
    const float w = weights[t * topk + k];
    if (w == 0.f) {
      continue;  // expert sharing's filler slots: their rows of `down` may be unwritten
    }
    const int64_t row = where != nullptr ? where[t * topk + k] : t * topk + k;
    v = fmaf(w, bf16_to_float(down[row * hidden + h]), v);
  }
  out[t * hidden + h] = float_to_bf16(v);
}

void check(bool ok, const char* what) { TORCH_CHECK(ok, "inkling kernels: ", what); }

// ------------------------------------------------------------------------------------------------ prefill gate
//
// G message gates on FP32 rows and the RMS norm of the sublayer each feeds (`prefill.gate`):
//   low    = BF16([BF16(x rms(x)), BF16(m rms(m))] down^T)                 rank 64
//   merged = (1 - tanh(low forget^T)) x + tanh(low gain^T) m              FP32
//   out    = BF16(merged rsqrt(mean(merged^2) + eps) weight)
// A cluster of C blocks takes BM rows of one gate, each block a C-th of the channels (structure after Frankengine's
// rows.cu `gate_fg_apply_bf16_kernel`, Apache-2.0: the gates on tensor cores and the merged rows staged in shared
// memory between their sum of squares and the normalized write). A block reads its slice of x and m three times:
// their sums of squares, the rank-64 product (both partial, summed over the cluster in rank order through distributed
// shared memory), and the merge, which stays in shared memory (FP32) for the norm. Every sum runs in a fixed order,
// so results are deterministic and a row's do not depend on the rows beside it.

constexpr int kGateH = 2304;
constexpr int kGateR = 64;
constexpr int kGateWarps = 8;

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }

// d += a b, m16n8k16, BF16 operands, FP32 accumulators
__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int BM, int C>
struct GateSmem {
  static constexpr int CH = kGateH / C;  // the block's channels
  static constexpr int S = CH + 4;       // merged row stride: rows 2 apart land 8 banks apart (conflict-free fragment stores)
  static constexpr int LS = kGateR + 8;  // low row stride (BF16): 144 B, conflict-free 16 B reads
  static constexpr int kWarpLow = kGateWarps * kGateR * BM;
  static constexpr int kMerged = BM * S > kWarpLow ? BM * S : kWarpLow;  // floats; also the rank-64 product's per-warp partials
  static constexpr size_t merged = 0;
  static constexpr size_t lowp = merged + sizeof(float) * kMerged;             // [R][BM] the block's partial product
  static constexpr size_t low = lowp + sizeof(float) * kGateR * BM;           // [BM][LS] BF16
  static constexpr size_t sqp = low + sizeof(uint16_t) * BM * LS;             // [BM][2] partial sums of squares of x, m
  static constexpr size_t sq2p = sqp + sizeof(float) * BM * 2;                // [BM] partial sums of squares of merged
  static constexpr size_t peakp = sq2p + sizeof(float) * BM;                  // [BM] partial peaks
  static constexpr size_t red = peakp + sizeof(float) * BM;                   // [warps][BM]
  static constexpr size_t rx = red + sizeof(float) * kGateWarps * BM;         // [BM] x
  static constexpr size_t rm = rx + sizeof(float) * BM;                       // [BM]
  static constexpr size_t scale = rm + sizeof(float) * BM;                    // [BM]
  static constexpr size_t bytes = scale + sizeof(float) * BM;
};

template <int C>
__device__ __forceinline__ void gate_sync() {
  if constexpr (C == 1) {
    __syncthreads();
  } else {
    cg::this_cluster().sync();
  }
}

// a float of block `rank`'s shared memory (this block's for C == 1)
template <int C>
__device__ __forceinline__ const float* gate_remote(float* local, int rank) {
  if constexpr (C == 1) {
    return local;
  } else {
    return cg::this_cluster().map_shared_rank(local, rank);
  }
}

// grid (C * items), clusters of C along x; item = row block * G + gate (a shared x's gates run together).
// x [Gx, T, H], message [G, T, H] FP32; down [G, R, 2H], forget, gain [G, H, R] BF16; weight [G, H] FP32;
// out [G, T, H] BF16; peaks [G, T] FP32 or null.
template <int BM, int C, int U, int MINB>
__global__ void __launch_bounds__(kGateWarps * 32, MINB) prefill_gate_kernel(
    const float* __restrict__ x, const float* __restrict__ message, const uint16_t* __restrict__ down, const uint16_t* __restrict__ forget,
    const uint16_t* __restrict__ gain, const float* __restrict__ weight, uint16_t* __restrict__ out, float* __restrict__ peaks, int rows,
    int gates, bool shared_x, float eps) {
  using L = GateSmem<BM, C>;
  constexpr int CH = L::CH, S = L::S, NT = BM / 8;
  static_assert(BM % 8 == 0 && CH % 32 == 0, "unexpected gate tile");
  extern __shared__ __align__(16) unsigned char smem[];
  float* merged = reinterpret_cast<float*>(smem + L::merged);
  float* lowp = reinterpret_cast<float*>(smem + L::lowp);
  uint16_t* low = reinterpret_cast<uint16_t*>(smem + L::low);
  float* sqp = reinterpret_cast<float*>(smem + L::sqp);
  float* sq2p = reinterpret_cast<float*>(smem + L::sq2p);
  float* peakp = reinterpret_cast<float*>(smem + L::peakp);
  float* red = reinterpret_cast<float*>(smem + L::red);
  float* srx = reinterpret_cast<float*>(smem + L::rx);
  float* srm = reinterpret_cast<float*>(smem + L::rm);
  float* sscale = reinterpret_cast<float*>(smem + L::scale);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, grp = lane >> 2, t4 = lane & 3;
  const int rank = C == 1 ? 0 : static_cast<int>(blockIdx.x % C);
  const int c0 = rank * CH;  // the block's first channel

  {
    const int item = blockIdx.x / C;
    const int g = item % gates, first = (item / gates) * BM;
    const int64_t mrow0 = static_cast<int64_t>(g) * rows + first;
    const int64_t xrow0 = static_cast<int64_t>(shared_x ? 0 : g) * rows + first;
    const float* xs = x + xrow0 * kGateH + c0;
    const float* ms = message + mrow0 * kGateH + c0;

    // 1. partial sums of squares of the block's slice of each row of x and m: a warp a row at a time
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int r = warp + 8 * i;
      float sx = 0.f, sm = 0.f;
      if (first + r < rows) {
        const float4* xr = reinterpret_cast<const float4*>(xs + static_cast<int64_t>(r) * kGateH);
        const float4* mr = reinterpret_cast<const float4*>(ms + static_cast<int64_t>(r) * kGateH);
        constexpr int Q = CH / 4, PER = (Q + 31) / 32;
        float4 xv[PER], mv[PER];
#pragma unroll
        for (int j = 0; j < PER; ++j) {
          const int q = lane + 32 * j;
          xv[j] = q < Q ? __ldg(xr + q) : make_float4(0.f, 0.f, 0.f, 0.f);
          mv[j] = q < Q ? __ldg(mr + q) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < PER; ++j) {
          sx += xv[j].x * xv[j].x + xv[j].y * xv[j].y + xv[j].z * xv[j].z + xv[j].w * xv[j].w;
          sm += mv[j].x * mv[j].x + mv[j].y * mv[j].y + mv[j].z * mv[j].z + mv[j].w * mv[j].w;
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sx += __shfl_xor_sync(0xffffffffu, sx, off);
        sm += __shfl_xor_sync(0xffffffffu, sm, off);
      }
      if (lane == 0) {
        sqp[2 * r] = sx;
        sqp[2 * r + 1] = sm;
      }
    }
    gate_sync<C>();
    if (tid < BM) {
      float sx = 0.f, sm = 0.f;
#pragma unroll
      for (int k = 0; k < C; ++k) {
        const float* p = gate_remote<C>(sqp, k);
        sx += p[2 * tid];
        sm += p[2 * tid + 1];
      }
      srx[tid] = rsqrtf(sx / kGateH + eps);
      srm[tid] = rsqrtf(sm / kGateH + eps);
    }
    __syncthreads();

    // 2. the block's part of low [R, BM] = down[:, its channels] . BF16(normalized x, m)^T: m16n8k16 with the rank as
    // M (four tiles), the rows as N, the block's 2 CH channels as K in 32-wide chunks spread over the warps. Within a
    // chunk thread t4 holds the 8 channels 8 t4 .. 8 t4 + 7 of both operands, so A and B agree on the K order.
    {
      float acc[4][NT][4];
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.f;
      float rs[NT][2];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        rs[nt][0] = srx[8 * nt + grp];
        rs[nt][1] = srm[8 * nt + grp];
      }
      const uint16_t* dg = down + static_cast<int64_t>(g) * kGateR * 2 * kGateH;
      constexpr int CHUNKS = CH / 32;  // per operand
      constexpr int STEPS = (2 * CHUNKS + kGateWarps - 1) / kGateWarps;
      constexpr bool EVEN = (2 * CHUNKS) % kGateWarps == 0;
#pragma unroll U
      for (int i = 0; i < STEPS; ++i) {
        const int chunk = warp + kGateWarps * i;
        if (EVEN || chunk < 2 * CHUNKS) {
          const bool second = chunk >= CHUNKS;  // the message's half of the K dimension
          const int ch = (second ? chunk - CHUNKS : chunk) * 32 + 8 * t4;  // within the block's slice
          const float* act = second ? ms : xs;
          uint4 a[4][2];
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              a[mt][h] = __ldg(reinterpret_cast<const uint4*>(dg + static_cast<int64_t>(16 * mt + grp + 8 * h) * 2 * kGateH +
                                                              (second ? kGateH : 0) + c0 + ch));
            }
          }
          uint32_t b[NT][4];
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const int r = 8 * nt + grp;
            float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
            if (first + r < rows) {
              const float4* p = reinterpret_cast<const float4*>(act + static_cast<int64_t>(r) * kGateH + ch);
              v0 = __ldg(p);
              v1 = __ldg(p + 1);
            }
            const float s = rs[nt][second];
            b[nt][0] = pack_bf16(v0.x * s, v0.y * s);
            b[nt][1] = pack_bf16(v0.z * s, v0.w * s);
            b[nt][2] = pack_bf16(v1.x * s, v1.y * s);
            b[nt][3] = pack_bf16(v1.z * s, v1.w * s);
          }
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              // step 0: channels 8 t4 + 0..3 -> a0 / a2 (rows grp, grp + 8) and b0 / b1; step 1: 8 t4 + 4..7
              mma16816(acc[mt][nt], a[mt][0].x, a[mt][1].x, a[mt][0].y, a[mt][1].y, b[nt][0], b[nt][1]);
              mma16816(acc[mt][nt], a[mt][0].z, a[mt][1].z, a[mt][0].w, a[mt][1].w, b[nt][2], b[nt][3]);
            }
          }
        }
      }
      // the warps' partials [warp][R][BM] (in the merged rows' space), summed in warp order
      float* wp = merged + warp * kGateR * BM;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int k = 16 * mt + grp, r = 8 * nt + 2 * t4;
          wp[k * BM + r] = acc[mt][nt][0];
          wp[k * BM + r + 1] = acc[mt][nt][1];
          wp[(k + 8) * BM + r] = acc[mt][nt][2];
          wp[(k + 8) * BM + r + 1] = acc[mt][nt][3];
        }
    }
    __syncthreads();
    for (int e = tid; e < kGateR * BM; e += kGateWarps * 32) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < kGateWarps; ++w) s += merged[w * kGateR * BM + e];
      lowp[e] = s;
    }
    gate_sync<C>();
    for (int e = tid; e < kGateR * BM; e += kGateWarps * 32) {
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < C; ++k) s += gate_remote<C>(lowp, k)[e];
      const int k = e / BM, r = e % BM;
      low[r * L::LS + k] = __bfloat16_as_ushort(__float2bfloat16_rn(s));
    }
    __syncthreads();

    // 3. the merge on the block's channels, 16 a tile, a warp a tile at a time: forget, gain [16 ch, BM] = W[ch, R] low^T
    // with the channels as M and the rows as N; thread t4 holds ranks 16 t4 .. 16 t4 + 15 of both operands (step s: 4 s .. 4 s + 3).
    uint32_t lb[NT][8];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const uint4* p = reinterpret_cast<const uint4*>(low + (8 * nt + grp) * L::LS + 16 * t4);
      const uint4 u0 = p[0], u1 = p[1];
      lb[nt][0] = u0.x, lb[nt][1] = u0.y, lb[nt][2] = u0.z, lb[nt][3] = u0.w;
      lb[nt][4] = u1.x, lb[nt][5] = u1.y, lb[nt][6] = u1.z, lb[nt][7] = u1.w;
    }
    float sq[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) sq[nt][0] = sq[nt][1] = 0.f;
    const uint16_t* fg = forget + static_cast<int64_t>(g) * kGateH * kGateR;
    const uint16_t* gg = gain + static_cast<int64_t>(g) * kGateH * kGateR;
    {
      constexpr int TILES = CH / 16;
      constexpr int STEPS = (TILES + kGateWarps - 1) / kGateWarps;
      constexpr bool EVEN = TILES % kGateWarps == 0;
#pragma unroll U
      for (int i = 0; i < STEPS; ++i) {
        const int tile = warp + kGateWarps * i;
        if (EVEN || tile < TILES) {
          const int ch = 16 * tile + grp;  // within the slice; and ch + 8
          float xv[NT][4], mv[NT][4];
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int r = 8 * nt + 2 * t4 + (e & 1), c = ch + 8 * (e >> 1);
              const bool ok = first + r < rows;
              xv[nt][e] = ok ? __ldg(xs + static_cast<int64_t>(r) * kGateH + c) : 0.f;
              mv[nt][e] = ok ? __ldg(ms + static_cast<int64_t>(r) * kGateH + c) : 0.f;
            }
          }
          uint4 fw[2][2], gw[2][2];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint4* fp = reinterpret_cast<const uint4*>(fg + static_cast<int64_t>(c0 + ch + 8 * h) * kGateR + 16 * t4);
            const uint4* gp = reinterpret_cast<const uint4*>(gg + static_cast<int64_t>(c0 + ch + 8 * h) * kGateR + 16 * t4);
            fw[h][0] = __ldg(fp);
            fw[h][1] = __ldg(fp + 1);
            gw[h][0] = __ldg(gp);
            gw[h][1] = __ldg(gp + 1);
          }
          const uint32_t* f0 = reinterpret_cast<const uint32_t*>(&fw[0][0]);
          const uint32_t* f1 = reinterpret_cast<const uint32_t*>(&fw[1][0]);
          const uint32_t* q0 = reinterpret_cast<const uint32_t*>(&gw[0][0]);
          const uint32_t* q1 = reinterpret_cast<const uint32_t*>(&gw[1][0]);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            float fa[4] = {0.f, 0.f, 0.f, 0.f}, ga[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              mma16816(fa, f0[2 * s], f1[2 * s], f0[2 * s + 1], f1[2 * s + 1], lb[nt][2 * s], lb[nt][2 * s + 1]);
              mma16816(ga, q0[2 * s], q1[2 * s], q0[2 * s + 1], q1[2 * s + 1], lb[nt][2 * s], lb[nt][2 * s + 1]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int r = 8 * nt + 2 * t4 + (e & 1), c = ch + 8 * (e >> 1);
              const float v = (1.f - tanhf(fa[e])) * xv[nt][e] + tanhf(ga[e]) * mv[nt][e];
              merged[r * S + c] = v;
              sq[nt][e & 1] += v * v;
            }
          }
        }
      }
    }
    // the rows' sums of squares: over a tile's 8 channel lanes, then the warps, then the cluster
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float v = sq[nt][e];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        if (grp == 0) red[warp * BM + 8 * nt + 2 * t4 + e] = v;
      }
    __syncthreads();
    if (tid < BM) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < kGateWarps; ++w) s += red[w * BM + tid];
      sq2p[tid] = s;
    }
    gate_sync<C>();
    if (tid < BM) {
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < C; ++k) s += gate_remote<C>(sq2p, k)[tid];
      sscale[tid] = rsqrtf(s / kGateH + eps);
    }
    __syncthreads();

    // 4. the normalized rows, BF16, from shared memory; and their peaks
    const float* wg = weight + static_cast<int64_t>(g) * kGateH + c0;
#pragma unroll 1
    for (int r = warp; r < BM; r += kGateWarps) {
      const bool ok = first + r < rows;
      const float scale = sscale[r];
      uint16_t* dst = out + (mrow0 + r) * kGateH + c0;
      float peak = 0.f;
      if (ok) {
        for (int q = lane; q < CH / 4; q += 32) {
          const float4 v = *reinterpret_cast<const float4*>(merged + r * S + 4 * q);
          const float4 w = __ldg(reinterpret_cast<const float4*>(wg) + q);
          const uint32_t lo = pack_bf16(v.x * scale * w.x, v.y * scale * w.y), hi = pack_bf16(v.z * scale * w.z, v.w * scale * w.w);
          *reinterpret_cast<uint2*>(dst + 4 * q) = make_uint2(lo, hi);
          peak = fmaxf(peak, fmaxf(fmaxf(fabsf(bf16_lo(lo)), fabsf(bf16_hi(lo))), fmaxf(fabsf(bf16_lo(hi)), fabsf(bf16_hi(hi)))));
        }
      }
      if (peaks != nullptr) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
        if (lane == 0) peakp[r] = peak;
      }
    }
    if (peaks != nullptr) {
      gate_sync<C>();
      if (rank == 0 && tid < BM && first + tid < rows) {
        float p = 0.f;
#pragma unroll
        for (int k = 0; k < C; ++k) p = fmaxf(p, gate_remote<C>(peakp, k)[tid]);
        peaks[mrow0 + tid] = p;
      }
    }
  }
  if constexpr (C > 1) {
    cg::this_cluster().sync();  // no block leaves while another reads its shared memory
  }
}

template <int BM, int C, int U>
void launch_gate(const torch::Tensor& x, const torch::Tensor& message, const torch::Tensor& down, const torch::Tensor& forget,
                 const torch::Tensor& gain, const torch::Tensor& weight, torch::Tensor& out, float* peaks, int rows, int gates, bool shared,
                 float eps) {
  using L = GateSmem<BM, C>;
  constexpr int MINB = L::bytes <= 48 * 1024 ? 2 : 1;
  auto kernel = prefill_gate_kernel<BM, C, U, MINB>;
  cudaLaunchConfig_t cfg = {};
  cfg.blockDim = dim3(kGateWarps * 32);
  cfg.dynamicSmemBytes = L::bytes;
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = C;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = C > 1 ? 1 : 0;
  // every launch: the attribute is per device, and setting it costs about a microsecond
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(L::bytes)));
  const int items = gates * ((rows + BM - 1) / BM);
  cfg.gridDim = dim3(static_cast<unsigned>(C * items));
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, x.data_ptr<float>(), message.data_ptr<float>(),
                                    reinterpret_cast<const uint16_t*>(down.data_ptr()), reinterpret_cast<const uint16_t*>(forget.data_ptr()),
                                    reinterpret_cast<const uint16_t*>(gain.data_ptr()), weight.data_ptr<float>(),
                                    reinterpret_cast<uint16_t*>(out.data_ptr()), peaks, rows, gates, shared, eps));
}


// ------------------------------------------------------------------------------------------------ prefill sliding window
//
// A sliding-window layer's prefill attention (`inkling_prefill.attention` with an E4M3 pool): FlashAttention-2 on
// mma.sync. A CTA takes 21 tokens x the 3 query heads of one KV head (64 rows, 4 warps of 16), two CTAs an SM so one
// converts while the other multiplies. Per key block of 32: E4M3 K and V arrive by cp.async into one FP8 stage, every
// thread helps convert them once into FP16 tiles (K [key][dim], V transposed [dim][key]) that the warps read with
// ldmatrix, after which the stage refills with the next block; each warp forms its rows' relative-position bias for the
// block's distances with one BF16 MMA per 8 distances into a shared strip that each score reads by its distance; blocks
// every row sees whole skip the masks. The Triton kernel's math (FP16 queries, keys, weights and values, the BF16 bias
// rounding, base-2 online softmax, sink, sigmoid gate); sums in another order.
namespace swa {

constexpr int kD = 128, kG = 3, kH = 24, kKVH = 8, kR = 16;
constexpr int kWarps = 4, kRows = 16 * kWarps, kTT = kRows / kG;  // 21 tokens x 3 query heads (+1 pad)
constexpr int kBN = 32;
constexpr int kKS = kD + 16;   // FP8 row stride (bytes)
constexpr int kK16 = kD + 8;   // FP16 K row stride (halves): 272 bytes, ldmatrix rows 4 banks apart
constexpr int kVS = kBN + 8;   // FP16 V^T row stride (halves): 80 bytes
constexpr int kBW = (kBN + 5 + 7) / 8 * 8;  // bias strip width: a warp's rows span at most 6 tokens
constexpr int kBS = kBW + 8;
constexpr int kThreads = kWarps * 32;
constexpr float kLog2e = 1.4426950408889634f;

struct Smem {  // one FP8 stage: refilled as soon as it is converted, the FP16 tiles are the second stage
  uint8_t k8[kBN * kKS];
  uint8_t v8[kBN * kKS];
  __half k16[kBN * kK16];
  __half vt[kD * kVS];
  __nv_bfloat16 bias[kWarps][16 * kBS];
};

__device__ __forceinline__ uint32_t cvt_e4m3x2(uint32_t two) {
  uint32_t out;
  const uint16_t h = static_cast<uint16_t>(two);
  asm("{ .reg .b32 r; cvt.rn.f16x2.e4m3x2 r, %1; mov.b32 %0, r; }" : "=r"(out) : "h"(h));
  return out;
}

__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s) : "memory");
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  const __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t bf16x2_to_h2(uint32_t two) {
  return pack_h2(__uint_as_float(two << 16), __uint_as_float(two & 0xFFFF0000u));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool live) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(live ? 16 : 0));
}

// RAW: q and rel are read from the query projection pq itself (queries at 0, relative states at kH x kD), scaled by
// qscale [24, 128] / rscale [24, 16] and clipped to clip_q / clip_r, as `inkling_prefill.queries` writes them
// (a sliding layer: no tau), so that kernel's pass is not needed.
template <bool RAW>
__global__ void __launch_bounds__(kThreads, 2) swa_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ rel, const __nv_bfloat16* __restrict__ projT,
    const __nv_bfloat16* __restrict__ pq, int pq_stride, int gate_at, int sink_at, const uint8_t* __restrict__ kpool,
    const uint8_t* __restrict__ vpool, const int* __restrict__ index, __nv_bfloat16* __restrict__ out, float* __restrict__ peaks,
    int tokens, int keys_total, int q_start, int k_start, int window, int extent, float scale, const float* __restrict__ qscale,
    const float* __restrict__ rscale, float clip_q, float clip_r) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
  const int kvh = blockIdx.y, t0 = blockIdx.x * kTT;
  const float qk = scale * kLog2e;

  int row_tok[2], row_head[2];
  bool row_ok[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = warp * 16 + g + 8 * h;
    row_tok[h] = t0 + r / kG;
    row_head[h] = kvh * kG + r % kG;
    row_ok[h] = r < kTT * kG && row_tok[h] < tokens;
  }
  const int warp_tmin = t0 + (warp * 16) / kG;

  uint32_t qa[8][4];  // FP16 query fragments, 8 k-steps of 16 dims
  uint32_t ra[4];      // BF16 relative states (A of the bias product)
  if constexpr (RAW) {
    // a row's 128 dims (16 states) lie on the quad's 4 threads: its sum of squares by two shuffles, then the clip
    const auto bf = [](float x) { return __bfloat162float(__float2bfloat16_rn(x)); };
    float qf[2], rf[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const __nv_bfloat16* pr = pq + static_cast<int64_t>(row_tok[h]) * pq_stride;
      const float* qs = qscale + row_head[h] * kD;
      const float* rsc = rscale + row_head[h] * kR;
      float sq = 0.f, sr = 0.f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int d = 16 * ks + 2 * t4 + 8 * half;
          const uint32_t two = row_ok[h] ? *reinterpret_cast<const uint32_t*>(pr + row_head[h] * kD + d) : 0u;
          const float a0 = __uint_as_float(two << 16) * qs[d], a1 = __uint_as_float(two & 0xFFFF0000u) * qs[d + 1];
          sq = fmaf(a0, a0, fmaf(a1, a1, sq));
        }
      }
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int j = 2 * t4 + 8 * half;
        const uint32_t two = row_ok[h] ? *reinterpret_cast<const uint32_t*>(pr + kH * kD + row_head[h] * kR + j) : 0u;
        const float a0 = __uint_as_float(two << 16) * rsc[j], a1 = __uint_as_float(two & 0xFFFF0000u) * rsc[j + 1];
        sr = fmaf(a0, a0, fmaf(a1, a1, sr));
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 1);
      sq += __shfl_xor_sync(0xffffffffu, sq, 2);
      sr += __shfl_xor_sync(0xffffffffu, sr, 1);
      sr += __shfl_xor_sync(0xffffffffu, sr, 2);
      qf[h] = fminf(clip_q / (sqrtf(sq) + 1e-6f), 1.f);
      rf[h] = fminf(clip_r / (sqrtf(sr) + 1e-6f), 1.f);
    }
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const __nv_bfloat16* pr = pq + static_cast<int64_t>(row_tok[h]) * pq_stride + row_head[h] * kD;
        const float* qs = qscale + row_head[h] * kD;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int d = 16 * ks + 2 * t4 + 8 * half;
          const uint32_t two = row_ok[h] ? *reinterpret_cast<const uint32_t*>(pr + d) : 0u;
          const float a0 = bf(__uint_as_float(two << 16) * qs[d] * qf[h]), a1 = bf(__uint_as_float(two & 0xFFFF0000u) * qs[d + 1] * qf[h]);
          qa[ks][2 * half + h] = pack_h2(a0, a1);
        }
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const __nv_bfloat16* pr = pq + static_cast<int64_t>(row_tok[h]) * pq_stride + kH * kD + row_head[h] * kR;
      const float* rsc = rscale + row_head[h] * kR;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int j = 2 * t4 + 8 * half;
        const uint32_t two = row_ok[h] ? *reinterpret_cast<const uint32_t*>(pr + j) : 0u;
        const __nv_bfloat162 v = __floats2bfloat162_rn(__uint_as_float(two << 16) * rsc[j] * rf[h],
                                                       __uint_as_float(two & 0xFFFF0000u) * rsc[j + 1] * rf[h]);
        ra[2 * half + h] = *reinterpret_cast<const uint32_t*>(&v);
      }
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const __nv_bfloat16* qr = q + (static_cast<int64_t>(row_tok[h]) * kH + row_head[h]) * kD + 16 * ks + 2 * t4;
        qa[ks][h] = row_ok[h] ? bf16x2_to_h2(*reinterpret_cast<const uint32_t*>(qr)) : 0u;
        qa[ks][2 + h] = row_ok[h] ? bf16x2_to_h2(*reinterpret_cast<const uint32_t*>(qr + 8)) : 0u;
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const __nv_bfloat16* rr = rel + (static_cast<int64_t>(row_tok[h]) * kH + row_head[h]) * kR + 2 * t4;
      ra[h] = row_ok[h] ? *reinterpret_cast<const uint32_t*>(rr) : 0u;
      ra[2 + h] = row_ok[h] ? *reinterpret_cast<const uint32_t*>(rr + 8) : 0u;
    }
  }

  const int t_last = min(t0 + kTT, tokens);
  const int hi_key = min(q_start + t_last - k_start, keys_total);
  const int lo_key = max(q_start + t0 - (window - 1) - k_start, 0);
  const int n_lo = lo_key / kBN, n_hi = (hi_key + kBN - 1) / kBN;

  constexpr int kLoads = kBN * 8 / kThreads;
  int pool_row[kLoads];  // the pool rows of the next block to load, read one block ahead
  auto fetch_rows = [&](int n) {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int j = n * kBN + ((tid + i * kThreads) >> 3);
      pool_row[i] = j < hi_key ? __ldg(index + j) : -1;
    }
  };
  auto load_block = [&]() {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int c = tid + i * kThreads, key = c >> 3, chunk = c & 7;
      const bool live = pool_row[i] >= 0;
      const int64_t at = (static_cast<int64_t>(live ? pool_row[i] : 0) * kKVH + kvh) * kD + chunk * 16;
      cp_async16(&sm.k8[key * kKS + chunk * 16], kpool + at, live);
      cp_async16(&sm.v8[key * kKS + chunk * 16], vpool + at, live);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  float acc[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  float m_i[2] = {-INFINITY, -INFINITY}, l_i[2] = {0.f, 0.f};
  // ldmatrix lane addresses: matrix l / 8, row l % 8
  const int lm = lane >> 3, lr = lane & 7;

  if (n_lo < n_hi) {
    fetch_rows(n_lo);
    load_block();
    if (n_lo + 1 < n_hi) fetch_rows(n_lo + 1);
  }
  for (int n = n_lo; n < n_hi; ++n) {
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();  // block n's FP8 tiles landed for everyone; the FP16 tiles of block n - 1 are consumed
    const int key0 = k_start + n * kBN;
    const int dbase = (q_start + warp_tmin) - (key0 + kBN - 1);
    uint32_t pb[kBW / 8][2];  // the bias product's B fragments (projection by distance), loaded ahead of the conversion
#pragma unroll
    for (int nt = 0; nt < kBW / 8; ++nt) {
      const int d = dbase + 8 * nt + g;
      pb[nt][0] = pb[nt][1] = 0u;
      if (d >= 0 && d < extent) {
        const __nv_bfloat16* pr = projT + static_cast<int64_t>(d) * kR + 2 * t4;
        pb[nt][0] = __ldg(reinterpret_cast<const unsigned int*>(pr));
        pb[nt][1] = __ldg(reinterpret_cast<const unsigned int*>(pr + 8));
      }
    }
    {  // FP8 -> FP16 tiles: K [key][dim] (a job: one key, 32 dims), V^T [dim][key] (a job: two keys, 16 dims)
#pragma unroll
      for (int job = tid; job < kBN * 4; job += kThreads) {
        const int key = job >> 2, part = job & 3;
        const uint8_t* src = sm.k8 + key * kKS + part * 32;
        const uint4 w0 = *reinterpret_cast<const uint4*>(src), w1 = *reinterpret_cast<const uint4*>(src + 16);
        const uint32_t w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        uint32_t h[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          h[2 * i] = cvt_e4m3x2(w[i] & 0xFFFF);
          h[2 * i + 1] = cvt_e4m3x2(w[i] >> 16);
        }
        uint4* dst = reinterpret_cast<uint4*>(sm.k16 + key * kK16 + part * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = make_uint4(h[4 * i], h[4 * i + 1], h[4 * i + 2], h[4 * i + 3]);
      }
#pragma unroll
      for (int job = tid; job < kBN / 2 * 8; job += kThreads) {
        const int kp = job % (kBN / 2), strip = job / (kBN / 2), k0 = 2 * kp;
        const uint4 r0 = *reinterpret_cast<const uint4*>(sm.v8 + k0 * kKS + strip * 16);
        const uint4 r1 = *reinterpret_cast<const uint4*>(sm.v8 + (k0 + 1) * kKS + strip * 16);
        const uint32_t a[4] = {r0.x, r0.y, r0.z, r0.w}, b[4] = {r1.x, r1.y, r1.z, r1.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
          for (int byte = 0; byte < 4; ++byte) {
            const uint32_t two = __byte_perm(a[i], b[i], byte | ((byte + 4) << 4));
            *reinterpret_cast<uint32_t*>(&sm.vt[(strip * 16 + 4 * i + byte) * kVS + k0]) = cvt_e4m3x2(two);
          }
        }
      }
    }
    {  // the warp's bias strip
      __nv_bfloat16* strip = sm.bias[warp];
#pragma unroll
      for (int nt = 0; nt < kBW / 8; ++nt) {
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        mma_bf16(c, ra, pb[nt][0], pb[nt][1]);
        const int col = 8 * nt + 2 * t4;
        *reinterpret_cast<__nv_bfloat162*>(&strip[g * kBS + col]) = __floats2bfloat162_rn(c[0], c[1]);
        *reinterpret_cast<__nv_bfloat162*>(&strip[(g + 8) * kBS + col]) = __floats2bfloat162_rn(c[2], c[3]);
      }
    }
    __syncthreads();  // FP16 tiles and strips ready; the FP8 stage is free
    if (n + 1 < n_hi) {
      load_block();
      if (n + 2 < n_hi) fetch_rows(n + 2);
    }

    float s[kBN / 8][4];
#pragma unroll
    for (int nt = 0; nt < kBN / 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 8; ks += 2) {
#pragma unroll
      for (int nt = 0; nt < kBN / 8; ++nt) {  // independent accumulators back to back
        uint32_t b[4];  // b0, b1 of k-step ks, then of ks + 1
        ldsm_x4(b, sm.k16 + (8 * nt + lr) * kK16 + 16 * (ks + (lm >> 1)) + 8 * (lm & 1));
        mma_f16(s[nt], qa[ks], b[0], b[1]);
        mma_f16(s[nt], qa[ks + 1], b[2], b[3]);
      }
    }
    // every row sees every key of the block, within its window: no masks
    const bool whole = n * kBN + kBN <= hi_key && key0 + kBN - 1 <= q_start + t0 &&
                       (q_start + t_last - 1) - key0 < window;
    const __nv_bfloat16* strip = sm.bias[warp];
    float mx[2] = {-INFINITY, -INFINITY};
    if (whole) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const __nv_bfloat16* br = strip + (g + 8 * h) * kBS + (row_tok[h] - warp_tmin) + kBN - 1 - 2 * t4;
#pragma unroll
        for (int nt = 0; nt < kBN / 8; ++nt) {
          const float b0 = __bfloat162float(br[-8 * nt]), b1 = __bfloat162float(br[-8 * nt - 1]);
          const float v0 = fmaf(s[nt][2 * h], qk, b0 * kLog2e), v1 = fmaf(s[nt][2 * h + 1], qk, b1 * kLog2e);
          s[nt][2 * h] = v0;
          s[nt][2 * h + 1] = v1;
          mx[h] = fmaxf(mx[h], fmaxf(v0, v1));
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < kBN / 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int h = e >> 1, kk = 8 * nt + 2 * t4 + (e & 1);
          const int j = n * kBN + kk;
          const int behind = (q_start + row_tok[h]) - (k_start + j);
          const bool visible = behind >= 0 && behind < window && j < hi_key;
          float v = -INFINITY;
          if (visible) {
            const float b = behind < extent ? __bfloat162float(strip[(g + 8 * h) * kBS + (behind - dbase)]) : 0.f;
            v = fmaf(s[nt][e], qk, b * kLog2e);
          }
          s[nt][e] = v;
          mx[h] = fmaxf(mx[h], v);
        }
      }
    }
    float alpha[2], msafe[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 1));
      mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 2));
      const float m_new = fmaxf(m_i[h], mx[h]);
      msafe[h] = m_new == -INFINITY ? 0.f : m_new;
      alpha[h] = ex2(m_i[h] - msafe[h]);
      m_i[h] = m_new;
    }
    float rs[2] = {0.f, 0.f};
    uint32_t pa[kBN / 16][4];
#pragma unroll
    for (int nt = 0; nt < kBN / 8; ++nt) {
      const float p0 = ex2(s[nt][0] - msafe[0]), p1 = ex2(s[nt][1] - msafe[0]);
      const float p2 = ex2(s[nt][2] - msafe[1]), p3 = ex2(s[nt][3] - msafe[1]);
      rs[0] += p0 + p1;
      rs[1] += p2 + p3;
      pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(p0, p1);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(p2, p3);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      rs[h] += __shfl_xor_sync(0xffffffffu, rs[h], 1);
      rs[h] += __shfl_xor_sync(0xffffffffu, rs[h], 2);
      l_i[h] = l_i[h] * alpha[h] + rs[h];
    }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      acc[dt][0] *= alpha[0];
      acc[dt][1] *= alpha[0];
      acc[dt][2] *= alpha[1];
      acc[dt][3] *= alpha[1];
    }
#pragma unroll
    for (int kk = 0; kk < kBN / 16; kk += 2) {
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        uint32_t b[4];
        ldsm_x4(b, sm.vt + (8 * dt + lr) * kVS + 16 * (kk + (lm >> 1)) + 8 * (lm & 1));
        mma_f16(acc[dt], pa[kk], b[0], b[1]);
        mma_f16(acc[dt], pa[kk + 1], b[2], b[3]);
      }
    }
  }

  float peak = 0.f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (!row_ok[h]) continue;
    const __nv_bfloat16* mine = pq + static_cast<int64_t>(row_tok[h]) * pq_stride;
    const float sink = __bfloat162float(mine[sink_at + row_head[h]]) * kLog2e;
    const float total = l_i[h] + exp2f(sink - (m_i[h] == -INFINITY ? 0.f : m_i[h]));
    __nv_bfloat16* o = out + (static_cast<int64_t>(row_tok[h]) * kH + row_head[h]) * kD;
    const __nv_bfloat16* gt = mine + gate_at + row_head[h] * kD;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int d = 8 * dt + 2 * t4;
      const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gt + d);
      const float o0 = acc[dt][2 * h] / total * (1.f / (1.f + exp2f(-__bfloat162float(gv.x) * kLog2e)));
      const float o1 = acc[dt][2 * h + 1] / total * (1.f / (1.f + exp2f(-__bfloat162float(gv.y) * kLog2e)));
      const __nv_bfloat162 ov = __floats2bfloat162_rn(o0, o1);
      *reinterpret_cast<__nv_bfloat162*>(o + d) = ov;
      peak = fmaxf(peak, fmaxf(fabsf(__bfloat162float(ov.x)), fabsf(__bfloat162float(ov.y))));
    }
  }
  if (peaks != nullptr) {
    for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
    __shared__ float wpk[kWarps];
    if (lane == 0) wpk[warp] = peak;
    __syncthreads();
    if (tid == 0) {
      float p = 0.f;
      for (int w = 0; w < kWarps; ++w) p = fmaxf(p, wpk[w]);
      peaks[blockIdx.x * gridDim.y + blockIdx.y] = p;
    }
  }
}

}  // namespace swa

}  // namespace

// The decode glue's entry points (the kernels' comments have the arithmetic). An empty tensor stands for "none".
torch::Tensor gemv(torch::Tensor x, torch::Tensor w, int64_t first, int64_t second, torch::Tensor scales, torch::Tensor escapes = {});
torch::Tensor qkv(torch::Tensor x, torch::Tensor w, int64_t first, int64_t second, torch::Tensor scales, torch::Tensor escapes = {});

torch::Tensor mix(torch::Tensor states, int64_t count, torch::Tensor partial, torch::Tensor queries, int64_t outputs,
                  torch::Tensor down, torch::Tensor forget, torch::Tensor gain, torch::Tensor sources,
                  torch::Tensor msg_queries, int64_t g0, torch::Tensor weight) {
  const int rows = partial.size(0), hidden = partial.size(1);
  const bool bf16 = partial.scalar_type() == torch::kBFloat16, gated = down.numel() > 0;
  check(partial.is_cuda() && partial.is_contiguous() && (bf16 || partial.scalar_type() == torch::kFloat32), "partial must be contiguous BF16 or FP32");
  check(hidden == kMixThreads * kMixPer, "unexpected hidden size");
  check(states.scalar_type() == torch::kFloat32 && states.is_contiguous() && states.size(0) == rows && states.size(2) == hidden &&
            count >= 0 && count <= states.size(1) && count <= 5, "states must be FP32 [R, slots >= count, H], count <= 5");
  check(queries.scalar_type() == torch::kFloat32 && queries.is_contiguous() && queries.size(1) == hidden, "queries must be FP32 [Q, H]");
  check(weight.scalar_type() == torch::kFloat32 && weight.is_contiguous() && weight.size(0) >= outputs && weight.size(1) == hidden, "weight must be FP32 [outputs, H]");
  int rank = 64;
  if (gated) {
    rank = down.size(1);
    check(down.scalar_type() == torch::kBFloat16 && down.is_contiguous() && down.size(2) == 2 * hidden && rank == 64 &&
              hidden % 64 == 0 && g0 >= 0 && g0 + outputs <= down.size(0) && outputs <= 3, "unexpected gate shapes");
    check(forget.scalar_type() == torch::kBFloat16 && gain.scalar_type() == torch::kBFloat16 && forget.is_contiguous() && gain.is_contiguous() &&
              sources.scalar_type() == torch::kFloat32 && sources.is_contiguous() && sources.size(0) == rows && sources.size(1) == 2 &&
              msg_queries.scalar_type() == torch::kFloat32 && msg_queries.is_contiguous(), "unexpected gate tensors");
  }
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto out = torch::empty({outputs, rows, hidden}, partial.options().dtype(torch::kBFloat16));
  const auto f32 = partial.options().dtype(torch::kFloat32);
  torch::Tensor value, message, pair, squares;
  if (gated) {
    value = torch::empty({outputs, rows, hidden}, f32);
    message = torch::empty({outputs, rows, hidden}, f32);
    pair = torch::empty({outputs, rows, 2 * hidden}, partial.options().dtype(torch::kBFloat16));
    squares = torch::empty({outputs, rows, hidden / 64}, f32);
  }
  const dim3 grid(rows, outputs);
  const float* sp = gated ? sources.data_ptr<float>() : nullptr;
  const float* mp = gated ? msg_queries.data_ptr<float>() : nullptr;
  float* vp = gated ? value.data_ptr<float>() : nullptr;
  float* gp = gated ? message.data_ptr<float>() : nullptr;
  auto* pp = gated ? reinterpret_cast<uint16_t*>(pair.data_ptr()) : nullptr;
  const float* wp = weight.data_ptr<float>();
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
#define LAUNCH_MIX(BF16, COUNT)                                                                                              \
  mix_kernel<BF16, COUNT><<<grid, kMixThreads, 0, stream>>>(states.data_ptr<float>(), states.size(1), partial.data_ptr(),  \
                                                            queries.data_ptr<float>(), queries.size(0), sp, mp, g0, vp, gp, pp, wp, op)
#define LAUNCH_MIX_COUNT(COUNT)                                                                                              \
  case COUNT:                                                                                                                \
    if (bf16) {                                                                                                              \
      LAUNCH_MIX(true, COUNT);                                                                                               \
    } else {                                                                                                                 \
      LAUNCH_MIX(false, COUNT);                                                                                              \
    }                                                                                                                        \
    break
  switch (count) {  // an instance a count: the states stay in registers
    LAUNCH_MIX_COUNT(0);
    LAUNCH_MIX_COUNT(1);
    LAUNCH_MIX_COUNT(2);
    LAUNCH_MIX_COUNT(3);
    LAUNCH_MIX_COUNT(4);
    default:
      LAUNCH_MIX_COUNT(5);
  }
#undef LAUNCH_MIX_COUNT
#undef LAUNCH_MIX
  if (gated) {
    const int pairs = rows * outputs;
    // low: every gate's pair through its own down projection, [rows, outputs, rank] in one launch for a few rows,
    // else [outputs, rows, rank] from bmm (the gate kernel reads either where it is)
    auto downs = down.narrow(0, g0, outputs);
    const bool few = rows <= kGemvRows;
    auto low = few ? gemv(pair, downs.reshape({outputs * rank, 2 * hidden}), outputs > 1 ? rank : outputs * rank,
                          outputs > 2 ? 2 * rank : outputs * rank, pair.new_empty(0))
                   : torch::bmm(pair, downs.transpose(1, 2));
    check(low.is_contiguous() && reinterpret_cast<uintptr_t>(low.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(forget.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(gain.data_ptr()) % 16 == 0,
          "gate tensors must be 16-byte aligned");
    const int64_t low_row = few ? outputs * rank : rank, low_out = few ? rank : static_cast<int64_t>(rows) * rank;
    const auto* lp = reinterpret_cast<const uint16_t*>(low.data_ptr());
    const auto* fp = reinterpret_cast<const uint16_t*>(forget.data_ptr());
    const auto* np = reinterpret_cast<const uint16_t*>(gain.data_ptr());
#define LAUNCH_GATE(R)                                                                                                                  \
  gate_apply_kernel<R><<<dim3(hidden / 64, outputs, (rows + (R) - 1) / (R)), 256, 0, stream>>>(vp, gp, lp, low_row, low_out, fp, np, \
                                                                                              squares.data_ptr<float>(), rows, g0, hidden)
    if (rows <= 4) {  // rows a block, the fastest measured: at 1-4 rows a block a row (1.7-6 us)
      LAUNCH_GATE(1);
    } else if (rows <= 16) {
      LAUNCH_GATE(4);
    } else if (rows <= 64) {  // 64 rows: 12 us (one gate), 29 (three)
      LAUNCH_GATE(8);
    } else {  // 128 rows: 21 us, 54
      LAUNCH_GATE(16);
    }
#undef LAUNCH_GATE
    gate_norm_kernel<<<dim3(pairs, hidden / 256), 256, 0, stream>>>(vp, squares.data_ptr<float>(), wp, op, rows, hidden);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// The index checks of a call whose rows come `steps` to a sequence: slots [R / steps] int32, and windows, empty (the
// stored windows advance) or BF16 [>= R / steps, >= steps, visits, 3, width] (the window after each row).
void check_steps(int rows, int64_t steps, const torch::Tensor& slots, const torch::Tensor& windows, const torch::Tensor& state) {
  check(steps >= 1 && rows % steps == 0 && slots.scalar_type() == torch::kInt32 && slots.numel() == rows / steps, "slots must be int32, one a sequence");
  check(windows.numel() == 0 ? steps == 1
                             : (windows.scalar_type() == torch::kBFloat16 && windows.is_contiguous() && windows.dim() == 5 &&
                                windows.size(0) >= rows / steps && windows.size(1) >= steps && windows.size(2) == state.size(1) &&
                                windows.size(3) == 3 && windows.size(4) == state.size(3)),
        "rows of a sequence need windows [sequences, steps, visits, 3, width]");
}

// x [R, H] BF16; taps [H, 4] FP32; state [slots, visits, 3, width] BF16; slots, windows, steps: `check_steps`. mode
// 0: -> residual [R, H] FP32; mode 1: `hidden_in` [R, H] BF16 -> residual; mode 2: `residual` [R, H] FP32 -> [R, H]
// BF16.
torch::Tensor conv(torch::Tensor x, torch::Tensor taps, torch::Tensor state, torch::Tensor slots, int64_t visit, int64_t offset,
                   torch::Tensor hidden_in, torch::Tensor residual, int64_t mode, torch::Tensor windows, int64_t steps) {
  const int rows = x.size(0), hidden = x.size(1);
  check(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 && hidden % 256 == 0, "x must be contiguous BF16 [R, 256 n]");
  check(taps.scalar_type() == torch::kFloat32 && taps.is_contiguous() && taps.size(0) == hidden && taps.size(1) == 4, "taps must be FP32 [H, 4]");
  check(state.scalar_type() == torch::kBFloat16 && state.is_contiguous() && state.dim() == 4 && state.size(2) == 3 &&
            visit >= 0 && visit < state.size(1) && offset + hidden <= state.size(3), "state must be BF16 [slots, visits, 3, width]");
  check_steps(rows, steps, slots, windows, state);
  check(mode == 2 ? (residual.scalar_type() == torch::kFloat32 && residual.is_contiguous() && residual.numel() == x.numel())
                  : mode == 0 || (hidden_in.scalar_type() == torch::kBFloat16 && hidden_in.is_contiguous() && hidden_in.numel() == x.numel()),
        "mode 2 reads an FP32 residual, mode 1 the BF16 hidden");
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int64_t width = state.size(3), slot_elems = state.size(1) * 3 * width;
  torch::Tensor out;
  if (mode == 2) {
    out = torch::empty_like(x);
  } else {
    residual = torch::empty({rows, hidden}, x.options().dtype(torch::kFloat32));
  }
  conv_kernel<<<dim3(rows, hidden / 256), 256, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(x.data_ptr()), taps.data_ptr<float>(), reinterpret_cast<uint16_t*>(state.data_ptr()),
      slots.data_ptr<int32_t>(), slot_elems, visit * 3 * width + offset, width,
      windows.numel() ? reinterpret_cast<uint16_t*>(windows.data_ptr()) : nullptr, steps, windows.numel() ? windows.size(1) : 1,
      mode == 1 ? reinterpret_cast<const uint16_t*>(hidden_in.data_ptr()) : nullptr, residual.data_ptr<float>(),
      mode == 2 ? reinterpret_cast<uint16_t*>(out.data_ptr()) : nullptr, mode, hidden);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return mode == 2 ? out : residual;
}

// -> (q [R, heads, 128] BF16, rel [R, heads, d_rel] FP32, sink [R, heads] FP32); K and V go to `pages` of the pools.
// pq, pk, pv: BF16 rows (they may be column ranges of one projection). slots, windows, steps: `check_steps`.
std::vector<torch::Tensor> prep(torch::Tensor pq, torch::Tensor pk, torch::Tensor pv, torch::Tensor q_scale, torch::Tensor r_scale,
                                torch::Tensor k_taps, torch::Tensor v_taps, torch::Tensor positions,
                                torch::Tensor state, torch::Tensor slots, int64_t visit, torch::Tensor k_pool, torch::Tensor v_pool,
                                torch::Tensor pages, bool full, double tau_floor, double tau_alpha, double qk_clip, double rel_clip,
                                torch::Tensor windows, int64_t steps) {
  const int rows = pq.size(0), heads = q_scale.size(0), d_rel = r_scale.size(1), kv_heads = k_pool.size(-2);
  const int kv = kv_heads * kHeadDim;
  const bool fp8 = k_pool.scalar_type() != torch::kBFloat16;
  check(pq.is_cuda() && pq.stride(1) == 1 && pk.stride(1) == 1 && pv.stride(1) == 1 && pk.stride(0) == pv.stride(0) &&
            pq.scalar_type() == torch::kBFloat16 && pk.scalar_type() == torch::kBFloat16 && pv.scalar_type() == torch::kBFloat16,
        "projections must be BF16 rows");
  check(pq.size(1) >= 2 * heads * kHeadDim + heads * d_rel + heads && pk.size(1) >= kv + (full ? 4 * kv_heads : 0) && pv.size(1) == pk.size(1) &&
            pk.size(0) == rows && pv.size(0) == rows, "unexpected projection widths");
  check(q_scale.scalar_type() == torch::kFloat32 && q_scale.is_contiguous() && q_scale.size(1) == kHeadDim && r_scale.scalar_type() == torch::kFloat32 &&
            r_scale.is_contiguous() && heads * d_rel <= kPrepThreads, "unexpected scales");
  check(k_taps.scalar_type() == torch::kFloat32 && k_taps.is_contiguous() && k_taps.numel() == 4 * kv && v_taps.scalar_type() == torch::kFloat32 &&
            v_taps.is_contiguous() && v_taps.numel() == 4 * kv, "taps must be FP32, 4 a channel");
  check(state.scalar_type() == torch::kBFloat16 && state.is_contiguous() && state.dim() == 4 && state.size(2) == 3 && state.size(3) >= 2 * kv &&
            visit >= 0 && visit < state.size(1), "state must be BF16 [slots, visits, 3, width]");
  check_steps(rows, steps, slots, windows, state);
  check(pages.scalar_type() == torch::kInt32 && pages.numel() == rows && positions.scalar_type() == torch::kInt64 && positions.numel() == rows,
        "pages int32 and positions int64, [R]");
  check(k_pool.size(-1) == kHeadDim && k_pool.element_size() == (fp8 ? 1 : 2) && v_pool.scalar_type() == k_pool.scalar_type() &&
            kv_heads <= heads, "unexpected K/V geometry");
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto q = torch::empty({rows, heads, kHeadDim}, pq.options());
  auto rel = torch::empty({rows, heads, d_rel}, pq.options().dtype(torch::kFloat32));
  auto sink = torch::empty({rows, heads}, pq.options().dtype(torch::kFloat32));
  const int64_t width = state.size(3), slot_elems = state.size(1) * 3 * width;
  const size_t shared = (heads * kHeadDim + heads * d_rel + 2 * heads) * sizeof(float);
  check(shared <= 48 * 1024, "prep's shared memory must fit 48 KB");
  const dim3 grid(rows, 3);
#define LAUNCH_PREP(FP8)                                                                                                     \
  prep_kernel<FP8><<<grid, kPrepThreads, shared, stream>>>(                                                                  \
      reinterpret_cast<const uint16_t*>(pq.data_ptr()), pq.stride(0), reinterpret_cast<const uint16_t*>(pk.data_ptr()),      \
      reinterpret_cast<const uint16_t*>(pv.data_ptr()), pk.stride(0), q_scale.data_ptr<float>(), r_scale.data_ptr<float>(),  \
      k_taps.data_ptr<float>(), v_taps.data_ptr<float>(),                                                                    \
      positions.data_ptr<int64_t>(), reinterpret_cast<uint16_t*>(state.data_ptr()), slots.data_ptr<int32_t>(), slot_elems,   \
      visit * 3 * width, width, windows.numel() ? reinterpret_cast<uint16_t*>(windows.data_ptr()) : nullptr, steps,          \
      windows.numel() ? windows.size(1) : 1, reinterpret_cast<uint8_t*>(k_pool.data_ptr()),                                  \
      reinterpret_cast<uint8_t*>(v_pool.data_ptr()),                                                                         \
      pages.data_ptr<int32_t>(), reinterpret_cast<uint16_t*>(q.data_ptr()), rel.data_ptr<float>(),                           \
      sink.data_ptr<float>(), heads, kv_heads, d_rel, full, tau_floor, tau_alpha, qk_clip, rel_clip)
  if (fp8) {
    LAUNCH_PREP(true);
  } else {
    LAUNCH_PREP(false);
  }
#undef LAUNCH_PREP
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, rel, sink};
}

// x [R, H] BF16; router [E, H] BF16, bias [E] FP32; done int32 [>= R], zero between calls (the kernel resets
// it) -> (ids int64 [R, topk], weights FP32 [R, topk]).
std::vector<torch::Tensor> route(torch::Tensor x, torch::Tensor router, torch::Tensor bias, torch::Tensor done, int64_t topk, double scale) {
  constexpr int kRows = 4;  // rows a block scores against the router rows it holds
  const int rows = x.size(0), hidden = x.size(1), experts = router.size(0);
  check(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16, "x must be contiguous BF16");
  check(router.scalar_type() == torch::kBFloat16 && router.is_contiguous() && router.size(1) == hidden && experts <= 128 && experts % 4 == 0 &&
            hidden == 2304 && bias.scalar_type() == torch::kFloat32 && bias.numel() == experts && topk <= 16 && topk <= experts,
        "unexpected router shapes");
  check(done.scalar_type() == torch::kInt32 && done.numel() >= (rows <= 16 ? rows : (rows + kRows - 1) / kRows), "done must be int32 [a counter a block group]");
  check(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(router.data_ptr()) % 16 == 0, "x and router must be 16-byte aligned");
  auto ids = torch::empty({rows, topk}, x.options().dtype(torch::kInt64));
  auto weights = torch::empty({rows, topk}, x.options().dtype(torch::kFloat32));
  auto scores = torch::empty({rows, experts}, x.options().dtype(torch::kFloat32));
  if (rows > 0) {
    const dim3 grid((rows + kRows - 1) / kRows, experts / 4);
    auto stream = c10::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const auto* rp = reinterpret_cast<const uint16_t*>(router.data_ptr());
    if (rows <= 16) {  // a block a row: the last of a row's expert blocks selects it
      route_kernel<9, 1><<<dim3(rows, experts / 4), 128, 0, stream>>>(xp, rp, bias.data_ptr<float>(), scores.data_ptr<float>(), done.data_ptr<int>(),
                                                   ids.data_ptr<int64_t>(), weights.data_ptr<float>(), rows, experts, topk, scale);
    } else {
      route_kernel<9, kRows><<<grid, 128, 0, stream>>>(xp, rp, bias.data_ptr<float>(), scores.data_ptr<float>(), done.data_ptr<int>(),
                                                       ids.data_ptr<int64_t>(), weights.data_ptr<float>(), rows, experts, topk, scale);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {ids, weights};
}

// x [R <= 16, H] and router [E, H] BF16 -> the router logits FP32 [R, E], x router^T summed as `route` sums them.
torch::Tensor route_logits(torch::Tensor x, torch::Tensor router) {
  const int rows = x.size(0), hidden = x.size(1), experts = router.size(0);
  check(rows <= 16, "route_logits takes at most 16 rows");
  check(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16, "x must be contiguous BF16");
  check(router.scalar_type() == torch::kBFloat16 && router.is_contiguous() && router.size(1) == hidden && experts % 4 == 0 && hidden == 2304,
        "unexpected router shapes");
  check(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(router.data_ptr()) % 16 == 0, "x and router must be 16-byte aligned");
  auto logits = torch::empty({rows, experts}, x.options().dtype(torch::kFloat32));
  if (rows > 0) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const auto* rp = reinterpret_cast<const uint16_t*>(router.data_ptr());
    route_kernel<9, 1, true><<<dim3(rows, experts / 4), 128, 0, stream>>>(xp, rp, nullptr, logits.data_ptr<float>(), nullptr, nullptr, nullptr,
                                                                          rows, experts, 0, 0.f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return logits;
}

// x [M, K] or [S, M, K] BF16 and w [N, K] BF16, or E4M3 with `scales` (FP32, one a segment), M <= 4 -> [M, N] BF16:
// x w^T, w's rows from `first` and from `second` (N for none) the second and third segments, which read x's second
// and third sets when x has them. Or w uint8 [N, 3K / 2], the NF12 copy of a BF16 matrix, with `scales` and its side
// buffer `escapes` (int16 [E, 8]). Launched with programmatic dependent launch (see `grid_wait`).
torch::Tensor gemv(torch::Tensor x, torch::Tensor w, int64_t first, int64_t second, torch::Tensor scales, torch::Tensor escapes) {
  check(x.is_cuda() && (x.dim() == 2 || x.dim() == 3) && x.is_contiguous() && x.scalar_type() == torch::kBFloat16, "x must be contiguous BF16 [(S,) M, K]");
  const int sets = x.dim() == 3 ? x.size(0) : 1, m = x.size(-2), k = x.size(-1), n = w.size(0);
  const bool fp8 = w.scalar_type() == torch::kFloat8_e4m3fn, nf12 = w.scalar_type() == torch::kUInt8;
  check(w.dim() == 2 && w.is_contiguous() && (fp8 || nf12 || w.scalar_type() == torch::kBFloat16) && w.size(1) == (nf12 ? k / 2 * 3 : k),
        "w must be contiguous BF16 or E4M3 [N, K], or NF12 [N, 3K / 2]");
  const int segments = 1 + (first < n) + (second < n);
  check(!(fp8 || nf12) || (scales.scalar_type() == torch::kFloat32 && scales.is_contiguous() && scales.numel() == segments),
        "an E4M3 or NF12 matrix needs an FP32 scale a segment");
  check(!nf12 || (k % 256 == 0 && escapes.is_cuda() && escapes.scalar_type() == torch::kInt16 && escapes.is_contiguous() && escapes.dim() == 2 &&
                  escapes.size(0) >= 1 && escapes.size(1) == 8), "an NF12 matrix has whole 256-value chunks and an int16 [E, 8] side buffer");
  const int row_bytes = k * (fp8 ? 1 : 2);  // as BF16 for NF12: the same warps a row, so the same sums
  check(m >= 1 && m <= kGemvRows && k % (fp8 ? 16 : 8) == 0 && row_bytes <= kGemvMaxSplit * kGemvChunks * 512, "unexpected projection shape");
  check(first <= second && (sets == 1 || sets == segments), "x's sets do not match the segments");
  auto out = torch::empty({m, n}, x.options());
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const float* sp = fp8 || nf12 ? scales.data_ptr<float>() : nullptr;
  const auto* ep = nf12 ? reinterpret_cast<const uint4*>(escapes.data_ptr()) : nullptr;
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  const int split = (row_bytes + kGemvChunks * 512 - 1) / (kGemvChunks * 512);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((n + kGemvPerBlock - 1) / kGemvPerBlock);
  cfg.blockDim = dim3(split * kGemvPerBlock * 32);
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const int ni = n, ki = k, fi = first, si = second;
  const int64_t stride = sets > 1 ? static_cast<int64_t>(m) * k : 0;
#define LAUNCH_GEMV(M_)                                                                                               \
  C10_CUDA_CHECK(fp8 ? cudaLaunchKernelEx(&cfg, gemv_kernel<M_, kFp8>, xp, wp, sp, op, ni, ki, fi, si, stride, ep)     \
                 : nf12 ? cudaLaunchKernelEx(&cfg, gemv_kernel<M_, kNf12>, xp, wp, sp, op, ni, ki, fi, si, stride, ep) \
                        : cudaLaunchKernelEx(&cfg, gemv_kernel<M_, kBf16>, xp, wp, sp, op, ni, ki, fi, si, stride, ep))
  switch (m) {
    case 1: LAUNCH_GEMV(1); break;
    case 2: LAUNCH_GEMV(2); break;
    case 3: LAUNCH_GEMV(3); break;
    default: LAUNCH_GEMV(4); break;
  }
#undef LAUNCH_GEMV
  return out;
}

// x [M, K] or [S, M, K] BF16 and w [N, K], E4M3 with an FP32 scale a segment or BF16, or a BF16 matrix's NF12 copy
// (uint8 [N, 3K / 2], its scales and its side buffer `escapes`): one to three stacked matrices (rows from `first` and
// `second`, N for none), 5 <= M <= 24, K a multiple of 256 -> [M, N] BF16 (`qkv_kernel`). Programmatic dependent
// launch as `gemv`.
torch::Tensor qkv(torch::Tensor x, torch::Tensor w, int64_t first, int64_t second, torch::Tensor scales, torch::Tensor escapes) {
  check(x.is_cuda() && (x.dim() == 2 || x.dim() == 3) && x.is_contiguous() && x.scalar_type() == torch::kBFloat16, "x must be contiguous BF16 [(S,) M, K]");
  const int sets = x.dim() == 3 ? x.size(0) : 1, m = x.size(-2), k = x.size(-1), n = w.size(0);
  const bool fp8 = w.scalar_type() == torch::kFloat8_e4m3fn, nf12 = w.scalar_type() == torch::kUInt8;
  check(w.dim() == 2 && w.is_contiguous() && (fp8 || nf12 || w.scalar_type() == torch::kBFloat16) && w.size(1) == (nf12 ? k / 2 * 3 : k),
        "w must be contiguous E4M3 or BF16 [N, K], or NF12 [N, 3K / 2]");
  const int segments = 1 + (first < n) + (second < n);
  check(0 < first && first <= second && second <= n && (sets == 1 || sets == segments), "the segments do not match w or x's sets");
  check(!(fp8 || nf12) || (scales.scalar_type() == torch::kFloat32 && scales.is_contiguous() && scales.numel() == segments),
        "an E4M3 or NF12 matrix needs an FP32 scale a segment");
  check(!nf12 || (escapes.is_cuda() && escapes.scalar_type() == torch::kInt16 && escapes.is_contiguous() && escapes.dim() == 2 &&
                  escapes.size(0) >= 1 && escapes.size(1) == 8), "an NF12 matrix has an int16 [E, 8] side buffer");
  check(m >= 5 && m <= 24 && k % kQkvK == 0, "unexpected projection shape");
  auto out = torch::empty({m, n}, x.options());
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const float* sp = fp8 || nf12 ? scales.data_ptr<float>() : nullptr;
  const auto* ep = nf12 ? reinterpret_cast<const uint4*>(escapes.data_ptr()) : nullptr;
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  const int fi = first, si = second;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((fi + kQkvTile - 1) / kQkvTile + (si - fi + kQkvTile - 1) / kQkvTile + (n - si + kQkvTile - 1) / kQkvTile);
  cfg.blockDim = dim3(kQkvThreads);
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const int64_t stride = sets > 1 ? static_cast<int64_t>(m) * k : 0;
#define LAUNCH_QKV(NT_)                                                                                                 \
  C10_CUDA_CHECK(fp8 ? cudaLaunchKernelEx(&cfg, qkv_kernel<NT_, kFp8>, xp, wp, sp, op, m, k, n, fi, si, stride, ep)     \
                 : nf12 ? cudaLaunchKernelEx(&cfg, qkv_kernel<NT_, kNf12>, xp, wp, sp, op, m, k, n, fi, si, stride, ep) \
                        : cudaLaunchKernelEx(&cfg, qkv_kernel<NT_, kBf16>, xp, wp, sp, op, m, k, n, fi, si, stride, ep))
  if (m <= 8) {
    LAUNCH_QKV(1);
  } else if (m <= 16) {
    LAUNCH_QKV(2);
  } else {
    LAUNCH_QKV(3);
  }
#undef LAUNCH_QKV
  return out;
}

// x [R, W] BF16 or FP32, weight [W] FP32 or empty -> x rsqrt(mean(x^2) + eps) (* weight), BF16 or FP32 [R, W];
// with `into` (FP32 [R, slots, W]) written to into[:, slot] instead.
torch::Tensor rms(torch::Tensor x, torch::Tensor weight, double eps, bool out_bf16, torch::Tensor into, int64_t slot) {
  const bool bf16 = x.scalar_type() == torch::kBFloat16, weighted = weight.numel() > 0, placed = into.numel() > 0;
  check(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && (bf16 || x.scalar_type() == torch::kFloat32) && x.size(1) <= kMixThreads * kMixPer,
        "x must be contiguous BF16 or FP32 [R, W <= 2304]");
  const int64_t rows = x.size(0), width = x.size(1);
  check(!weighted || (weight.scalar_type() == torch::kFloat32 && weight.is_contiguous() && weight.numel() == width), "weight must be FP32 [W]");
  check(!placed || (!out_bf16 && into.scalar_type() == torch::kFloat32 && into.is_contiguous() && into.dim() == 3 && into.size(0) == rows &&
                    into.size(2) == width && slot >= 0 && slot < into.size(1)), "into must be FP32 [R, slots, W]");
  auto out = placed ? into : torch::empty({rows, width}, x.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
  if (rows == 0) {
    return out;
  }
  auto stream = c10::cuda::getCurrentCUDAStream();
  const float* wp = weighted ? weight.data_ptr<float>() : nullptr;
  void* op = placed ? static_cast<void*>(into.data_ptr<float>() + slot * width) : out.data_ptr();
  const int64_t stride = placed ? into.size(1) * width : width;
  const unsigned grid = static_cast<unsigned>(rows);
  if (bf16 && out_bf16) {
    rms_kernel<true, true><<<grid, kMixThreads, 0, stream>>>(x.data_ptr(), wp, op, stride, width, eps);
  } else if (bf16) {
    rms_kernel<true, false><<<grid, kMixThreads, 0, stream>>>(x.data_ptr(), wp, op, stride, width, eps);
  } else if (out_bf16) {
    rms_kernel<false, true><<<grid, kMixThreads, 0, stream>>>(x.data_ptr(), wp, op, stride, width, eps);
  } else {
    rms_kernel<false, false><<<grid, kMixThreads, 0, stream>>>(x.data_ptr(), wp, op, stride, width, eps);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// x [R, W] BF16 -> values[:, slot] = x (BF16 [R, slots, W]) and scales[:, slot] its RMS scale (FP32 [R, slots]):
// a prefill block state, `rms`'s FP32 output as values * scales.
void state(torch::Tensor x, torch::Tensor values, torch::Tensor scales, int64_t slot, double eps) {
  check(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 && x.size(1) <= kMixThreads * kMixPer,
        "x must be contiguous BF16 [R, W <= 2304]");
  const int64_t rows = x.size(0), width = x.size(1);
  check(values.scalar_type() == torch::kBFloat16 && values.is_contiguous() && values.dim() == 3 && values.size(0) == rows &&
        values.size(2) == width && slot >= 0 && slot < values.size(1), "values must be BF16 [R, slots, W]");
  check(scales.scalar_type() == torch::kFloat32 && scales.is_contiguous() && scales.dim() == 2 && scales.size(0) == rows &&
        scales.size(1) == values.size(1), "scales must be FP32 [R, slots]");
  if (rows == 0) {
    return;
  }
  state_kernel<<<static_cast<unsigned>(rows), kMixThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint16_t*>(x.data_ptr()), reinterpret_cast<uint16_t*>(values.data_ptr()) + slot * width,
      scales.data_ptr<float>() + slot, values.size(1) * width, values.size(1), static_cast<int>(width), static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// down [P, H] BF16; weights [T, k] FP32; where [T, k] int64 rows of down, or empty for a token's rows in order
// -> [T, H] BF16.
torch::Tensor combine(torch::Tensor down, torch::Tensor where, torch::Tensor weights) {
  check(down.is_cuda() && down.dim() == 2 && down.is_contiguous() && down.scalar_type() == torch::kBFloat16, "down must be contiguous BF16 [P, H]");
  check(weights.dim() == 2 && weights.is_contiguous() && weights.scalar_type() == torch::kFloat32 && weights.numel() == down.size(0),
        "weights must be FP32 [T, k] over down's rows");
  const bool placed = where.numel() > 0;
  check(!placed || (where.is_contiguous() && where.scalar_type() == torch::kInt64 && where.sizes() == weights.sizes()), "where must be int64 [T, k]");
  auto out = torch::empty({weights.size(0), down.size(1)}, down.options());
  if (weights.size(0) > 0) {
    const dim3 grid(static_cast<unsigned>(weights.size(0)), static_cast<unsigned>((down.size(1) + 255) / 256));
    combine_kernel<<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint16_t*>(down.data_ptr()), placed ? where.data_ptr<int64_t>() : nullptr, weights.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()), static_cast<int>(weights.size(1)), static_cast<int>(down.size(1)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

// x [1 or G, T, H], message [G, T, H] FP32; down [G, R, 2H], forget, gain [G, H, R] BF16; weight [G, H] FP32; peaks
// [G, T] FP32 or empty -> BF16 [G, T, H]
torch::Tensor prefill_gate(torch::Tensor x, torch::Tensor message, torch::Tensor down, torch::Tensor forget, torch::Tensor gain, torch::Tensor weight,
                   double eps, torch::Tensor peaks) {
  check(message.is_cuda() && message.dim() == 3 && message.is_contiguous() && message.scalar_type() == torch::kFloat32 && message.size(2) == kGateH,
        "message must be contiguous FP32 [G, T, 2304]");
  const int gates = message.size(0), rows = message.size(1);
  check(x.dim() == 3 && x.is_contiguous() && x.scalar_type() == torch::kFloat32 && (x.size(0) == 1 || x.size(0) == gates) && x.size(1) == rows &&
        x.size(2) == kGateH, "x must be contiguous FP32 [1 or G, T, H]");
  check(down.is_contiguous() && down.scalar_type() == torch::kBFloat16 && down.dim() == 3 && down.size(0) == gates && down.size(1) == kGateR &&
        down.size(2) == 2 * kGateH, "down must be contiguous BF16 [G, 64, 2H]");
  check(forget.is_contiguous() && gain.is_contiguous() && forget.scalar_type() == torch::kBFloat16 && gain.scalar_type() == torch::kBFloat16 &&
        forget.dim() == 3 && forget.size(0) == gates && forget.size(1) == kGateH && forget.size(2) == kGateR && gain.sizes() == forget.sizes(),
        "forget and gain must be contiguous BF16 [G, H, 64]");
  check(weight.is_contiguous() && weight.scalar_type() == torch::kFloat32 && weight.numel() == static_cast<int64_t>(gates) * kGateH, "weight must be FP32 [G, H]");
  const auto aligned = [](const torch::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0; };
  check(aligned(x) && aligned(message) && aligned(down) && aligned(forget) && aligned(gain) && aligned(weight),
        "x, message, down, forget, gain and weight must be 16-byte aligned (vector loads)");
  const bool with_peaks = peaks.numel() > 0;
  check(!with_peaks || (peaks.is_contiguous() && peaks.scalar_type() == torch::kFloat32 && peaks.numel() == static_cast<int64_t>(gates) * rows),
        "peaks must be FP32 [G, T]");
  auto out = torch::empty({gates, rows, kGateH}, message.options().dtype(torch::kBFloat16));
  if (rows == 0 || gates == 0) return out;
  float* pp = with_peaks ? peaks.data_ptr<float>() : nullptr;
  const bool shared = x.size(0) != gates;
  const float e = static_cast<float>(eps);
  // 16 rows over a cluster of four blocks (576 channels each), the merged rows' quarter in each block's shared memory:
  // T 8,192: three gates on a shared x 6.07 -> 2.40 ms against the Triton kernel's four passes, one gate 2.07 -> 0.98,
  // three on their own x 6.08 -> 2.97; T 2,048 1.47 -> 0.65 and 0.56 -> 0.30 (spark4, gate/dev/gate_dev2.cu v10)
  launch_gate<16, 4, 2>(x, message, down, forget, gain, weight, out, pp, rows, gates, shared, e);
  return out;
}

// q [T, 24, 128] BF16; rel [T, 24, 16] BF16 (relative states); projT [E, 16] BF16 (the bias projection by distance);
// pq [T, stride] BF16 (output gate at gate_at + head x 128, sink logit at sink_at + head); k, v [pool, 8, 128] E4M3;
// index [keys] int32 pool rows of the keys at positions k_start ..; -> out [T, 24, 128] BF16 (and with want_peaks each
// CTA's largest |output|, FP32)
std::vector<torch::Tensor> prefill_swa(torch::Tensor q, torch::Tensor rel, torch::Tensor projT, torch::Tensor pq, int64_t gate_at, int64_t sink_at,
                               torch::Tensor k, torch::Tensor v, torch::Tensor index, int64_t q_start, int64_t k_start, int64_t window,
                               double scale, bool want_peaks, torch::Tensor qscale, torch::Tensor rscale, double clip_q, double clip_r) {
  const bool raw = qscale.numel() > 0;  // the queries from pq, scaled and clipped here
  TORCH_CHECK(pq.dim() == 2 && pq.is_contiguous() && pq.scalar_type() == torch::kBFloat16 && pq.size(1) % 2 == 0 && gate_at % 2 == 0,
              "pq [T, even width] contiguous BF16, gate_at even (paired loads)");
  TORCH_CHECK(gate_at >= 0 && sink_at >= 0 && gate_at + swa::kH * swa::kD <= pq.size(1) && sink_at + swa::kH <= pq.size(1) &&
                  (qscale.numel() == 0 || swa::kH * (swa::kD + swa::kR) <= pq.size(1)),
              "pq holds the output gates, the sink logits and (raw) the queries and relative states");
  const int tokens = pq.size(0);
  if (raw) {
    TORCH_CHECK(qscale.is_contiguous() && qscale.numel() == swa::kH * swa::kD && rscale.is_contiguous() && rscale.numel() == swa::kH * swa::kR &&
                    qscale.scalar_type() == torch::kFloat32 && rscale.scalar_type() == torch::kFloat32,
                "raw queries: q_scale [24, 128], r_scale [24, 16] FP32");
  } else {
    TORCH_CHECK(q.dim() == 3 && q.is_contiguous() && q.scalar_type() == torch::kBFloat16 && q.size(0) == tokens && q.size(1) == swa::kH &&
                    q.size(2) == swa::kD, "q [T, 24, 128] BF16");
    TORCH_CHECK(rel.dim() == 3 && rel.is_contiguous() && rel.scalar_type() == torch::kBFloat16 && rel.size(0) == tokens && rel.size(2) == swa::kR,
                "rel [T, 24, 16] BF16");
  }
  TORCH_CHECK(projT.is_contiguous() && projT.scalar_type() == torch::kBFloat16 && projT.size(1) == swa::kR, "projT [E, 16] BF16");
  TORCH_CHECK(k.scalar_type() == torch::kFloat8_e4m3fn && v.scalar_type() == torch::kFloat8_e4m3fn && k.dim() == 3 && k.size(1) == swa::kKVH &&
                  k.size(2) == swa::kD && v.sizes() == k.sizes() && k.is_contiguous() && v.is_contiguous(),
              "k, v [pool, 8, 128] E4M3");
  TORCH_CHECK(index.scalar_type() == torch::kInt32 && index.is_contiguous(), "index int32");
  TORCH_CHECK(window > 0 && window <= projT.size(0), "window within the bias extent");
  TORCH_CHECK(k_start <= q_start && index.size(0) >= q_start + tokens - k_start, "index covers the keys from k_start to the chunk's last token");
  const auto aligned4 = [](const torch::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()) % 4 == 0; };
  TORCH_CHECK(aligned4(pq) && aligned4(projT) && (raw || (aligned4(q) && aligned4(rel))), "pq, projT, q and rel 4-byte aligned (paired loads)");
  auto out = torch::empty({tokens, swa::kH, swa::kD}, pq.options());
  const dim3 grid((tokens + swa::kTT - 1) / swa::kTT, swa::kKVH);
  auto peaks = want_peaks ? torch::empty({static_cast<int64_t>(grid.x) * grid.y}, pq.options().dtype(torch::kFloat32)) : torch::Tensor();
  if (tokens) {
    const auto kernel = raw ? swa::swa_kernel<true> : swa::swa_kernel<false>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(swa::Smem))));  // per device
    kernel<<<grid, swa::kThreads, sizeof(swa::Smem), c10::cuda::getCurrentCUDAStream()>>>(
        raw ? nullptr : reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), raw ? nullptr : reinterpret_cast<const __nv_bfloat16*>(rel.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(projT.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(pq.data_ptr()),
        static_cast<int>(pq.size(1)), static_cast<int>(gate_at), static_cast<int>(sink_at), reinterpret_cast<const uint8_t*>(k.data_ptr()),
        reinterpret_cast<const uint8_t*>(v.data_ptr()), index.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        want_peaks ? peaks.data_ptr<float>() : nullptr, tokens, static_cast<int>(index.size(0)), static_cast<int>(q_start),
        static_cast<int>(k_start), static_cast<int>(window), static_cast<int>(projT.size(0)), static_cast<float>(scale),
        raw ? qscale.data_ptr<float>() : nullptr, raw ? rscale.data_ptr<float>() : nullptr, static_cast<float>(clip_q), static_cast<float>(clip_r));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return want_peaks ? std::vector<torch::Tensor>{out, peaks} : std::vector<torch::Tensor>{out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mix", &mix);
  m.def("conv", &conv);
  m.def("prep", &prep);
  m.def("route", &route);
  m.def("route_logits", &route_logits);
  m.def("gemv", &gemv);
  m.def("qkv", &qkv);
  m.def("rms", &rms);
  m.def("state", &state);
  m.def("prefill_swa", &prefill_swa);
  m.def("combine", &combine);
  m.def("prefill_gate", &prefill_gate);
}
