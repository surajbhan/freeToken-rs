// ft-gpu kernels: generic quantized matmul (q4_K / q6_K / bf16 / f32
// weights x f32 activations), expert-pair matmul, and the Qwen4 block ops
// (hyper-connections, gated DeltaNet, gated attention, PLE).
//
// Conventions: activations are row-major f32 [n][ld]; a weight is `rows`
// rows of `k` elements in GGUF block layout; Y[t][r] = sum_c W[r][c] X[t][c].

#include <cuda_fp16.h>
#include <stdint.h>

#define WARP 32
#define NT 8  // tokens accumulated in registers per warp

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(((uint32_t)b) << 16); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// ---- per-lane dequantization: each lane owns 8 elements of a 256-element
// super-block; `idx[i]` gives their positions so activations can be fetched.

// q4_K: 144 B = d(f16) dmin(f16) scales[12] qs[128]; lane l reads byte l of
// each 32-byte group j -> elements j*64+l (low nibble) and j*64+32+l (high).
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& s, int& m) {
    if (j < 4) {
        s = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        s = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

struct Q4K {
    static constexpr int BYTES = 144;
    __device__ static void deq(const uint8_t* b, int lane, float* v, int* idx) {
        const float d = h2f(*(const uint16_t*)b), dmin = h2f(*(const uint16_t*)(b + 2));
        const uint8_t* sc = b + 4;
        const uint8_t* qs = b + 16;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int s1, m1, s2, m2;
            scale_min_k4(2 * j, sc, s1, m1);
            scale_min_k4(2 * j + 1, sc, s2, m2);
            const uint8_t q = qs[j * 32 + lane];
            v[2 * j] = d * s1 * (q & 0xF) - dmin * m1;
            v[2 * j + 1] = d * s2 * (q >> 4) - dmin * m2;
            idx[2 * j] = j * 64 + lane;
            idx[2 * j + 1] = j * 64 + 32 + lane;
        }
    }
};

// q6_K: 210 B = ql[128] qh[64] scales[16](i8) d(f16); lane l covers, for
// each half h, elements h*128 + l + {0,32,64,96}.
struct Q6K {
    static constexpr int BYTES = 210;
    __device__ static void deq(const uint8_t* b, int lane, float* v, int* idx) {
        const float d = h2f(*(const uint16_t*)(b + 208));
        const int8_t* sc = (const int8_t*)(b + 192);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint8_t* ql = b + h * 64;
            const uint8_t* qh = b + 128 + h * 32;
            const int is = lane / 16;
            const uint8_t l0 = ql[lane], l1 = ql[lane + 32], hh = qh[lane];
            const int q1 = ((l0 & 0xF) | ((hh & 3) << 4)) - 32;
            const int q2 = ((l1 & 0xF) | (((hh >> 2) & 3) << 4)) - 32;
            const int q3 = ((l0 >> 4) | (((hh >> 4) & 3) << 4)) - 32;
            const int q4 = ((l1 >> 4) | (((hh >> 6) & 3) << 4)) - 32;
            v[4 * h + 0] = d * sc[h * 8 + is] * q1;
            v[4 * h + 1] = d * sc[h * 8 + is + 2] * q2;
            v[4 * h + 2] = d * sc[h * 8 + is + 4] * q3;
            v[4 * h + 3] = d * sc[h * 8 + is + 6] * q4;
            idx[4 * h + 0] = h * 128 + lane;
            idx[4 * h + 1] = h * 128 + lane + 32;
            idx[4 * h + 2] = h * 128 + lane + 64;
            idx[4 * h + 3] = h * 128 + lane + 96;
        }
    }
};

// bf16 / f32: lane l owns 8 consecutive elements l*8..l*8+7 of each 256 chunk
struct BF16 {
    static constexpr int BYTES = 512;
    __device__ static void deq(const uint8_t* b, int lane, float* v, int* idx) {
        const uint4 u = *(const uint4*)(b + lane * 16);
        const uint16_t* p = (const uint16_t*)&u;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            v[i] = bf2f(p[i]);
            idx[i] = lane * 8 + i;
        }
    }
};
struct F32 {
    static constexpr int BYTES = 1024;
    __device__ static void deq(const uint8_t* b, int lane, float* v, int* idx) {
        const float4 a = *(const float4*)(b + lane * 32);
        const float4 c = *(const float4*)(b + lane * 32 + 16);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = c.x; v[5] = c.y; v[6] = c.z; v[7] = c.w;
#pragma unroll
        for (int i = 0; i < 8; i++) idx[i] = lane * 8 + i;
    }
};

// One warp per output row, NT tokens per pass. Grid: (ceil(rows/4), ceil(n/NT)).
// beta = 0: Y = W X; beta = 1: Y += W X.
template <typename T>
__device__ void mm_body(const uint8_t* __restrict__ W, const float* __restrict__ X, int ldx, float* __restrict__ Y,
                        int ldy, int k, int rows, int n, int beta, int row) {
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int t0 = blockIdx.y * NT;
    const int nt = min(NT, n - t0);
    if (nt <= 0) return;
    const int nsb = k / 256;
    const uint8_t* wr = W + (size_t)row * nsb * T::BYTES;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) acc[t] = 0.f;
    for (int sb = 0; sb < nsb; sb++) {
        float v[8];
        int idx[8];
        T::deq(wr + (size_t)sb * T::BYTES, lane, v, idx);
        const float* xb = X + (size_t)t0 * ldx + sb * 256;
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t < nt) {
                const float* xt = xb + (size_t)t * ldx;
                float s = 0.f;
#pragma unroll
                for (int i = 0; i < 8; i++) s += v[i] * xt[idx[i]];
                acc[t] += s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if (t < nt) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) {
                float* y = Y + (size_t)(t0 + t) * ldy + row;
                *y = beta ? *y + s : s;
            }
        }
    }
}

#define MM_KERNEL(NAME, T)                                                                                   \
    extern "C" __global__ void __launch_bounds__(128) NAME(const uint8_t* W, const float* X, int ldx, float* Y, \
                                                           int ldy, int k, int rows, int n, int beta) {      \
        mm_body<T>(W, X, ldx, Y, ldy, k, rows, n, beta, blockIdx.x * 4 + (threadIdx.x >> 5));                \
    }
MM_KERNEL(mm_q4k, Q4K)
MM_KERNEL(mm_q6k, Q6K)
MM_KERNEL(mm_bf16, BF16)
MM_KERNEL(mm_f32, F32)

// Few rows, long k: one row per block, the 4 warps split the super-blocks.
// Grid: (rows, ceil(n/NT)).
template <typename T>
__device__ void mm_kw_body(const uint8_t* __restrict__ W, const float* __restrict__ X, int ldx, float* __restrict__ Y,
                           int ldy, int k, int rows, int n, int beta) {
    const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t0 = blockIdx.y * NT;
    const int nt = min(NT, n - t0);
    const int nsb = k / 256;
    const uint8_t* wr = W + (size_t)row * nsb * T::BYTES;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) acc[t] = 0.f;
    for (int sb = warp; sb < nsb; sb += 4) {
        float v[8];
        int idx[8];
        T::deq(wr + (size_t)sb * T::BYTES, lane, v, idx);
        const float* xb = X + (size_t)t0 * ldx + sb * 256;
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t < nt) {
                const float* xt = xb + (size_t)t * ldx;
                float s = 0.f;
#pragma unroll
                for (int i = 0; i < 8; i++) s += v[i] * xt[idx[i]];
                acc[t] += s;
            }
        }
    }
    __shared__ float red[4][NT];
#pragma unroll
    for (int t = 0; t < NT; t++) {
        const float s = warp_sum(acc[t]);
        if (lane == 0) red[warp][t] = s;
    }
    __syncthreads();
    if (threadIdx.x < nt) {
        const int t = threadIdx.x;
        const float s = red[0][t] + red[1][t] + red[2][t] + red[3][t];
        float* y = Y + (size_t)(t0 + t) * ldy + row;
        *y = beta ? *y + s : s;
    }
}
#define MMKW_KERNEL(NAME, T)                                                                                 \
    extern "C" __global__ void __launch_bounds__(128) NAME(const uint8_t* W, const float* X, int ldx, float* Y, \
                                                           int ldy, int k, int rows, int n, int beta) {      \
        mm_kw_body<T>(W, X, ldx, Y, ldy, k, rows, n, beta);                                                  \
    }
MMKW_KERNEL(mmkw_q4k, Q4K)
MMKW_KERNEL(mmkw_q6k, Q6K)
MMKW_KERNEL(mmkw_bf16, BF16)
MMKW_KERNEL(mmkw_f32, F32)

// Expert groups: group g = one cached expert (weight block wptr[g]) and up
// to NT tokens: activation rows xr[g][t], output rows yr[g][t] (-1 = pad).
// Each weight super-block is dequantized once for all the group's tokens.
// Grid: (ceil(rows/4), n_groups).
template <typename T>
__device__ void grp_body(const uint64_t* wptr, const int* xr, const int* yr, const float* X, int ldx, float* Y, int ldy,
                         int k, int rows) {
    const int g = blockIdx.y;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int nsb = k / 256;
    const uint8_t* wr = (const uint8_t*)wptr[g] + (size_t)row * nsb * T::BYTES;
    int xs[NT];
    int nt = 0;
#pragma unroll
    for (int t = 0; t < NT; t++) {
        xs[t] = xr[g * NT + t];
        if (xs[t] >= 0) nt = t + 1;
    }
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) acc[t] = 0.f;
    for (int sb = 0; sb < nsb; sb++) {
        float v[8];
        int idx[8];
        T::deq(wr + (size_t)sb * T::BYTES, lane, v, idx);
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t < nt) {
                const float* xt = X + (size_t)xs[t] * ldx + sb * 256;
                float s = 0.f;
#pragma unroll
                for (int i = 0; i < 8; i++) s += v[i] * xt[idx[i]];
                acc[t] += s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if (t < nt) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) Y[(size_t)yr[g * NT + t] * ldy + row] = s;
        }
    }
}
#define GRP_KERNEL(NAME, T)                                                                                    \
    extern "C" __global__ void __launch_bounds__(128) NAME(const uint64_t* wptr, const int* xr, const int* yr,   \
                                                           const float* X, int ldx, float* Y, int ldy, int k,   \
                                                           int rows) {                                         \
        grp_body<T>(wptr, xr, yr, X, ldx, Y, ldy, k, rows);                                                    \
    }
GRP_KERNEL(grp_q4k, Q4K)
GRP_KERNEL(grp_q6k, Q6K)

// dst[idx[i]] = src[i] (rows of h)
extern "C" __global__ void scatter_rows_f32(const float* src, const int* idx, float* dst, int h) {
    const int r = blockIdx.x;
    for (int d = threadIdx.x; d < h; d += blockDim.x) dst[(size_t)idx[r] * h + d] = src[(size_t)r * h + d];
}

// Expert pairs: pair p multiplies weight block wptr[p] (rows x k) with
// activation row xrow[p] into output row p of Y (ldy). Grid: (ceil(rows/4), n_pairs).
template <typename T>
__device__ void pair_body(const uint64_t* wptr, const int* xrow, const float* X, int ldx, const int* orow, float* Y,
                          int ldy, int k, int rows) {
    const int p = blockIdx.y;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int nsb = k / 256;
    const uint8_t* wr = (const uint8_t*)wptr[p] + (size_t)row * nsb * T::BYTES;
    const float* x = X + (size_t)xrow[p] * ldx;
    float acc = 0.f;
    for (int sb = 0; sb < nsb; sb++) {
        float v[8];
        int idx[8];
        T::deq(wr + (size_t)sb * T::BYTES, lane, v, idx);
#pragma unroll
        for (int i = 0; i < 8; i++) acc += v[i] * x[sb * 256 + idx[i]];
    }
    acc = warp_sum(acc);
    if (lane == 0) Y[(size_t)(orow ? orow[p] : p) * ldy + row] = acc;
}
#define PAIR_KERNEL(NAME, T)                                                                                    \
    extern "C" __global__ void __launch_bounds__(128) NAME(const uint64_t* wptr, const int* xrow, const float* X, \
                                                           int ldx, const int* orow, float* Y, int ldy, int k,   \
                                                           int rows) {                                         \
        pair_body<T>(wptr, xrow, X, ldx, orow, Y, ldy, k, rows);                                               \
    }
PAIR_KERNEL(pair_q4k, Q4K)
PAIR_KERNEL(pair_q6k, Q6K)

// ---- int8 activation path (dp4a)
//
// q8 activation block: f32 d, f32 s (= d * sum q), int8 q[32]  (40 bytes,
// 8-byte aligned). Weights stay in GGUF layout.
#define Q8B 40

// X [n][k] f32 -> Q [n][k/32] q8 blocks. Grid: (ceil(k/256), n), block 256: warp per block.
extern "C" __global__ void quant_q8(const float* X, int ldx, uint8_t* Q, int k) {
    const int t = blockIdx.y;
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b * 32 >= k) return;
    const float x = X[(size_t)t * ldx + b * 32 + lane];
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    const float d = a / 127.f;
    const int q = d > 0.f ? __float2int_rn(x / d) : 0;
    int sq = q;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
    uint8_t* blk = Q + ((size_t)t * (k / 32) + b) * Q8B;
    if (lane == 0) {
        ((float*)blk)[0] = d;
        ((float*)blk)[1] = d * sq;
    }
    ((int8_t*)(blk + 8))[lane] = (int8_t)q;
}

__device__ __forceinline__ int ld_i32_2(const uint8_t* p) {  // 2-byte aligned 32-bit load
    const uint16_t* h = (const uint16_t*)p;
    return (int)((uint32_t)h[0] | ((uint32_t)h[1] << 16));
}

// q4_K x q8: lane part p = lane%8 of super-block sb covers bytes 16*(p%2)..+16
// of 32-byte group j = p/2: 16 values of sub-block 2j (low nibbles) and 16 of
// sub-block 2j+1 (high nibbles).
struct DQ4K {
    static constexpr int BYTES = 144;
    __device__ static float dot(const uint8_t* b, int p, const uint8_t* q8) {
        const int j = p >> 1, half = p & 1;
        const uint4 w = *(const uint4*)(b + 16 + j * 32 + half * 16);
        const uint8_t* blo = q8 + (2 * j) * Q8B;
        const uint8_t* bhi = q8 + (2 * j + 1) * Q8B;
        const int* xlo = (const int*)(blo + 8 + half * 16);
        const int* xhi = (const int*)(bhi + 8 + half * 16);
        const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
        int dlo = 0, dhi = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            dlo = __dp4a((int)(ws[i] & 0x0F0F0F0F), xlo[i], dlo);
            dhi = __dp4a((int)((ws[i] >> 4) & 0x0F0F0F0F), xhi[i], dhi);
        }
        int s1, m1, s2, m2;
        scale_min_k4(2 * j, b + 4, s1, m1);
        scale_min_k4(2 * j + 1, b + 4, s2, m2);
        const float d = h2f(*(const uint16_t*)b), dmin = h2f(*(const uint16_t*)(b + 2));
        const float* flo = (const float*)blo;
        const float* fhi = (const float*)bhi;
        // the min term uses the whole block's sum; each half adds half of it
        return d * (s1 * flo[0] * dlo + s2 * fhi[0] * dhi) - dmin * 0.5f * (m1 * flo[1] + m2 * fhi[1]);
    }
};

// q6_K x q8: part p: h = p/4 (128-value half), qt = p%4 -> positions
// h*128 + m*32 + qt*8 + 0..7 for m = 0..3.
struct DQ6K {
    static constexpr int BYTES = 210;
    __device__ static float dot(const uint8_t* b, int p, const uint8_t* q8) {
        const int h = p >> 2, qt = p & 3;
        const uint8_t* ql = b + h * 64 + qt * 8;
        const uint8_t* qh = b + 128 + h * 32 + qt * 8;
        const int8_t* sc = (const int8_t*)(b + 192) + h * 8 + (qt >> 1);
        const float d = h2f(*(const uint16_t*)(b + 208));
        int l0[2] = {ld_i32_2(ql), ld_i32_2(ql + 4)};
        int l1[2] = {ld_i32_2(ql + 32), ld_i32_2(ql + 36)};
        int hh[2] = {ld_i32_2(qh), ld_i32_2(qh + 4)};
        float sum = 0.f;
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const uint8_t* xb = q8 + (h * 4 + m) * Q8B;
            const int* xq = (const int*)(xb + 8 + qt * 8);
            int acc = 0;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int src = (m & 1) ? l1[i] : l0[i];
                const int lo = (m & 2) ? ((src >> 4) & 0x0F0F0F0F) : (src & 0x0F0F0F0F);
                const int hb = ((hh[i] >> (2 * m)) & 0x03030303) << 4;
                const int v = __vsubss4(lo | hb, 0x20202020);
                acc = __dp4a(v, xq[i], acc);
            }
            sum += sc[2 * m] * ((const float*)xb)[0] * acc;
        }
        return d * sum;
    }
};

// One warp per row; a warp step covers 4 super-blocks (8 lanes each).
// Q: q8 activations [n][k/32]. Grid: (ceil(rows/4), ceil(n/NT)).
template <typename T>
__device__ void mmq_body(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Q, float* __restrict__ Y, int ldy,
                         int k, int rows, int n, int beta, int row, const uint8_t* wrow_override) {
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int t0 = blockIdx.y * NT;
    const int nt = min(NT, n - t0);
    if (nt <= 0) return;
    const int nsb = k / 256, nb = k / 32;
    const uint8_t* wr = wrow_override ? wrow_override : W + (size_t)row * nsb * T::BYTES;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) acc[t] = 0.f;
    const int p = lane & 7;
    for (int sb = lane >> 3; sb < nsb; sb += 4) {
        const uint8_t* b = wr + (size_t)sb * T::BYTES;
#pragma unroll
        for (int t = 0; t < NT; t++)
            if (t < nt) acc[t] += T::dot(b, p, Q + ((size_t)(t0 + t) * nb + sb * 8) * Q8B);
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if (t < nt) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) {
                float* y = Y + (size_t)(t0 + t) * ldy + row;
                *y = beta ? *y + s : s;
            }
        }
    }
}
#define MMQ_KERNEL(NAME, T)                                                                                   \
    extern "C" __global__ void __launch_bounds__(128) NAME(const uint8_t* W, const uint8_t* Q, float* Y, int ldy, \
                                                           int k, int rows, int n, int beta) {               \
        mmq_body<T>(W, Q, Y, ldy, k, rows, n, beta, blockIdx.x * 4 + (threadIdx.x >> 5), nullptr);            \
    }
MMQ_KERNEL(mmq_q4k, DQ4K)
MMQ_KERNEL(mmq_q6k, DQ6K)

// Expert groups on q8 activations (see grp_body): xr/yr per group, NT slots.
template <typename T>
__device__ void grpq_body(const uint64_t* wptr, const int* xr, const int* yr, const uint8_t* Q, float* Y, int ldy, int k,
                          int rows) {
    const int g = blockIdx.y;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int nsb = k / 256, nb = k / 32;
    const uint8_t* wr = (const uint8_t*)wptr[g] + (size_t)row * nsb * T::BYTES;
    int xs[NT];
    int nt = 0;
#pragma unroll
    for (int t = 0; t < NT; t++) {
        xs[t] = xr[g * NT + t];
        if (xs[t] >= 0) nt = t + 1;
    }
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) acc[t] = 0.f;
    const int p = lane & 7;
    for (int sb = lane >> 3; sb < nsb; sb += 4) {
        const uint8_t* b = wr + (size_t)sb * T::BYTES;
#pragma unroll
        for (int t = 0; t < NT; t++)
            if (t < nt) acc[t] += T::dot(b, p, Q + ((size_t)xs[t] * nb + sb * 8) * Q8B);
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if (t < nt) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) Y[(size_t)yr[g * NT + t] * ldy + row] = s;
        }
    }
}
#define GRPQ_KERNEL(NAME, T)                                                                                     \
    extern "C" __global__ void __launch_bounds__(128) NAME(const uint64_t* wptr, const int* xr, const int* yr,     \
                                                           const uint8_t* Q, float* Y, int ldy, int k, int rows) { \
        grpq_body<T>(wptr, xr, yr, Q, Y, ldy, k, rows);                                                          \
    }
GRPQ_KERNEL(grpq_q4k, DQ4K)
GRPQ_KERNEL(grpq_q6k, DQ6K)

// Delta rule, warp-cooperative: block = (run, value head), 512 threads; warp
// w owns state rows 8w..8w+7, lane owns columns 4*lane..4*lane+3 of each
// (32 floats/thread, coalesced float4 state I/O). Row dots by warp shuffles.
extern "C" __global__ void __launch_bounds__(512) gdn_rec_w(const float* Y, int cd, const int* runs, float* S, int nkh,
                                                           int nvh, const float* decay, const float* beta,
                                                           const float* Z, int ldz, const float* nw, float eps,
                                                           float* O) {
    const int DK = 128;
    const int run = blockIdx.x / nvh, hv = blockIdx.x % nvh;
    const int slot = runs[3 * run], a = runs[3 * run + 1], cnt = runs[3 * run + 2];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kh = hv % nkh, kd = nkh * DK;
    float* st = S + ((size_t)slot * nvh + hv) * DK * DK;
    float s[8][4];
#pragma unroll
    for (int r = 0; r < 8; r++) {
        const float4 v = *(const float4*)(st + (size_t)(warp * 8 + r) * DK + lane * 4);
        s[r][0] = v.x; s[r][1] = v.y; s[r][2] = v.z; s[r][3] = v.w;
    }
    __shared__ float osh[128];
    __shared__ float red[16];
    for (int e = a; e < a + cnt; e++) {
        const float* y = Y + (size_t)e * cd;
        const float4 k4 = *(const float4*)(y + kd + kh * DK + lane * 4);
        const float4 q4 = *(const float4*)(y + kh * DK + lane * 4);
        const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
        const float qq[4] = {q4.x, q4.y, q4.z, q4.w};
        const float dc = decay[e * nvh + hv], bt = beta[e * nvh + hv];
        const float* vv = y + 2 * kd + hv * DK;
#pragma unroll
        for (int r = 0; r < 8; r++) {
            float sk = 0.f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                s[r][c] *= dc;
                sk += s[r][c] * kk[c];
            }
            sk = warp_sum(sk);
            const float d = (vv[warp * 8 + r] - sk) * bt;
            float o = 0.f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                s[r][c] += d * kk[c];
                o += s[r][c] * qq[c];
            }
            o = warp_sum(o);
            if (lane == 0) osh[warp * 8 + r] = o;
        }
        __syncthreads();
        // gated RMSNorm over the 128 outputs (threads 0..127)
        float o = 0.f;
        if (threadIdx.x < DK) o = osh[threadIdx.x];
        float sq = warp_sum(o * o);
        if (threadIdx.x < DK && lane == 0) red[warp] = sq;
        __syncthreads();
        if (threadIdx.x < DK) {
            const float tot = red[0] + red[1] + red[2] + red[3];
            const int j = threadIdx.x;
            const float z = Z[(size_t)e * ldz + hv * DK + j];
            O[(size_t)e * nvh * DK + hv * DK + j] = o * rsqrtf(tot / DK + eps) * nw[j] * sigm(z);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 8; r++)
        *(float4*)(st + (size_t)(warp * 8 + r) * DK + lane * 4) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
}

// ---- elementwise / norms

// Y[r] = rmsnorm(X[r]) * gamma[(r % groups)] ; one block per row of `dim`.
// gamma may be null. X and Y may alias.
extern "C" __global__ void rmsnorm_g(const float* X, int ldx, const float* gamma, float* Y, int ldy, int dim, int groups,
                                     float eps) {
    const int r = blockIdx.x;
    const float* x = X + (size_t)r * ldx;
    float* y = Y + (size_t)r * ldy;
    __shared__ float red[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) s += x[i] * x[i];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float sc = rsqrtf(red[0] / dim + eps);
    const float* g = gamma ? gamma + (size_t)(r % groups) * dim : nullptr;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) y[i] = x[i] * sc * (g ? g[i] : 1.f);
}

// res[t] = hc copies of emb[t]
extern "C" __global__ void hc_init(const float* emb, float* res, int h, int hc, int n) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < h * hc; i += blockDim.x) res[(size_t)t * h * hc + i] = emb[(size_t)t * h + i % h];
}

// LI[t] = [lo(lr) | inject(hc)] raw; lo <- silu(lo/hc), inj <- inj/hc
extern "C" __global__ void hc_lo(const float* LI, int ldli, float* lo, float* inj, int lr, int hc, int has_inj, int n) {
    const int t = blockIdx.x;
    const float inv = 1.f / hc;
    for (int j = threadIdx.x; j < lr; j += blockDim.x) lo[(size_t)t * lr + j] = siluf(LI[(size_t)t * ldli + j] * inv);
    if (has_inj && threadIdx.x < hc) inj[t * hc + threadIdx.x] = LI[(size_t)t * ldli + lr + threadIdx.x] * inv;
}

// mixed[t][d] = 1/hc sum_s xn[t][s][d] * sigmoid(gate[t][s][d])
extern "C" __global__ void hc_mean(const float* xn, const float* gate, float* mixed, int h, int hc) {
    const int t = blockIdx.x;
    const float inv = 1.f / hc;
    for (int d = threadIdx.x; d < h; d += blockDim.x) {
        float m = 0.f;
        for (int s = 0; s < hc; s++) {
            const size_t o = (size_t)t * h * hc + (size_t)s * h + d;
            m += xn[o] * sigm(gate[o]);
        }
        mixed[(size_t)t * h + d] = m * inv;
    }
}

// res[t][s][d] += 2 sigmoid(inj[t][s]) * out[t][d]
extern "C" __global__ void hc_combine(float* res, const float* out, const float* inj, int h, int hc) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < h * hc; i += blockDim.x) {
        const int s = i / h, d = i % h;
        res[(size_t)t * h * hc + i] += 2.f * sigm(inj[t * hc + s]) * out[(size_t)t * h + d];
    }
}

// A[r][j] = silu(G[r][j]) * U[r][j]; G and U rows of `ff` at ld
extern "C" __global__ void swiglu(const float* G, const float* U, int ld, float* A, int lda, int ff) {
    const int r = blockIdx.x;
    for (int j = threadIdx.x; j < ff; j += blockDim.x)
        A[(size_t)r * lda + j] = siluf(G[(size_t)r * ld + j]) * U[(size_t)r * ld + j];
}

// out[t] = sigmoid(shg[t]) * sh[t] + sum_k w[t][k] * Yp[pidx[t][k]]
extern "C" __global__ void moe_reduce(const float* sh, const float* shg, const float* Yp, const int* pidx,
                                      const float* pw, float* out, int h, int topk) {
    const int t = blockIdx.x;
    const float g = sigm(shg[t]);
    for (int d = threadIdx.x; d < h; d += blockDim.x) {
        float a = g * sh[(size_t)t * h + d];
        for (int k = 0; k < topk; k++) a += pw[t * topk + k] * Yp[(size_t)pidx[t * topk + k] * h + d];
        out[(size_t)t * h + d] = a;
    }
}

// ---- gated DeltaNet

// Run = (slot, first entry, count): entries of one slot, in order.
// Causal depthwise conv (kernel K) + SiLU over qkv channels using and
// updating each slot's conv state [K-1][cd]. Grid: (ceil(cd/256), n_runs).
extern "C" __global__ void gdn_conv(const float* QKV, int ldq, const int* runs, float* cstate, int cd, const float* cw,
                                    int K, float* Y) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= cd) return;
    const int slot = runs[3 * blockIdx.y], a = runs[3 * blockIdx.y + 1], cnt = runs[3 * blockIdx.y + 2];
    float* st = cstate + (size_t)slot * (K - 1) * cd;
    float w[8], hist[8];
    for (int i = 0; i < K; i++) w[i] = cw[ch * K + i];
    for (int i = 0; i < K - 1; i++) hist[i] = st[i * cd + ch];
    for (int e = a; e < a + cnt; e++) {
        const float x = QKV[(size_t)e * ldq + ch];
        float s = w[K - 1] * x;
        for (int i = 0; i < K - 1; i++) s += w[i] * hist[i];
        Y[(size_t)e * cd + ch] = siluf(s);
        for (int i = 0; i + 1 < K - 1; i++) hist[i] = hist[i + 1];
        if (K > 1) hist[K - 2] = x;
    }
    for (int i = 0; i < K - 1; i++) st[i * cd + ch] = hist[i];
}

// L2-normalize q and k heads (dk each) of Y[e] in place, scale q by 1/sqrt(dk);
// decay/beta per value head. Grid: n entries; block 128 threads.
extern "C" __global__ void gdn_prep(float* Y, int cd, int nkh, int dk, const float* BA, int ldba, int nvh,
                                    const float* dt_bias, const float* A, float* decay, float* beta, float eps) {
    const int e = blockIdx.x;
    float* y = Y + (size_t)e * cd;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const float qs = rsqrtf((float)dk);
    for (int hh = warp; hh < 2 * nkh; hh += nw) {
        float* v = y + hh * dk;
        float s = 0.f;
        for (int i = lane; i < dk; i += 32) s += v[i] * v[i];
        s = warp_sum(s);
        const float r = rsqrtf(fmaxf(s, eps * eps)) * (hh < nkh ? qs : 1.f);
        // ggml_l2_norm: x / max(||x||, eps)
        for (int i = lane; i < dk; i += 32) v[i] *= r;
    }
    for (int hv = threadIdx.x; hv < nvh; hv += blockDim.x) {
        const float al = BA[(size_t)e * ldba + nvh + hv] + dt_bias[hv];
        const float sp = al > 20.f ? al : log1pf(__expf(al));
        decay[e * nvh + hv] = __expf(sp * A[hv]);
        beta[e * nvh + hv] = sigm(BA[(size_t)e * ldba + hv]);
    }
}

// Delta rule. Block per (run, value head), DV threads; thread j owns state
// row j (DK floats in registers). S <- decay S; d = beta (v_j - S_j.k);
// S_j += d k; o_j = S_j.q. Then gated RMSNorm: o * rsqrt(mean o^2) * w * sigmoid(z).
template <int DK>
__device__ void gdn_rec_body(const float* Y, int cd, const int* runs, float* S, int nkh, int nvh, const float* decay,
                             const float* beta, const float* Z, int ldz, const float* nw, float eps, float* O) {
    const int run = blockIdx.x / nvh, hv = blockIdx.x % nvh;
    const int slot = runs[3 * run], a = runs[3 * run + 1], cnt = runs[3 * run + 2];
    const int j = threadIdx.x;  // DV == DK == blockDim
    const int kh = hv % nkh;
    const int kd = nkh * DK;
    float* st = S + ((size_t)slot * nvh + hv) * DK * DK + (size_t)j * DK;
    float s[DK];
#pragma unroll
    for (int c = 0; c < DK; c++) s[c] = st[c];
    __shared__ float kq[2 * DK];
    __shared__ float red[DK / 32];
    for (int e = a; e < a + cnt; e++) {
        const float* y = Y + (size_t)e * cd;
        __syncthreads();
        kq[j] = y[kd + kh * DK + j];
        kq[DK + j] = y[kh * DK + j];
        __syncthreads();
        const float dc = decay[e * nvh + hv], bt = beta[e * nvh + hv];
        float sk = 0.f;
#pragma unroll
        for (int c = 0; c < DK; c++) {
            s[c] *= dc;
            sk += s[c] * kq[c];
        }
        const float d = (y[2 * kd + hv * DK + j] - sk) * bt;
        float o = 0.f;
#pragma unroll
        for (int c = 0; c < DK; c++) {
            s[c] += d * kq[c];
            o += s[c] * kq[DK + c];
        }
        // gated RMSNorm over the DV outputs of this head
        float sq = warp_sum(o * o);
        if ((j & 31) == 0) red[j >> 5] = sq;
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < DK / 32; i++) tot += red[i];
        const float z = Z[(size_t)e * ldz + hv * DK + j];
        O[(size_t)e * nvh * DK + hv * DK + j] = o * rsqrtf(tot / DK + eps) * nw[j] * sigm(z);
    }
#pragma unroll
    for (int c = 0; c < DK; c++) st[c] = s[c];
}
extern "C" __global__ void __launch_bounds__(128) gdn_rec128(const float* Y, int cd, const int* runs, float* S, int nkh,
                                                            int nvh, const float* decay, const float* beta,
                                                            const float* Z, int ldz, const float* nw, float eps,
                                                            float* O) {
    gdn_rec_body<128>(Y, cd, runs, S, nkh, nvh, decay, beta, Z, ldz, nw, eps, O);
}

// ---- gated attention

// Per (entry, head): q = rmsnorm(Qf[e][h][0:hd]) * qn, rope; for kv heads
// also k = rmsnorm(K)*kn, rope, and append k,v (f16) at pos into the slot
// cache [slot][max_seq][nkv][hd]. Grid: (n, nh); block hd/2... uses hd threads.
extern "C" __global__ void attn_prep(const float* Qf, int ldq, const float* Kx, const float* Vx, int ldkv,
                                     const int* slot, const int* pos, const float* qn, const float* kn,
                                     const float* inv_freq, int n_rot, int nh, int nkv, int hd, float eps, float* Q,
                                     __half* Kc, __half* Vc, int max_seq) {
    const int e = blockIdx.x, h = blockIdx.y, i = threadIdx.x;  // hd threads
    __shared__ float buf[512];
    __shared__ float red[32];
    const int p = pos[e];
    auto norm_rope = [&](const float* src, const float* g, float* dst) {
        const float x = src[i];
        float s = warp_sum(x * x);
        if ((i & 31) == 0) red[i >> 5] = s;
        __syncthreads();
        float tot = 0.f;
        for (int w = 0; w < (hd >> 5); w++) tot += red[w];
        buf[i] = x * rsqrtf(tot / hd + eps) * g[i];
        __syncthreads();
        float out = buf[i];
        const int half = n_rot / 2;
        if (i < n_rot) {
            const int fi = i < half ? i : i - half;
            float sn, cs;
            __sincosf((float)p * inv_freq[fi], &sn, &cs);
            if (i < half)
                out = buf[i] * cs - buf[i + half] * sn;
            else
                out = buf[i] * cs + buf[i - half] * sn;
        }
        __syncthreads();
        dst[i] = out;
    };
    float* q = Q + ((size_t)e * nh + h) * hd;
    norm_rope(Qf + (size_t)e * ldq + (size_t)h * 2 * hd, qn, q);
    if (h < nkv) {
        __syncthreads();
        __shared__ float kout[512];
        norm_rope(Kx + (size_t)e * ldkv + h * hd, kn, kout);
        __syncthreads();
        const size_t o = (((size_t)slot[e] * max_seq + p) * nkv + h) * hd + i;
        Kc[o] = __float2half(kout[i]);
        Vc[o] = __float2half(Vx[(size_t)e * ldkv + h * hd + i]);
    }
}

// Flash-decode attention for one (entry, head): keys 0..pos[e] of the slot.
// Block 256 threads = 8 warps; warp w takes keys t = w, w+8, ...; lane owns
// hd/32 output dims. Output gated by sigmoid(gate) from Qf.
extern "C" __global__ void attn_fwd(const float* Q, const __half* Kc, const __half* Vc, const int* slot,
                                    const int* pos, int nh, int nkv, int hd, int max_seq, float scale,
                                    const float* Qf, int ldq, float* O) {
    const int e = blockIdx.x, h = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvh = h / (nh / nkv);
    const int D = hd / 32;  // dims per lane (8 for hd=256)
    const float* q = Q + ((size_t)e * nh + h) * hd;
    float qr[16], acc[16];
    for (int d = 0; d < D; d++) {
        qr[d] = q[lane * D + d];
        acc[d] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    const int T = pos[e] + 1;
    const size_t base = (size_t)slot[e] * max_seq * nkv * hd;
    for (int t = warp; t < T; t += 8) {
        const __half* kr = Kc + base + ((size_t)t * nkv + kvh) * hd + lane * D;
        float s = 0.f;
        for (int d = 0; d < D; d++) s += qr[d] * __half2float(kr[d]);
        s = warp_sum(s) * scale;
        const float mn = fmaxf(m, s);
        const float c = __expf(m - mn), w = __expf(s - mn);
        const __half* vr = Vc + base + ((size_t)t * nkv + kvh) * hd + lane * D;
        for (int d = 0; d < D; d++) acc[d] = acc[d] * c + w * __half2float(vr[d]);
        l = l * c + w;
        m = mn;
    }
    __shared__ float sm[8], sl[8];
    __shared__ float sacc[8][512];
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
    for (int d = 0; d < D; d++) sacc[warp][lane * D + d] = acc[d];
    __syncthreads();
    float M = -INFINITY;
    for (int w = 0; w < 8; w++) M = fmaxf(M, sm[w]);
    float L = 0.f;
    for (int w = 0; w < 8; w++) L += sl[w] * (sm[w] == -INFINITY ? 0.f : __expf(sm[w] - M));
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float a = 0.f;
        for (int w = 0; w < 8; w++)
            if (sm[w] != -INFINITY) a += sacc[w][i] * __expf(sm[w] - M);
        const float g = Qf[(size_t)e * ldq + (size_t)h * 2 * hd + hd + i];
        O[((size_t)e * nh + h) * hd + i] = a / L * sigm(g);
    }
}

// ---- PLE

// Per entry: key_s = rmsnorm(KEY[e][s]) * nk_s; q_s = rmsnorm(RES[e][s]) * nq_s;
// score_s = <key_s, q_s>/sqrt(h); gate_s = sigmoid(sign(score)*sqrt(max(|score|,1e-6)));
// G[e][s][d] = VAL[e][d] * gate_s; NG = rmsnorm(G[e][s]) * nc_s.
// Block: 1024 threads, one entry; h = 2048.
extern "C" __global__ void ple_gate(const float* KEY, const float* RES, const float* VAL, const float* nk,
                                    const float* nq, const float* nc, float* G, float* NG, int h, int hc, float eps) {
    const int e = blockIdx.x;
    __shared__ float red[32];
    __shared__ float bc;
    auto block_sum = [&](float v) -> float {
        v = warp_sum(v);
        __syncthreads();
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
        __syncthreads();
        if (threadIdx.x < 32) {
            float x = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
            x = warp_sum(x);
            if (threadIdx.x == 0) bc = x;
        }
        __syncthreads();
        return bc;
    };
    const size_t eo = (size_t)e * h * hc;
    for (int s = 0; s < hc; s++) {
        const float* k = KEY + eo + (size_t)s * h;
        const float* r = RES + eo + (size_t)s * h;
        float kk = 0.f, rr = 0.f;
        for (int d = threadIdx.x; d < h; d += blockDim.x) {
            kk += k[d] * k[d];
            rr += r[d] * r[d];
        }
        const float ks = rsqrtf(block_sum(kk) / h + eps);
        const float rs = rsqrtf(block_sum(rr) / h + eps);
        float dt = 0.f;
        for (int d = threadIdx.x; d < h; d += blockDim.x)
            dt += (k[d] * ks * nk[s * h + d]) * (r[d] * rs * nq[s * h + d]);
        const float sc = block_sum(dt) * rsqrtf((float)h);
        const float sg = sc > 0.f ? 1.f : (sc < 0.f ? -1.f : 0.f);
        const float gt = sigm(sg * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
        float gg = 0.f;
        for (int d = threadIdx.x; d < h; d += blockDim.x) {
            const float v = VAL[(size_t)e * h + d] * gt;
            G[eo + (size_t)s * h + d] = v;
            gg += v * v;
        }
        const float gs = rsqrtf(block_sum(gg) / h + eps);
        for (int d = threadIdx.x; d < h; d += blockDim.x)
            NG[eo + (size_t)s * h + d] = G[eo + (size_t)s * h + d] * gs * nc[s * h + d];
    }
}

// Dilated causal depthwise conv over NG with per-slot history [hist][hcd]
// (oldest first); RES += G + silu(conv). Grid: (ceil(hcd/256), n_runs).
extern "C" __global__ void ple_conv(const float* NG, const float* G, float* RES, const int* runs, float* hist_all,
                                    int hcd, const float* cw, int K, int dil) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hcd) return;
    const int slot = runs[3 * blockIdx.y], a = runs[3 * blockIdx.y + 1], cnt = runs[3 * blockIdx.y + 2];
    const int hist = (K - 1) * dil;
    float* hb = hist_all + (size_t)slot * hist * hcd;
    float w[8];
    for (int i = 0; i < K; i++) w[i] = cw[ch * K + i];
    float hv[32];
    for (int i = 0; i < hist; i++) hv[i] = hb[(size_t)i * hcd + ch];
    for (int e = a; e < a + cnt; e++) {
        const float x = NG[(size_t)e * hcd + ch];
        float s = w[K - 1] * x;
        for (int k = 0; k < K - 1; k++) s += w[k] * hv[hist - (K - 1 - k) * dil];
        RES[(size_t)e * hcd + ch] += G[(size_t)e * hcd + ch] + siluf(s);
        for (int i = 0; i + 1 < hist; i++) hv[i] = hv[i + 1];
        if (hist > 0) hv[hist - 1] = x;
    }
    for (int i = 0; i < hist; i++) hb[(size_t)i * hcd + ch] = hv[i];
}

// copy rows: dst[i] = src[idx[i]] (row length h)
extern "C" __global__ void gather_rows_f32(const float* src, const int* idx, float* dst, int h) {
    const int r = blockIdx.x;
    for (int d = threadIdx.x; d < h; d += blockDim.x) dst[(size_t)r * h + d] = src[(size_t)idx[r] * h + d];
}

// ---- tensor-core tiled GEMM for prefill-sized n: a block dequantizes a
// 64-row x 128-k weight tile to f16 in shared memory (reusing the per-lane
// Deq structs, one warp per row), converts BN tokens of activations, and runs
// WMMA 16x16x16 with f32 accumulation. Dense: tokens blockIdx.y*BN + j.
// Grouped (xr != null): blockIdx.z picks weight wptr[g] and BN slots of
// xr/yr (-1 = empty) -- the prefill form of the grouped expert kernels.
#include <mma.h>
#define TBR 64
#define TKS 128
#define TLD (TKS + 8)
template <typename T, int BN>
__device__ void mmt_body(const uint8_t* __restrict__ W0, const uint64_t* wptr, const int* xr, const int* yr,
                         const float* __restrict__ X, int ldx, float* __restrict__ Y, int ldy, int k, int rows, int n,
                         int beta) {
    using namespace nvcuda;
    constexpr int WR = BN == 64 ? 2 : 4;   // warps along rows
    constexpr int FI = (TBR / WR) / 16;    // row fragments per warp
    constexpr int FJ = (BN / (4 / WR)) / 16;  // token fragments per warp
    __shared__ __align__(32) __half Ws[TBR * TLD];
    __shared__ __align__(32) __half Xs[BN * TLD];
    __shared__ __align__(32) float Cs[4][256];
    __shared__ int xi[BN], yi[BN];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * TBR;
    const int g = blockIdx.z;
    const uint8_t* W = xr ? (const uint8_t*)wptr[g] : W0;
    if (threadIdx.x < BN) {
        const int j = threadIdx.x;
        if (xr) {
            xi[j] = xr[g * BN + j];
            yi[j] = yr[g * BN + j];
        } else {
            const int t = blockIdx.y * BN + j;
            xi[j] = t < n ? t : -1;
            yi[j] = xi[j];
        }
    }
    __syncthreads();
    const int wr = warp % WR, wc = warp / WR;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FI][FJ];
#pragma unroll
    for (int i = 0; i < FI; i++)
#pragma unroll
        for (int j = 0; j < FJ; j++) wmma::fill_fragment(acc[i][j], 0.f);
    const size_t rb = (size_t)(k / 256) * T::BYTES;
    for (int kk = 0; kk < k; kk += TKS) {
        const int sb = kk / 256, hoff = kk % 256;
        for (int rr = 0; rr < TBR / 4; rr++) {
            const int lr = warp * (TBR / 4) + rr, row = r0 + lr;
            __half* dst = Ws + lr * TLD;
            if (row < rows) {
                float v[8];
                int idx[8];
                T::deq(W + (size_t)row * rb + (size_t)sb * T::BYTES, lane, v, idx);
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int e = idx[i] - hoff;
                    if ((unsigned)e < TKS) dst[e] = __float2half(v[i]);
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; q++) dst[lane * 4 + q] = __float2half(0.f);
            }
        }
        for (int s = threadIdx.x; s < BN * (TKS / 4); s += 128) {
            const int j = s / (TKS / 4), c = (s % (TKS / 4)) * 4;
            const int t = xi[j];
            float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t >= 0) f = *(const float4*)(X + (size_t)t * ldx + kk + c);
            __half2* d2 = (__half2*)(Xs + j * TLD + c);
            d2[0] = __floats2half2_rn(f.x, f.y);
            d2[1] = __floats2half2_rn(f.z, f.w);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < TKS; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[FI];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[FJ];
#pragma unroll
            for (int i = 0; i < FI; i++) wmma::load_matrix_sync(a[i], Ws + (wr * FI * 16 + i * 16) * TLD + ks, TLD);
#pragma unroll
            for (int j = 0; j < FJ; j++) wmma::load_matrix_sync(b[j], Xs + (wc * FJ * 16 + j * 16) * TLD + ks, TLD);
#pragma unroll
            for (int i = 0; i < FI; i++)
#pragma unroll
                for (int j = 0; j < FJ; j++) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < FI; i++)
#pragma unroll
        for (int j = 0; j < FJ; j++) {
            // Cs[c*16 + r] = C(row r, token c)
            wmma::store_matrix_sync(Cs[warp], acc[i][j], 16, wmma::mem_col_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int c = e / 16, r = e % 16;
                const int row = r0 + wr * FI * 16 + i * 16 + r;
                const int t = yi[wc * FJ * 16 + j * 16 + c];
                if (row < rows && t >= 0) {
                    float* p = Y + (size_t)t * ldy + row;
                    *p = beta ? *p + Cs[warp][e] : Cs[warp][e];
                }
            }
            __syncwarp();
        }
}
#define MMT_KERNEL(NAME, T, BN)                                                                                    \
    extern "C" __global__ void __launch_bounds__(128)                                                              \
        NAME(const uint8_t* W, const uint64_t* wptr, const int* xr, const int* yr, const float* X, int ldx, float* Y, \
             int ldy, int k, int rows, int n, int beta) {                                                          \
        mmt_body<T, BN>(W, wptr, xr, yr, X, ldx, Y, ldy, k, rows, n, beta);                                       \
    }
MMT_KERNEL(mmt_q4k, Q4K, 64)
MMT_KERNEL(mmt_q6k, Q6K, 64)
MMT_KERNEL(mmt_bf16, BF16, 64)
MMT_KERNEL(mmt_f32, F32, 64)
MMT_KERNEL(grpt_q4k, Q4K, 32)
MMT_KERNEL(grpt_q6k, Q6K, 32)

// ---- TurboQuant-style KV cache: random-sign Hadamard rotation, then a
// 4-bit Lloyd-Max codebook for N(0,1) with one least-squares scale per
// 256-wide head vector (128 B codes + f16 scale instead of 512 B).
__constant__ float TQ_L4[16] = {-2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3881f, -0.1284f,
                                0.1284f,  0.3881f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f};
__constant__ float TQ_T4[7] = {0.2582f, 0.5224f, 0.7996f, 1.0993f, 1.4371f, 1.8435f, 2.4008f};

// in-place normalised fast Walsh-Hadamard transform of buf[0..256) by 256 threads
__device__ void fwht256(float* buf) {
    const int i = threadIdx.x;
    for (int h = 1; h < 256; h <<= 1) {
        __syncthreads();
        if ((i & h) == 0) {
            const float a = buf[i], b = buf[i + h];
            buf[i] = a + b;
            buf[i + h] = a - b;
        }
    }
    __syncthreads();
    buf[i] *= 0.0625f;
    __syncthreads();
}

__device__ float block_sum256(float v, float* red) {
    v = warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
    for (int w = 0; w < 8; w++) t += red[w];
    return t;
}

// rotate x (thread i holds x_i) and quantize: writes 128 code bytes + scale
__device__ void tq_store(float x, const float* sg, float* buf, float* red, unsigned char* codes_sm,
                         unsigned char* dst, __half* dsc) {
    const int i = threadIdx.x;
    buf[i] = x * sg[i];
    fwht256(buf);
    const float y = buf[i];
    const float sig = sqrtf(block_sum256(y * y, red) / 256.f) + 1e-20f;
    const float u = fabsf(y) / sig;
    int c = 0;
#pragma unroll
    for (int k = 0; k < 7; k++) c += u > TQ_T4[k];
    const int idx = y < 0.f ? 7 - c : 8 + c;
    const float l = TQ_L4[idx];
    const float num = block_sum256(y * l, red), den = block_sum256(l * l, red);
    codes_sm[i] = (unsigned char)idx;
    __syncthreads();
    if (i < 128) dst[i] = codes_sm[2 * i] | (codes_sm[2 * i + 1] << 4);
    if (i == 0) *dsc = __float2half(den > 0.f ? num / den : 0.f);
}

// attn_prep with a TurboQuant cache: q is rotated too (q.k is preserved).
// Kq/Vq: [slot][max_seq][nkv][128] bytes, Ks/Vs: [slot][max_seq][nkv] f16.
extern "C" __global__ void attn_prep_tq(const float* Qf, int ldq, const float* Kx, const float* Vx, int ldkv,
                                        const int* slot, const int* pos, const float* qn, const float* kn,
                                        const float* inv_freq, int n_rot, int nh, int nkv, int hd, float eps,
                                        float* Q, unsigned char* Kq, __half* Ks, unsigned char* Vq, __half* Vs,
                                        int max_seq, const float* sg) {
    const int e = blockIdx.x, h = blockIdx.y, i = threadIdx.x;  // 256 threads (hd == 256)
    __shared__ float buf[256], red[8];
    __shared__ unsigned char cs[256];
    const int p = pos[e];
    auto norm_rope = [&](const float* src, const float* g) -> float {
        const float x = src[i];
        const float tot = block_sum256(x * x, red);
        buf[i] = x * rsqrtf(tot / hd + eps) * g[i];
        __syncthreads();
        float out = buf[i];
        const int half = n_rot / 2;
        if (i < n_rot) {
            const int fi = i < half ? i : i - half;
            float sn, cs2;
            __sincosf((float)p * inv_freq[fi], &sn, &cs2);
            out = i < half ? buf[i] * cs2 - buf[i + half] * sn : buf[i] * cs2 + buf[i - half] * sn;
        }
        __syncthreads();
        return out;
    };
    const float qv = norm_rope(Qf + (size_t)e * ldq + (size_t)h * 2 * hd, qn);
    buf[i] = qv * sg[i];
    fwht256(buf);
    Q[((size_t)e * nh + h) * hd + i] = buf[i];
    if (h < nkv) {
        const size_t rec = ((size_t)slot[e] * max_seq + p) * nkv + h;
        const float kv = norm_rope(Kx + (size_t)e * ldkv + h * hd, kn);
        tq_store(kv, sg, buf, red, cs, Kq + rec * 128, Ks + rec);
        __syncthreads();
        tq_store(Vx[(size_t)e * ldkv + h * hd + i], sg, buf, red, cs, Vq + rec * 128, Vs + rec);
    }
}

// O (rotated attention output, ungated) -> O = sign * H(O) * sigmoid(gate).
// Grid (n, nh), 256 threads.
extern "C" __global__ void attn_unrot(float* O, const float* Qf, int ldq, int nh, const float* sg) {
    const int e = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    __shared__ float buf[256];
    float* o = O + ((size_t)e * nh + h) * 256;
    buf[i] = o[i];
    fwht256(buf);
    o[i] = buf[i] * sg[i] * sigm(Qf[(size_t)e * ldq + (size_t)h * 512 + 256 + i]);
}

// ---- flash-attention prefill (mma.sync m16n8k16, f16 in / f32 accumulate)
// Block = 4 warps, 64 query rows packed as (token, head-in-GQA-group) so the
// 8 query heads that share a KV head reuse each K/V tile (8x less KV traffic).
// All entries of the launch belong to one slot with consecutive positions.
// Q:[n][nh][hd] f32 (normed+roped), Qf gate at Qf[e*ldq + h*2*hd + hd + i].
// Dynamic smem: Qs[64][hd+8] + Ks[32][hd+8] + Vt[hd][40] halves.
#define FA_BQ 64
#define FA_BK 32
// m16n8k16 as two m16n8k8 (the k8 shape is available from sm_75)
__device__ __forceinline__ void mma16816(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned*>(&h);
}
template <int HD>
__device__ void fa_body(const float* Q, const __half* Kc, const __half* Vc, const int* slot, const int* pos, int n,
                        int nh, int nkv, int max_seq, float scale, const float* Qf, int ldq, float* O, const int* tiles,
                        const int* L, int lmax, const int* C, const unsigned* BM, int W, const __half* Ksc,
                        const __half* Vsc) {
    extern __shared__ __align__(16) unsigned char fa_smem[];
    constexpr int HP = HD + 8, VP = FA_BK + 8, FNT = HD / 8;
    __half* Qs = (__half*)fa_smem;
    __half* Ks = Qs + FA_BQ * HP;
    __half* Vt = Ks + FA_BK * HP;
    __shared__ int kp[FA_BK];
    const int G = nh / nkv;
    // a tile is up to 64/G consecutive entries of one sequence: (first, count)
    const int kvh = blockIdx.y, tok0 = tiles[2 * blockIdx.x], tpb = tiles[2 * blockIdx.x + 1];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const float qs = scale * 1.4426950408889634f;  // exp2 domain
    for (int i = threadIdx.x; i < FA_BQ * HD / 4; i += blockDim.x) {
        const int r = i / (HD / 4), d = (i % (HD / 4)) * 4;
        const int tok = tok0 + r / G, h = kvh * G + r % G;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r / G < tpb && tok < n) v = *(const float4*)(Q + ((size_t)tok * nh + h) * HD + d);
        __half2* dst = (__half2*)(Qs + r * HP + d);
        dst[0] = __floats2half2_rn(v.x * qs, v.y * qs);
        dst[1] = __floats2half2_rn(v.z * qs, v.w * qs);
    }
    const bool sparse = L != nullptr;
    const int last = min(n, tok0 + tpb) - 1;
    const int ngr = sparse ? C[blockIdx.x] : 0;
    const int nkeys = sparse ? ngr * 4 : pos[last] + 1;
    const int* lst = sparse ? L + (size_t)blockIdx.x * lmax : nullptr;
    const size_t base = (size_t)slot[tok0] * max_seq * nkv * HD;
    const int r0 = 16 * warp + g, r1 = r0 + 8;
    const int tk0 = tok0 + r0 / G, tk1 = tok0 + r1 / G;
    const bool v0 = r0 / G < tpb && tk0 < n, v1 = r1 / G < tpb && tk1 < n;
    const int p0 = v0 ? pos[tk0] : -1, p1 = v1 ? pos[tk1] : -1;
    const unsigned* bm0 = sparse && v0 ? BM + (size_t)tk0 * W : nullptr;
    const unsigned* bm1 = sparse && v1 ? BM + (size_t)tk1 * W : nullptr;
    float o[FNT][4];
#pragma unroll
    for (int j = 0; j < FNT; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    for (int k0 = 0; k0 < nkeys; k0 += FA_BK) {
        __syncthreads();
        if (threadIdx.x < FA_BK) {
            const int j = threadIdx.x;
            int kpos = -1;
            if (sparse) {
                const int gi = (k0 + j) >> 2;
                if (gi < ngr) kpos = 4 * lst[gi] + (j & 3);
            } else if (k0 + j < nkeys) {
                kpos = k0 + j;
            }
            kp[j] = kpos;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < FA_BK * HD / 8; i += blockDim.x) {
            const int j = i / (HD / 8), d = (i % (HD / 8)) * 8;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            const int kpos = kp[j];
            if (kpos >= 0 && Ksc) {
                // 4-bit codes: 8 dims = 4 bytes; dequantize to f16
                const size_t rec = (size_t)slot[tok0] * max_seq * nkv + (size_t)kpos * nkv + kvh;
                const unsigned kc4 = *(const unsigned*)((const unsigned char*)Kc + rec * 128 + d / 2);
                const unsigned vc4 = *(const unsigned*)((const unsigned char*)Vc + rec * 128 + d / 2);
                const float ks = __half2float(Ksc[rec]), vs = __half2float(Vsc[rec]);
                __half2* kh = (__half2*)&kv;
                __half2* vh2 = (__half2*)&vv;
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const unsigned kb = (kc4 >> (8 * u)) & 255u, vb = (vc4 >> (8 * u)) & 255u;
                    kh[u] = __floats2half2_rn(TQ_L4[kb & 15] * ks, TQ_L4[kb >> 4] * ks);
                    vh2[u] = __floats2half2_rn(TQ_L4[vb & 15] * vs, TQ_L4[vb >> 4] * vs);
                }
            } else if (kpos >= 0) {
                const size_t off = base + ((size_t)kpos * nkv + kvh) * HD + d;
                kv = *(const uint4*)(Kc + off);
                vv = *(const uint4*)(Vc + off);
            }
            *(uint4*)(Ks + j * HP + d) = kv;
            const __half* vh = (const __half*)&vv;
#pragma unroll
            for (int u = 0; u < 8; u++) Vt[(d + u) * VP + j] = vh[u];
        }
        __syncthreads();
        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll 4
        for (int kk = 0; kk < HD / 16; kk++) {
            unsigned a[4];
            const __half* qa = Qs + (16 * warp + g) * HP + kk * 16 + t4 * 2;
            a[0] = *(const unsigned*)qa;
            a[1] = *(const unsigned*)(qa + 8 * HP);
            a[2] = *(const unsigned*)(qa + 8);
            a[3] = *(const unsigned*)(qa + 8 * HP + 8);
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const __half* kb = Ks + (nt * 8 + g) * HP + kk * 16 + t4 * 2;
                mma16816(s[nt], a, *(const unsigned*)kb, *(const unsigned*)(kb + 8));
            }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            // the pair (kl, kl+1) lies in one group of 4
            const int kl = nt * 8 + t4 * 2;
            const int ka = kp[kl], kb2 = kp[kl + 1];
            bool ok0a = ka >= 0 && ka <= p0, ok0b = kb2 >= 0 && kb2 <= p0;
            bool ok1a = ka >= 0 && ka <= p1, ok1b = kb2 >= 0 && kb2 <= p1;
            if (sparse && ka >= 0) {
                const int grp = ka >> 2;
                const bool in0 = bm0 && ((bm0[grp >> 5] >> (grp & 31)) & 1u);
                const bool in1 = bm1 && ((bm1[grp >> 5] >> (grp & 31)) & 1u);
                ok0a &= in0;
                ok0b &= in0;
                ok1a &= in1;
                ok1b &= in1;
            }
            if (!ok0a) s[nt][0] = -INFINITY;
            if (!ok0b) s[nt][1] = -INFINITY;
            if (!ok1a) s[nt][2] = -INFINITY;
            if (!ok1b) s[nt][3] = -INFINITY;
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        const float c0 = n0 == -INFINITY ? 1.f : exp2f(m0 - n0), c1 = n1 == -INFINITY ? 1.f : exp2f(m1 - n1);
        const float b0 = n0 == -INFINITY ? 0.f : n0, b1 = n1 == -INFINITY ? 0.f : n1;
        m0 = n0;
        m1 = n1;
        l0 *= c0;  // per-lane partial sums share the row's rescale factor
        l1 *= c1;
        unsigned pa[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            const float e0 = exp2f(s[nt][0] - b0), e1 = exp2f(s[nt][1] - b0);
            const float e2 = exp2f(s[nt][2] - b1), e3 = exp2f(s[nt][3] - b1);
            l0 += e0 + e1;
            l1 += e2 + e3;
            pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(e0, e1);
            pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(e2, e3);
        }
#pragma unroll
        for (int j = 0; j < FNT; j++) {
            o[j][0] *= c0;
            o[j][1] *= c0;
            o[j][2] *= c1;
            o[j][3] *= c1;
        }
#pragma unroll
        for (int j = 0; j < FNT; j++) {
#pragma unroll
            for (int ks = 0; ks < 2; ks++) {
                const __half* vb = Vt + (j * 8 + g) * VP + ks * 16 + t4 * 2;
                mma16816(o[j], pa[ks], *(const unsigned*)vb, *(const unsigned*)(vb + 8));
            }
        }
    }
    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
#pragma unroll
    for (int rr = 0; rr < 2; rr++) {
        const int r = rr ? r1 : r0, tok = tok0 + r / G, h = kvh * G + r % G;
        if (!(rr ? v1 : v0)) continue;
        const float inv = 1.f / (rr ? l1 : l0);
        const float* gp = Qf + (size_t)tok * ldq + (size_t)h * 2 * HD + HD;
        float* op = O + ((size_t)tok * nh + h) * HD;
#pragma unroll
        for (int j = 0; j < FNT; j++) {
            const int d = j * 8 + t4 * 2;
            // rotated (TurboQuant) cache: attn_unrot applies the gate later
            op[d] = o[j][rr * 2] * inv * (Ksc ? 1.f : sigm(gp[d]));
            op[d + 1] = o[j][rr * 2 + 1] * inv * (Ksc ? 1.f : sigm(gp[d + 1]));
        }
    }
}
extern "C" __global__ void __launch_bounds__(128) attn_fa256(const float* Q, const __half* Kc, const __half* Vc,
                                                             const int* slot, const int* pos, int n, int nh, int nkv,
                                                             int max_seq, float scale, const float* Qf, int ldq,
                                                             float* O, const int* tiles, const int* L, int lmax,
                                                             const int* C, const unsigned* BM, int W,
                                                             const __half* Ksc, const __half* Vsc) {
    fa_body<256>(Q, Kc, Vc, slot, pos, n, nh, nkv, max_seq, scale, Qf, ldq, O, tiles, L, lmax, C, BM, W, Ksc, Vsc);
}

// ---- QSA sparse attention (indexer over pools of 4 cells, top-k pools + tail)
// norm + partial NeoX rope of one 128-wide vector by a 128-thread block
__device__ float qsa_norm_rope(float x, const float* g, const float* inv_freq, int n_rot, int p, float eps,
                               float* buf, float* red) {
    const int i = threadIdx.x;
    float s = warp_sum(x * x);
    if ((i & 31) == 0) red[i >> 5] = s;
    __syncthreads();
    const float tot = red[0] + red[1] + red[2] + red[3];
    buf[i] = x * rsqrtf(tot / 128.f + eps) * g[i];
    __syncthreads();
    float out = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int fi = i < half ? i : i - half;
        float sn, cs;
        __sincosf((float)p * inv_freq[fi], &sn, &cs);
        out = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i] * cs + buf[i - half] * sn;
    }
    __syncthreads();
    return out;
}

// Per entry: QI[e][h] = rope(rmsnorm(QIraw[e][h]) * qn) for the 4 indexer heads,
// and, for each entry that completes a pool (pos%4==3), the pooled key
// rope(rmsnorm(mean of the 4 raw keys) * kn) at the pool's first position.
// Raw keys of earlier steps come from the per-slot ring [slot][4][128].
// Grid (n), block 128.
extern "C" __global__ void qsa_prep(const float* QIraw, const float* KR, const int* slot, const int* pos, int n_head_i,
                                    const float* qn, const float* kn, const float* inv_freq, int n_rot, float eps,
                                    const float* ring, float* QI, __half* pooled, int max_pool) {
    const int e = blockIdx.x, i = threadIdx.x;
    __shared__ float buf[128], red[4];
    const int p = pos[e];
    for (int h = 0; h < n_head_i; h++) {
        const float v = qsa_norm_rope(QIraw[((size_t)e * n_head_i + h) * 128 + i], qn, inv_freq, n_rot, p, eps, buf, red);
        QI[((size_t)e * n_head_i + h) * 128 + i] = v;
    }
    if ((p & 3) != 3) return;
    const int s = slot[e];
    float acc = 0.f;
    for (int m = 0; m < 4; m++) {
        const int q = p - m, ee = e - m;
        // in-step if that entry exists, is the same slot and holds position q
        if (ee >= 0 && slot[ee] == s && pos[ee] == q)
            acc += KR[(size_t)ee * 128 + i];
        else
            acc += ring[((size_t)s * 4 + (q & 3)) * 128 + i];
    }
    const float v = qsa_norm_rope(acc * 0.25f, kn, inv_freq, n_rot, p - 3, eps, buf, red);
    pooled[((size_t)s * max_pool + (p >> 2)) * 128 + i] = __float2half(v);
}

// Keep the raw indexer keys of each slot's last (up to 3 needed) positions.
// Grid (n), block 128; only entries among the last 4 of their slot's run write.
extern "C" __global__ void qsa_ring(const float* KR, const int* slot, const int* pos, int n, float* ring) {
    const int e = blockIdx.x, i = threadIdx.x;
    const int s = slot[e], p = pos[e];
    if (e + 4 < n && slot[e + 4] == s && pos[e + 4] == p + 4) return;  // a later entry owns this ring cell
    ring[((size_t)s * 4 + (p & 3)) * 128 + i] = KR[(size_t)e * 128 + i];
}

// S[e][g] = sum_h relu(QI[e][h] . pooled[slot][g]) / sqrt(128) for visible pools
// g < (pos+1)/4. Block 256 = 8 entries x 64 pools (2 entries per thread).
// Grid (ceil(n/8), ceil(max_vis/64)).
extern "C" __global__ void qsa_score(const float* QI, const __half* pooled, const int* slot, const int* pos, int n,
                                     int max_pool, float* S, int lds) {
    __shared__ float qs[8][4 * 128];
    __shared__ __half ks[64][130];
    const int e0 = blockIdx.x * 8, g0 = blockIdx.y * 64, t = threadIdx.x;
    const int s = slot[min(e0, n - 1)];
    for (int i = t; i < 8 * 512; i += 256) {
        const int ee = e0 + i / 512;
        qs[i / 512][i % 512] = ee < n ? QI[(size_t)ee * 512 + i % 512] : 0.f;
    }
    // the 8 entries of a block may span slots in mixed (decode) batches:
    // handle per-entry slots by loading keys of the first entry's slot and
    // falling back to direct reads for the others
    for (int i = t; i < 64 * 128; i += 256) {
        const int g = g0 + i / 128;
        ks[i / 128][i % 128] = g < max_pool ? pooled[((size_t)s * max_pool + g) * 128 + i % 128] : __float2half(0.f);
    }
    __syncthreads();
    const int j = t & 63, eb = (t >> 6) * 2, g = g0 + j;
    for (int u = 0; u < 2; u++) {
        const int ee = e0 + eb + u;
        if (ee >= n) continue;
        const int nv = (pos[ee] + 1) >> 2;
        if (g >= nv) continue;
        const __half* kr = slot[ee] == s ? &ks[j][0] : pooled + ((size_t)slot[ee] * max_pool + g) * 128;
        float tot = 0.f;
        for (int h = 0; h < 4; h++) {
            float d = 0.f;
            const float* q = &qs[eb + u][h * 128];
#pragma unroll 8
            for (int k = 0; k < 128; k++) d += q[k] * __half2float(kr[k]);
            tot += fmaxf(d, 0.f);
        }
        S[(size_t)ee * lds + g] = tot * 0.08838834764831845f;
    }
}

// Per entry: bitmap BM[e][W] of key groups to attend: the top `topk` visible
// pools by score (all of them when there are at most topk) plus the entry's
// own incomplete group. Radix select on the (non-negative) float bits.
// Grid (n), block 256.
extern "C" __global__ void qsa_topk(const float* S, int lds, const int* pos, int topk, unsigned* BM, int W) {
    const int e = blockIdx.x, t = threadIdx.x;
    const int p = pos[e], nv = (p + 1) >> 2;
    unsigned* bm = BM + (size_t)e * W;
    const int own = p >> 2;  // incomplete when p%4 != 3
    for (int w = t; w < W; w += 256) bm[w] = 0u;
    __syncthreads();
    const float* s = S + (size_t)e * lds;
    if (nv <= topk) {
        for (int w = t; w < W; w += 256) {
            const int lo = w * 32;
            unsigned m = 0u;
            if (lo + 32 <= nv) m = 0xffffffffu;
            else if (lo < nv) m = (1u << (nv - lo)) - 1u;
            bm[w] = m;
        }
    } else {
        __shared__ unsigned hist[256];
        __shared__ unsigned prefix, want, cnt_gt;
        if (t == 0) {
            prefix = 0u;
            want = topk;
        }
        __syncthreads();
        // find the topk-th largest key bit pattern, 8 bits at a time
        for (int shift = 24; shift >= 0; shift -= 8) {
            hist[t] = 0u;
            __syncthreads();
            const unsigned hmask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            for (int g = t; g < nv; g += 256) {
                const unsigned u = __float_as_uint(s[g]);
                if ((u & hmask) == (prefix & hmask)) atomicAdd(&hist[(u >> shift) & 255], 1u);
            }
            __syncthreads();
            if (t == 0) {
                unsigned acc = 0;
                int b = 255;
                for (; b > 0; b--) {
                    if (acc + hist[b] >= want) break;
                    acc += hist[b];
                }
                prefix |= (unsigned)b << shift;
                want -= acc;
            }
            __syncthreads();
        }
        // prefix = threshold pattern; take all above, then `want` ties
        if (t == 0) cnt_gt = 0u;
        __syncthreads();
        const unsigned thr = prefix;
        for (int g = t; g < nv; g += 256) {
            const unsigned u = __float_as_uint(s[g]);
            bool take = u > thr;
            if (u == thr) take = atomicAdd(&cnt_gt, 1u) < want;
            if (take) atomicOr(&bm[g >> 5], 1u << (g & 31));
        }
    }
    __syncthreads();
    if (t == 0 && (p & 3) != 3) atomicOr(&bm[own >> 5], 1u << (own & 31));
}

// Per attention tile (consecutive entries of one sequence): sorted union of their key
// groups -> L[tile][...] and C[tile]. Grid (n_tiles), block 256.
extern "C" __global__ void qsa_union(const unsigned* BM, int W, const int* tiles, int* L, int lmax, int* C) {
    const int tile = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int e0 = tiles[2 * tile], e1 = e0 + tiles[2 * tile + 1];
    __shared__ int base, wc[8];
    if (t == 0) base = 0;
    __syncthreads();
    int* l = L + (size_t)tile * lmax;
    for (int w0 = 0; w0 < W; w0 += 256) {
        const int w = w0 + t;
        unsigned m = 0u;
        if (w < W)
            for (int e = e0; e < e1; e++) m |= BM[(size_t)e * W + w];
        // exclusive prefix of popcounts across the block
        const int c = __popc(m);
        int x = c;
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffff, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31) wc[warp] = x;
        __syncthreads();
        int off = base;
        for (int i = 0; i < warp; i++) off += wc[i];
        off += x - c;
        while (m) {
            const int b = __ffs(m) - 1;
            m &= m - 1;
            l[off++] = w * 32 + b;
        }
        __syncthreads();
        if (t == 255) base = off;
        __syncthreads();
    }
    if (t == 0) C[tile] = base;
}
