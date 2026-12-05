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
