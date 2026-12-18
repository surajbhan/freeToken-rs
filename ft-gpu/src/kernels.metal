// ft-gpu Metal kernels: the Metal port of kernels.cu (same kernel names and
// argument order; arguments arrive as one C struct in buffer 0, pointers are
// raw GPU addresses). Generic quantized matmul (q4_K / q6_K / bf16 / f32
// weights x f32 activations), expert groups, and the Qwen4 block ops
// (hyper-connections, gated DeltaNet, gated attention + TurboQuant KV, QSA
// sparse attention, PLE).
//
// Conventions: activations are row-major f32 [n][ld]; a weight is `rows`
// rows of `k` elements in GGUF block layout; Y[t][r] = sum_c W[r][c] X[t][c].

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define NT 8  // tokens accumulated in registers per simdgroup
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
#define SYNC_ALL threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)
#define TG_ARGS                                                                                \
    uint3 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],      \
        uint3 bdim3 [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],      \
        uint sg [[simdgroup_index_in_threadgroup]], uint3 ngrid [[threadgroups_per_grid]]

#define bdim (bdim3.x)
// a lane's two elements of an 8x8 simdgroup matrix (MLX's frag access)
#define FRAG(T, mat) (reinterpret_cast<thread vec<T, 2>&>((mat).thread_elements()))
// column loop of a per-row kernel whose columns may be split over grid y
#define COLS(i, n) for (int i = int(bid.y * bdim + tid); i < (n); i += int(bdim * ngrid.y))
typedef device const uchar* wptr_t;

inline float h2f(ushort h) { return float(as_type<half>(h)); }
inline float bf2f(ushort b) { return as_type<float>(uint(b) << 16); }
inline float sigm(float x) { return 1.f / (1.f + exp(-x)); }
inline float siluf(float x) { return x / (1.f + exp(-x)); }

// ---- copies (ordered uploads / downloads through the staging arena)
struct CopyArgs {
    device uint* dst;
    device const uint* src;
    int words;
};
kernel void copy_u32(constant CopyArgs& a [[buffer(0)]], TG_ARGS) {
    const int base = int(bid.x) * 256 * 16;
    for (int i = 0; i < 16; i++) {
        const int w = base + i * 256 + int(tid);
        if (w < a.words) a.dst[w] = a.src[w];
    }
}

// ---- per-lane dequantization: each lane owns 8 elements of a 256-element
// super-block; idx[i] gives their positions so activations can be fetched.

inline void scale_min_k4(int j, wptr_t q, thread int& s, thread int& m) {
    if (j < 4) {
        s = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        s = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// q4_K: 144 B = d(f16) dmin(f16) scales[12] qs[128]
struct Q4K {
    static constant constexpr int BYTES = 144;
    static void deq(wptr_t b, int lane, thread float* v, thread int* idx) {
        const float d = h2f(*(device const ushort*)b), dmin = h2f(*(device const ushort*)(b + 2));
        wptr_t sc = b + 4;
        wptr_t qs = b + 16;
        for (int j = 0; j < 4; j++) {
            int s1, m1, s2, m2;
            scale_min_k4(2 * j, sc, s1, m1);
            scale_min_k4(2 * j + 1, sc, s2, m2);
            const uchar q = qs[j * 32 + lane];
            v[2 * j] = d * s1 * (q & 0xF) - dmin * m1;
            v[2 * j + 1] = d * s2 * (q >> 4) - dmin * m2;
            idx[2 * j] = j * 64 + lane;
            idx[2 * j + 1] = j * 64 + 32 + lane;
        }
    }
};

// q6_K: 210 B = ql[128] qh[64] scales[16](i8) d(f16)
struct Q6K {
    static constant constexpr int BYTES = 210;
    static void deq(wptr_t b, int lane, thread float* v, thread int* idx) {
        const float d = h2f(*(device const ushort*)(b + 208));
        device const char* sc = (device const char*)(b + 192);
        for (int h = 0; h < 2; h++) {
            wptr_t ql = b + h * 64;
            wptr_t qh = b + 128 + h * 32;
            const int is = lane / 16;
            const uchar l0 = ql[lane], l1 = ql[lane + 32], hh = qh[lane];
            const int q1 = int((l0 & 0xF) | ((hh & 3) << 4)) - 32;
            const int q2 = int((l1 & 0xF) | (((hh >> 2) & 3) << 4)) - 32;
            const int q3 = int((l0 >> 4) | (((hh >> 4) & 3) << 4)) - 32;
            const int q4 = int((l1 >> 4) | (((hh >> 6) & 3) << 4)) - 32;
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
    static constant constexpr int BYTES = 512;
    static void deq(wptr_t b, int lane, thread float* v, thread int* idx) {
        const uint4 u = *(device const uint4*)(b + lane * 16);
        const uint w[4] = {u.x, u.y, u.z, u.w};
        for (int i = 0; i < 4; i++) {
            v[2 * i] = as_type<float>(w[i] << 16);
            v[2 * i + 1] = as_type<float>(w[i] & 0xffff0000u);
        }
        for (int i = 0; i < 8; i++) idx[i] = lane * 8 + i;
    }
};
struct F32 {
    static constant constexpr int BYTES = 1024;
    static void deq(wptr_t b, int lane, thread float* v, thread int* idx) {
        const float4 a = *(device const float4*)(b + lane * 32);
        const float4 c = *(device const float4*)(b + lane * 32 + 16);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = c.x; v[5] = c.y; v[6] = c.z; v[7] = c.w;
        for (int i = 0; i < 8; i++) idx[i] = lane * 8 + i;
    }
};

struct MmArgs {
    wptr_t W;
    device const float* X;
    int ldx;
    device float* Y;
    int ldy, k, rows, n, beta;
};

// One simdgroup per output row, NT tokens per pass. Grid: (ceil(rows/4), ceil(n/NT)).
template <typename T>
void mm_body(constant MmArgs& a, uint3 bid, uint lane, uint sg) {
    const int row = int(bid.x) * 4 + int(sg);
    if (row >= a.rows) return;
    const int t0 = int(bid.y) * NT;
    const int nt = min(NT, a.n - t0);
    if (nt <= 0) return;
    const int nsb = a.k / 256;
    wptr_t wr = a.W + (ulong)row * nsb * T::BYTES;
    float acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = 0.f;
    for (int sb = 0; sb < nsb; sb++) {
        float v[8];
        int idx[8];
        T::deq(wr + (ulong)sb * T::BYTES, int(lane), v, idx);
        device const float* xb = a.X + (ulong)t0 * a.ldx + sb * 256;
        for (int t = 0; t < NT; t++) {
            if (t < nt) {
                device const float* xt = xb + (ulong)t * a.ldx;
                float s = 0.f;
                for (int i = 0; i < 8; i++) s += v[i] * xt[idx[i]];
                acc[t] += s;
            }
        }
    }
    for (int t = 0; t < NT; t++) {
        if (t < nt) {
            const float s = simd_sum(acc[t]);
            if (lane == 0) {
                device float* y = a.Y + (ulong)(t0 + t) * a.ldy + row;
                *y = a.beta ? *y + s : s;
            }
        }
    }
}
#define MM_KERNEL(NAME, T) \
    kernel void NAME(constant MmArgs& a [[buffer(0)]], TG_ARGS) { mm_body<T>(a, bid, lane, sg); }
MM_KERNEL(mm_q4k, Q4K)
MM_KERNEL(mm_q6k, Q6K)
MM_KERNEL(mm_bf16, BF16)
MM_KERNEL(mm_f32, F32)

// Few rows, long k: one row per threadgroup, the 4 simdgroups split the
// super-blocks. Grid: (rows, ceil(n/NT)).
template <typename T>
void mm_kw_body(constant MmArgs& a, uint3 bid, uint tid, uint lane, uint sg, threadgroup float (*red)[NT]) {
    const int row = int(bid.x);
    const int t0 = int(bid.y) * NT;
    const int nt = min(NT, a.n - t0);
    const int nsb = a.k / 256;
    wptr_t wr = a.W + (ulong)row * nsb * T::BYTES;
    float acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = 0.f;
    for (int sb = int(sg); sb < nsb; sb += 4) {
        float v[8];
        int idx[8];
        T::deq(wr + (ulong)sb * T::BYTES, int(lane), v, idx);
        device const float* xb = a.X + (ulong)t0 * a.ldx + sb * 256;
        for (int t = 0; t < NT; t++) {
            if (t < nt) {
                device const float* xt = xb + (ulong)t * a.ldx;
                float s = 0.f;
                for (int i = 0; i < 8; i++) s += v[i] * xt[idx[i]];
                acc[t] += s;
            }
        }
    }
    for (int t = 0; t < NT; t++) {
        const float s = simd_sum(acc[t]);
        if (lane == 0) red[sg][t] = s;
    }
    SYNC;
    if (int(tid) < nt) {
        const int t = int(tid);
        const float s = red[0][t] + red[1][t] + red[2][t] + red[3][t];
        device float* y = a.Y + (ulong)(t0 + t) * a.ldy + row;
        *y = a.beta ? *y + s : s;
    }
}
#define MMKW_KERNEL(NAME, T)                                          \
    kernel void NAME(constant MmArgs& a [[buffer(0)]], TG_ARGS) {     \
        threadgroup float red[4][NT];                                 \
        mm_kw_body<T>(a, bid, tid, lane, sg, red);                    \
    }
MMKW_KERNEL(mmkw_q4k, Q4K)
MMKW_KERNEL(mmkw_q6k, Q6K)
MMKW_KERNEL(mmkw_bf16, BF16)
MMKW_KERNEL(mmkw_f32, F32)

// Expert groups: group g = one expert (weight block wptr[g]) and up to S
// slots: activation rows xr[g*S+t], output rows yr[g*S+t] (-1 = pad). Each
// weight super-block is dequantized once for all the group's slots.
// Grid: (ceil(rows/4), n_groups), 128 threads.
struct WPtr {
    wptr_t p;
};
struct GrpArgs {
    device const WPtr* wptr;
    device const int* xr;
    device const int* yr;
    device const float* X;
    int ldx;
    device float* Y;
    int ldy, k, rows;
    device const int* ng;  // optional: number of live groups (GPU routing)
    // optional second matrix over the same groups (grid z = 1): gate + up
    device const WPtr* wptr2;
    device float* Y2;
};
template <typename T, int S>
void grp_body(constant GrpArgs& a, uint3 bid, uint lane, uint sg) {
    const int g = int(bid.y);
    const int row = int(bid.x) * 4 + int(sg);
    if (row >= a.rows || (a.ng && g >= *a.ng)) return;
    const int nsb = a.k / 256;
    wptr_t wr = a.wptr[g].p + (ulong)row * nsb * T::BYTES;
    int xs[S];
    int nt = 0;
    for (int t = 0; t < S; t++) {
        xs[t] = a.xr[g * S + t];
        if (xs[t] >= 0) nt = t + 1;
    }
    float acc[S];
    for (int t = 0; t < S; t++) acc[t] = 0.f;
    for (int sb = 0; sb < nsb; sb++) {
        float v[8];
        int idx[8];
        T::deq(wr + (ulong)sb * T::BYTES, int(lane), v, idx);
        for (int t = 0; t < S; t++) {
            if (t < nt) {
                device const float* xt = a.X + (ulong)xs[t] * a.ldx + sb * 256;
                float s = 0.f;
                for (int i = 0; i < 8; i++) s += v[i] * xt[idx[i]];
                acc[t] += s;
            }
        }
    }
    for (int t = 0; t < S; t++) {
        if (t < nt) {
            const float s = simd_sum(acc[t]);
            if (lane == 0) a.Y[(ulong)a.yr[g * S + t] * a.ldy + row] = s;
        }
    }
}
#define GRP_KERNEL(NAME, T, S) \
    kernel void NAME(constant GrpArgs& a [[buffer(0)]], TG_ARGS) { grp_body<T, S>(a, bid, lane, sg); }
GRP_KERNEL(grp8_q4k, Q4K, 8)
GRP_KERNEL(grp8_q6k, Q6K, 8)
GRP_KERNEL(grp32_q4k, Q4K, 32)
GRP_KERNEL(grp32_q6k, Q6K, 32)

// ---- fast GEMV for quantized weights (decode-sized n): a simdgroup owns
// MV_R consecutive rows; lane = (superblock slot ix = lane/8, part p =
// lane%8) reads 16 contiguous weight bytes (32 values) per superblock and
// the matching activations once for all its rows. The q4_K min term uses
// the activation sums, so no dequantized weight is materialised.
#define MV_R 4
#define MV_NSG 2

inline int mv_groups(int k) {
    const int nsb = k / 256;
    return nsb >= 4 ? 1 : 4 / nsb;
}

// rows / tokens of a GEMV pass: dense (X row t0+t -> Y row t0+t) or grouped
// (X row xs[t] -> Y row ys[t])
struct MvIO {
    int xs[NT];
    int ys[NT];
    int nt;
};

inline void mv_q4k_core(wptr_t W, int k, int rows, int row0_, device const float* X, int ldx, thread const MvIO& io,
                        device float* Y, int ldy, int beta, uint lane) {
    // short rows (k < 1024): the lane slots without a super-block of their
    // own take the next MV_R rows (G row groups per simdgroup)
    const int G = mv_groups(k);
    const int nsb = k / 256, rb = nsb * 144;
    const int ix = int(lane) >> 3, pp = int(lane) & 7, j = pp >> 1, hf = pp & 1;
    const int row0 = row0_ + (G > 1 ? (ix / nsb) * MV_R : 0);
    float acc[MV_R][NT];
    for (int r = 0; r < MV_R; r++)
        for (int t = 0; t < NT; t++) acc[r][t] = 0.f;
    for (int sb = G > 1 ? ix % nsb : ix; sb < nsb; sb += G > 1 ? nsb : 4) {
        uint4 w[MV_R];
        float d1[MV_R], d2[MV_R], m1[MV_R], m2[MV_R];
        for (int r = 0; r < MV_R; r++) {
            if (row0 + r < rows) {
                wptr_t b = W + (ulong)(row0 + r) * rb + sb * 144;
                w[r] = *(device const uint4*)(b + 16 + j * 32 + hf * 16);
                const float d = h2f(*(device const ushort*)b), dmin = h2f(*(device const ushort*)(b + 2));
                int s1, n1, s2, n2;
                scale_min_k4(2 * j, b + 4, s1, n1);
                scale_min_k4(2 * j + 1, b + 4, s2, n2);
                d1[r] = d * s1;
                d2[r] = d * s2;
                m1[r] = dmin * n1;
                m2[r] = dmin * n2;
            } else {
                w[r] = uint4(0);
                d1[r] = d2[r] = m1[r] = m2[r] = 0.f;
            }
        }
        const int xo = sb * 256 + j * 64 + hf * 16;
        for (int t = 0; t < NT; t++) {
            if (t >= io.nt) break;
            device const float4* xl = (device const float4*)(X + (ulong)io.xs[t] * ldx + xo);
            const float4 a0 = xl[0], a1 = xl[1], a2 = xl[2], a3 = xl[3];
            const float4 b0 = xl[8], b1 = xl[9], b2 = xl[10], b3 = xl[11];
            const float sl = dot(a0 + a1 + a2 + a3, float4(1.f));
            const float sh = dot(b0 + b1 + b2 + b3, float4(1.f));
            for (int r = 0; r < MV_R; r++) {
                const uint4 q = w[r];
#define LO4(u) float4(float((u) & 15u), float(((u) >> 8) & 15u), float(((u) >> 16) & 15u), float(((u) >> 24) & 15u))
#define HI4(u) float4(float(((u) >> 4) & 15u), float(((u) >> 12) & 15u), float(((u) >> 20) & 15u), float((u) >> 28))
                const float dl = dot(LO4(q.x), a0) + dot(LO4(q.y), a1) + dot(LO4(q.z), a2) + dot(LO4(q.w), a3);
                const float dh = dot(HI4(q.x), b0) + dot(HI4(q.y), b1) + dot(HI4(q.z), b2) + dot(HI4(q.w), b3);
                acc[r][t] += d1[r] * dl + d2[r] * dh - m1[r] * sl - m2[r] * sh;
            }
        }
    }
    for (int r = 0; r < MV_R; r++) {
        for (int t = 0; t < NT; t++) {
            if (t >= io.nt) break;
            float v;
            if (G == 1) {
                v = simd_sum(acc[r][t]);
            } else {
                v = acc[r][t];
                for (ushort o = ushort(16 / G); o > 0; o >>= 1) v += simd_shuffle_xor(v, o);
            }
            if ((int(lane) & (32 / G - 1)) == 0 && row0 + r < rows) {
                device float* y = Y + (ulong)io.ys[t] * ldy + row0 + r;
                *y = beta ? *y + v : v;
            }
        }
    }
}

// q6_K: part p = (h = p/4, qt = p%4) covers positions h*128 + m*32 + qt*8 +
// 0..7 for m = 0..3 (ql bytes at h*64+qt*8 and +32, qh at 128+h*32+qt*8).
inline uint ld_u32_2(wptr_t p) {  // 2-byte aligned 32-bit load
    device const ushort* h = (device const ushort*)p;
    return uint(h[0]) | (uint(h[1]) << 16);
}
inline void mv_q6k_core(wptr_t W, int k, int rows, int row0_, device const float* X, int ldx, thread const MvIO& io,
                        device float* Y, int ldy, int beta, uint lane) {
    // short rows (k < 1024): the lane slots without a super-block of their
    // own take the next MV_R rows (G row groups per simdgroup)
    const int G = mv_groups(k);
    const int nsb = k / 256, rb = nsb * 210;
    const int ix = int(lane) >> 3, pp = int(lane) & 7, h = pp >> 2, qt = pp & 3;
    const int row0 = row0_ + (G > 1 ? (ix / nsb) * MV_R : 0);
    float acc[MV_R][NT];
    for (int r = 0; r < MV_R; r++)
        for (int t = 0; t < NT; t++) acc[r][t] = 0.f;
    for (int sb = G > 1 ? ix % nsb : ix; sb < nsb; sb += G > 1 ? nsb : 4) {
        uint l0[MV_R][2], l1[MV_R][2], hh[MV_R][2];
        float sc[MV_R][4];
        for (int r = 0; r < MV_R; r++) {
            if (row0 + r < rows) {
                wptr_t b = W + (ulong)(row0 + r) * rb + sb * 210;
                wptr_t ql = b + h * 64 + qt * 8;
                wptr_t qh = b + 128 + h * 32 + qt * 8;
                l0[r][0] = ld_u32_2(ql);
                l0[r][1] = ld_u32_2(ql + 4);
                l1[r][0] = ld_u32_2(ql + 32);
                l1[r][1] = ld_u32_2(ql + 36);
                hh[r][0] = ld_u32_2(qh);
                hh[r][1] = ld_u32_2(qh + 4);
                const float d = h2f(*(device const ushort*)(b + 208));
                device const char* scp = (device const char*)(b + 192) + h * 8 + (qt >> 1);
                for (int m = 0; m < 4; m++) sc[r][m] = d * float(scp[2 * m]);
            } else {
                for (int i = 0; i < 2; i++) l0[r][i] = l1[r][i] = hh[r][i] = 0u;
                for (int m = 0; m < 4; m++) sc[r][m] = 0.f;
            }
        }
        const int xo = sb * 256 + h * 128 + qt * 8;
        for (int t = 0; t < NT; t++) {
            if (t >= io.nt) break;
            device const float* xt = X + (ulong)io.xs[t] * ldx + xo;
            float4 xa[4], xb[4];
            for (int m = 0; m < 4; m++) {
                xa[m] = *(device const float4*)(xt + m * 32);
                xb[m] = *(device const float4*)(xt + m * 32 + 4);
            }
            for (int r = 0; r < MV_R; r++) {
                float tot = 0.f;
                for (int m = 0; m < 4; m++) {
                    float part = 0.f;
                    for (int i = 0; i < 2; i++) {
                        const uint src = (m & 1) ? l1[r][i] : l0[r][i];
                        const uint lo = (m & 2) ? ((src >> 4) & 0x0F0F0F0Fu) : (src & 0x0F0F0F0Fu);
                        const uint v = lo | (((hh[r][i] >> (2 * m)) & 0x03030303u) << 4);
                        const float4 q = float4(float(v & 255u), float((v >> 8) & 255u), float((v >> 16) & 255u), float(v >> 24)) - 32.f;
                        part += dot(q, i ? xb[m] : xa[m]);
                    }
                    tot += sc[r][m] * part;
                }
                acc[r][t] += tot;
            }
        }
    }
    for (int r = 0; r < MV_R; r++) {
        for (int t = 0; t < NT; t++) {
            if (t >= io.nt) break;
            float v;
            if (G == 1) {
                v = simd_sum(acc[r][t]);
            } else {
                v = acc[r][t];
                for (ushort o = ushort(16 / G); o > 0; o >>= 1) v += simd_shuffle_xor(v, o);
            }
            if ((int(lane) & (32 / G - 1)) == 0 && row0 + r < rows) {
                device float* y = Y + (ulong)io.ys[t] * ldy + row0 + r;
                *y = beta ? *y + v : v;
            }
        }
    }
}

// dense: grid (ceil(rows / (MV_R*MV_NSG)), ceil(n/NT)), 32*MV_NSG threads
#define MV_KERNEL(NAME, CORE)                                                                     \
    kernel void NAME(constant MmArgs& a [[buffer(0)]], TG_ARGS) {                                 \
        MvIO io;                                                                                  \
        const int t0 = int(bid.y) * NT;                                                           \
        io.nt = min(NT, a.n - t0);                                                                \
        for (int t = 0; t < NT; t++) io.xs[t] = io.ys[t] = t0 + t;                                \
        const int row0 = (int(bid.x) * MV_NSG + int(sg)) * MV_R * mv_groups(a.k);                 \
        if (row0 >= a.rows || io.nt <= 0) return;                                                 \
        CORE(a.W, a.k, a.rows, row0, a.X, a.ldx, io, a.Y, a.ldy, a.beta, lane);                   \
    }
MV_KERNEL(mv_q4k, mv_q4k_core)
MV_KERNEL(mv_q6k, mv_q6k_core)

// expert groups of NT slots: grid (ceil(rows / (MV_R*MV_NSG)), n_groups)
#define GRPV_KERNEL(NAME, CORE)                                                                   \
    kernel void NAME(constant GrpArgs& a [[buffer(0)]], TG_ARGS) {                                \
        const int g = int(bid.y);                                                                 \
        if (a.ng && g >= *a.ng) return;                                                           \
        MvIO io;                                                                                  \
        io.nt = 0;                                                                                \
        for (int t = 0; t < NT; t++) {                                                            \
            io.xs[t] = a.xr[g * NT + t];                                                          \
            io.ys[t] = a.yr[g * NT + t];                                                          \
            if (io.xs[t] >= 0) io.nt = t + 1;                                                     \
        }                                                                                         \
        const int row0 = (int(bid.x) * MV_NSG + int(sg)) * MV_R * mv_groups(a.k);                 \
        if (row0 >= a.rows || io.nt == 0) return;                                                 \
        const bool z = bid.z == 1;                                                                \
        CORE((z ? a.wptr2 : a.wptr)[g].p, a.k, a.rows, row0, a.X, a.ldx, io, z ? a.Y2 : a.Y, a.ldy, 0, lane); \
    }
GRPV_KERNEL(grpv_q4k, mv_q4k_core)
GRPV_KERNEL(grpv_q6k, mv_q6k_core)

// float weights (bf16 / f32): lane owns 8 consecutive values of each
// 256-wide chunk, a simdgroup MV_R rows. KS = 1: the threadgroup's MV_NSG
// simdgroups take separate row blocks; KS = 4: its 4 simdgroups split the
// chunks of the same MV_R rows (few-row, long-k matrices) and reduce.
template <bool BF, int KS, int R>
void mvf_body(wptr_t W, int k, int rows, int row0, device const float* X, int ldx, thread const MvIO& io,
              device float* Y, int ldy, int beta, uint lane, uint sg, threadgroup float* red) {
    const int nch = k / 256;
    const ulong rb = BF ? (ulong)k * 2 : (ulong)k * 4;
    float acc[R][NT];
    for (int r = 0; r < R; r++)
        for (int t = 0; t < NT; t++) acc[r][t] = 0.f;
    for (int c = KS > 1 ? int(sg) : 0; c < nch; c += KS) {
        float4 w0[R], w1[R];
        for (int r = 0; r < R; r++) {
            if (row0 + r < rows) {
                if (BF) {
                    const uint4 u = *(device const uint4*)(W + (ulong)(row0 + r) * rb + c * 512 + lane * 16);
                    w0[r] = float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xffff0000u), as_type<float>(u.y << 16), as_type<float>(u.y & 0xffff0000u));
                    w1[r] = float4(as_type<float>(u.z << 16), as_type<float>(u.z & 0xffff0000u), as_type<float>(u.w << 16), as_type<float>(u.w & 0xffff0000u));
                } else {
                    device const float4* q = (device const float4*)(W + (ulong)(row0 + r) * rb + c * 1024 + lane * 32);
                    w0[r] = q[0];
                    w1[r] = q[1];
                }
            } else {
                w0[r] = w1[r] = float4(0.f);
            }
        }
        for (int t = 0; t < NT; t++) {
            if (t >= io.nt) break;
            device const float4* xp = (device const float4*)(X + (ulong)io.xs[t] * ldx + c * 256 + lane * 8);
            const float4 x0 = xp[0], x1 = xp[1];
            for (int r = 0; r < R; r++) acc[r][t] += dot(w0[r], x0) + dot(w1[r], x1);
        }
    }
    for (int r = 0; r < R; r++) {
        for (int t = 0; t < NT; t++) {
            if (t >= io.nt) break;
            const float v = simd_sum(acc[r][t]);
            if (KS > 1) {
                if (lane == 0) red[sg * (R * NT) + r * NT + t] = v;
            } else if (lane == 0 && row0 + r < rows) {
                device float* y = Y + (ulong)io.ys[t] * ldy + row0 + r;
                *y = beta ? *y + v : v;
            }
        }
    }
    if (KS > 1) {
        SYNC;
        if (sg == 0 && int(lane) < R * NT) {
            const int r = int(lane) / NT, t = int(lane) % NT;
            if (t < io.nt && row0 + r < rows) {
                float v = 0.f;
                for (int w = 0; w < KS; w++) v += red[w * (R * NT) + r * NT + t];
                device float* y = Y + (ulong)io.ys[t] * ldy + row0 + r;
                *y = beta ? *y + v : v;
            }
        }
    }
}
// KS = 1: grid (ceil(rows / (R*MV_NSG)), ceil(n/NT)), 32*MV_NSG threads
// KS = 4: grid (ceil(rows / R), ceil(n/NT)), 128 threads
#define MVF_KERNEL(NAME, BF, KS)                                                                      \
    kernel void NAME(constant MmArgs& a [[buffer(0)]], TG_ARGS) {                                     \
        threadgroup float red[4 * 4 * NT];                                                         \
        MvIO io;                                                                                      \
        const int t0 = int(bid.y) * NT;                                                               \
        io.nt = min(NT, a.n - t0);                                                                    \
        for (int t = 0; t < NT; t++) io.xs[t] = io.ys[t] = t0 + t;                                    \
        const int row0 = KS > 1 ? int(bid.x) * 4 : (int(bid.x) * MV_NSG + int(sg)) * MV_R;         \
        if (row0 >= a.rows || io.nt <= 0) return;                                                     \
        mvf_body<BF, KS, (KS > 1 ? 4 : MV_R)>(a.W, a.k, a.rows, row0, a.X, a.ldx, io, a.Y, a.ldy, a.beta, lane, sg, red);  \
    }
MVF_KERNEL(mvf_bf16, true, 1)
MVF_KERNEL(mvf_f32, false, 1)
MVF_KERNEL(mvfk_bf16, true, 4)
MVF_KERNEL(mvfk_f32, false, 4)

// ---- simdgroup-matrix GEMM (8x8 MMA, f16 operands, f32 accumulate) for
// n >= 3 tokens: a threadgroup (4 simdgroups) owns SG_R = 64 weight rows and
// T tokens; per 64-wide k chunk the weight tile is dequantized to f16 and
// the activation tile converted into threadgroup memory, then each
// simdgroup accumulates its 16 rows x T tokens. Dense (tokens t0..t0+T) or
// grouped (expert g: X rows xr[g*T+t], Y rows yr[g*T+t], -1 = empty).
#define SG_R 64
#define SG_KC 64
#define SG_LDS (SG_KC + 8)

// dequantize the 32 values of part hp (0/1) of 64-wide chunk c of a row
// into dst[0..64) (f16)
struct DQ4K64 {
    enum { BYTES = 144 };
    // 32-wide chunk c32 (0..k/32): sub-block j = (c32/2)%4, low (even) or
    // high (odd) nibbles of its 32 bytes
    // values part*16 .. +16 of the chunk into dst[0..16)
    static void deq16(wptr_t row, int c32, int part, threadgroup half* dst) {
        const int sb = c32 >> 3, j = (c32 >> 1) & 3, hi = c32 & 1;
        wptr_t b = row + sb * 144;
        const float d = h2f(*(device const ushort*)b), dmin = h2f(*(device const ushort*)(b + 2));
        int sc, mn;
        scale_min_k4(2 * j + hi, b + 4, sc, mn);
        const float a1 = d * sc, c1 = dmin * mn;
        device const uint4* q = (device const uint4*)(b + 16 + j * 32);
        {
            const int h = 0;
            const uint4 w = q[part];
            const uint ws[4] = {w.x, w.y, w.z, w.w};
            for (int u = 0; u < 4; u++) {
                const uint v = hi ? (ws[u] >> 4) & 0x0F0F0F0Fu : ws[u] & 0x0F0F0F0Fu;
                *(threadgroup half4*)(dst + h * 16 + 4 * u) = half4(float4(as_type<uchar4>(v)) * a1 - c1);
            }
        }
    }
    static void deq(wptr_t row, int c, int hp, threadgroup half* dst) {
        const int sb = c >> 2, j = c & 3;
        wptr_t b = row + sb * 144;
        const float d = h2f(*(device const ushort*)b), dmin = h2f(*(device const ushort*)(b + 2));
        int s1, n1, s2, n2;
        scale_min_k4(2 * j, b + 4, s1, n1);
        scale_min_k4(2 * j + 1, b + 4, s2, n2);
        const float a1 = d * s1, c1 = dmin * n1, a2 = d * s2, c2 = dmin * n2;
        const uint4 w = *(device const uint4*)(b + 16 + j * 32 + hp * 16);
        const uint ws[4] = {w.x, w.y, w.z, w.w};
        // q4_K chunk layout: values j*64 + 0..31 (low nibbles), +32..63 (high);
        // part hp covers bytes hp*16..+16 = values hp*16.. of each half
        threadgroup half* lo = dst + hp * 16;
        threadgroup half* hi = dst + 32 + hp * 16;
        for (int u = 0; u < 4; u++) {
            const float4 ql = float4(as_type<uchar4>(ws[u] & 0x0F0F0F0Fu));
            const float4 qh = float4(as_type<uchar4>((ws[u] >> 4) & 0x0F0F0F0Fu));
            *(threadgroup half4*)(lo + 4 * u) = half4(ql * a1 - c1);
            *(threadgroup half4*)(hi + 4 * u) = half4(qh * a2 - c2);
        }
    }
};
struct DQ6K64 {
    enum { BYTES = 210 };
    // 32-wide chunk: half h = (c32/4)%2, quarter m = c32%4 of a super-block
    static void deq16(wptr_t row, int c32, int part, threadgroup half* dst) {
        const int sb = c32 >> 3, h = (c32 >> 2) & 1, m = c32 & 3;
        wptr_t b = row + sb * 210;
        const float d = h2f(*(device const ushort*)(b + 208));
        const float sc = d * float(((device const char*)(b + 192))[h * 8 + 2 * m + part]);
        wptr_t ql = b + h * 64 + (m & 1) * 32 + part * 16;
        wptr_t qh = b + 128 + h * 32 + part * 16;
        for (int u = 0; u < 4; u++) {
            const uint l4 = ld_u32_2(ql + 4 * u), h4 = ld_u32_2(qh + 4 * u);
            const uint lo = (m & 2) ? ((l4 >> 4) & 0x0F0F0F0Fu) : (l4 & 0x0F0F0F0Fu);
            const uint v = lo | (((h4 >> (2 * m)) & 0x03030303u) << 4);
            *(threadgroup half4*)(dst + 4 * u) = half4((float4(as_type<uchar4>(v)) - 32.f) * sc);
        }
    }
    static void deq(wptr_t row, int c, int hp, threadgroup half* dst) {
        const int sb = c >> 2, cc = c & 3, h = cc >> 1, m = (cc & 1) * 2 + hp;
        wptr_t b = row + sb * 210;
        const float d = h2f(*(device const ushort*)(b + 208));
        device const char* scp = (device const char*)(b + 192) + h * 8 + 2 * m;
        const float sc0 = d * float(scp[0]), sc1 = d * float(scp[1]);
        wptr_t ql = b + h * 64 + (m & 1) * 32;
        wptr_t qh = b + 128 + h * 32;
        threadgroup half* o = dst + hp * 32;
        for (int u = 0; u < 8; u++) {
            const uint l4 = ld_u32_2(ql + 4 * u), h4 = ld_u32_2(qh + 4 * u);
            const uint lo = (m & 2) ? ((l4 >> 4) & 0x0F0F0F0Fu) : (l4 & 0x0F0F0F0Fu);
            const uint v = lo | (((h4 >> (2 * m)) & 0x03030303u) << 4);
            const float4 q = float4(as_type<uchar4>(v)) - 32.f;
            *(threadgroup half4*)(o + 4 * u) = half4(q * (u < 4 ? sc0 : sc1));
        }
    }
};
struct DBF1664 {
    enum { BYTES = 512 };
    static void deq16(wptr_t row, int c32, int part, threadgroup half* dst) {
        device const uint4* p = (device const uint4*)(row + c32 * 64 + part * 32);
        for (int u = 0; u < 2; u++) {
            const uint4 w = p[u];
            const uint ws[4] = {w.x, w.y, w.z, w.w};
            for (int i = 0; i < 4; i++) {
                dst[8 * u + 2 * i] = half(as_type<float>(ws[i] << 16));
                dst[8 * u + 2 * i + 1] = half(as_type<float>(ws[i] & 0xffff0000u));
            }
        }
    }
    static void deq(wptr_t row, int c, int hp, threadgroup half* dst) {
        device const uint4* p = (device const uint4*)(row + c * 128 + hp * 64);
        threadgroup half* o = dst + hp * 32;
        for (int u = 0; u < 4; u++) {
            const uint4 w = p[u];
            const uint ws[4] = {w.x, w.y, w.z, w.w};
            for (int i = 0; i < 4; i++) {
                o[8 * u + 2 * i] = half(as_type<float>(ws[i] << 16));
                o[8 * u + 2 * i + 1] = half(as_type<float>(ws[i] & 0xffff0000u));
            }
        }
    }
};
struct DF3264 {
    enum { BYTES = 1024 };
    static void deq16(wptr_t row, int c32, int part, threadgroup half* dst) {
        device const float4* p = (device const float4*)(row + c32 * 128 + part * 64);
        for (int u = 0; u < 4; u++) *(threadgroup half4*)(dst + 4 * u) = half4(p[u]);
    }
    static void deq(wptr_t row, int c, int hp, threadgroup half* dst) {
        device const float4* p = (device const float4*)(row + (c * 64 + hp * 32) * 4);
        threadgroup half* o = dst + hp * 32;
        for (int u = 0; u < 8; u++) *(threadgroup half4*)(o + 4 * u) = half4(p[u]);
    }
};

// chunks [c0, c1) of 64 along k; beta 0 store, 1 accumulate, 2 atomic add
// (split-k partials)
template <typename Q, int T>
void sg_body(wptr_t W, int k, int rows, int row0, device const float* X, int ldx, threadgroup const int* xs,
             device float* Y, int ldy, threadgroup const int* ys, int beta, threadgroup uchar* smem, uint tid, uint sg,
             uint lane, int c0 = 0, int c1 = 1 << 30) {
    threadgroup half* Ws = (threadgroup half*)smem;
    threadgroup half* Xs = Ws + SG_R * SG_LDS;
    const int rb = (k / 256) * Q::BYTES;
    simdgroup_float8x8 acc[T / 8][2];
    for (int i = 0; i < T / 8; i++)
        for (int j = 0; j < 2; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    const int nch = min(k / SG_KC, c1);
    for (int c = c0; c < nch; c++) {
        {
            const int r = int(tid) >> 1, hp = int(tid) & 1;
            threadgroup half* dst = Ws + r * SG_LDS;
            if (row0 + r < rows) {
                Q::deq(W + (ulong)(row0 + r) * rb, c, hp, dst);
            } else {
                for (int u = 0; u < 8; u++) *(threadgroup half4*)(dst + hp * 32 + 4 * u) = half4(0.h);
            }
        }
        for (int i = int(tid); i < T * 16; i += 128) {
            const int t = i >> 4, q = i & 15;
            const int xr = xs[t];
            const float4 v = xr >= 0 ? *(device const float4*)(X + (ulong)xr * ldx + c * SG_KC + q * 4) : float4(0.f);
            *(threadgroup half4*)(Xs + t * SG_LDS + q * 4) = half4(v);
        }
        SYNC;
        for (int kk = 0; kk < SG_KC / 8; kk++) {
            simdgroup_half8x8 wt[2];
            for (int j = 0; j < 2; j++) simdgroup_load(wt[j], Ws + (sg * 16 + j * 8) * SG_LDS + kk * 8, SG_LDS, ulong2(0, 0), true);
            for (int i = 0; i < T / 8; i++) {
                simdgroup_half8x8 xa;
                simdgroup_load(xa, Xs + i * 8 * SG_LDS + kk * 8, SG_LDS);
                for (int j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], xa, wt[j], acc[i][j]);
            }
        }
        SYNC;
    }
    // results: each simdgroup's T x 16 block via threadgroup memory
    threadgroup float* cs = (threadgroup float*)smem + sg * (T * 16);
    for (int i = 0; i < T / 8; i++)
        for (int j = 0; j < 2; j++) simdgroup_store(acc[i][j], cs + i * 8 * 16 + j * 8, 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(lane); idx < T * 16; idx += 32) {
        const int t = idx >> 4, rr = idx & 15;
        const int row = row0 + int(sg) * 16 + rr;
        if (row < rows && ys[t] >= 0) {
            device float* y = Y + (ulong)ys[t] * ldy + row;
            if (beta == 2)
                atomic_fetch_add_explicit((device atomic_float*)y, cs[idx], memory_order_relaxed);
            else
                *y = beta ? *y + cs[idx] : cs[idx];
        }
    }
}

// threadgroup bytes: Ws + Xs (f16 tiles), reused for the T x 64 f32 results
#define SG_SMEM(T) ((SG_R + (T)) * SG_LDS * 2 > (T) * 64 * 4 ? (SG_R + (T)) * SG_LDS * 2 : (T) * 64 * 4)

// dense: grid (ceil(rows/64), ceil(n/T)), 128 threads
#define SGD_KERNEL(NAME, Q, T)                                                                     \
    kernel void NAME(constant MmArgs& a [[buffer(0)]], TG_ARGS) {                                  \
        threadgroup uchar smem[SG_SMEM(T)] __attribute__((aligned(16)));                           \
        threadgroup int xs[T];                                                                     \
        const int t0 = int(bid.y) * T;                                                             \
        if (int(tid) < T) xs[tid] = t0 + int(tid) < a.n ? t0 + int(tid) : -1;                      \
        SYNC;                                                                                      \
        /* split-k over grid z: equal runs of 64-chunks, atomically added */                    \
        const int nch = a.k / SG_KC, per = (nch + int(ngrid.z) - 1) / int(ngrid.z);                \
        sg_body<Q, T>(a.W, a.k, a.rows, int(bid.x) * SG_R, a.X, a.ldx, xs, a.Y, a.ldy, xs,         \
                      ngrid.z > 1 ? 2 : a.beta, smem, tid, sg, lane, int(bid.z) * per, int(bid.z + 1) * per); \
    }
SGD_KERNEL(mms8_q4k, DQ4K64, 8)
SGD_KERNEL(mms8_q6k, DQ6K64, 8)
SGD_KERNEL(mms8_bf16, DBF1664, 8)
SGD_KERNEL(mms8_f32, DF3264, 8)
SGD_KERNEL(mms64_q4k, DQ4K64, 64)
SGD_KERNEL(mms64_q6k, DQ6K64, 64)
SGD_KERNEL(mms64_bf16, DBF1664, 64)
SGD_KERNEL(mms64_f32, DF3264, 64)

// Deterministic split-k for few-tile GEMMs over a long k (a few rows, or a
// few tokens): grid (ceil(rows/64), ceil(n/64), ks); slice z multiplies the
// 64-chunks [z*per, (z+1)*per) and stores its plain partial sums at
// P[z][t][row]; splitk_reduce adds the slices in order (no atomics).
struct MmkArgs {
    wptr_t W;
    device const float* X;
    int ldx;
    device float* P;
    int k, rows, n, per;
};
#define SGK_KERNEL(NAME, Q)                                                                        \
    kernel void NAME(constant MmkArgs& a [[buffer(0)]], TG_ARGS) {                                 \
        threadgroup uchar smem[SG_SMEM(64)] __attribute__((aligned(16)));                          \
        threadgroup int xs[64];                                                                    \
        const int t0 = int(bid.y) * 64;                                                            \
        if (int(tid) < 64) xs[tid] = t0 + int(tid) < a.n ? t0 + int(tid) : -1;                     \
        SYNC;                                                                                      \
        device float* P = a.P + (ulong)bid.z * (ulong)a.n * (ulong)a.rows;                         \
        sg_body<Q, 64>(a.W, a.k, a.rows, int(bid.x) * SG_R, a.X, a.ldx, xs, P, a.rows, xs, 0, smem, \
                       tid, sg, lane, int(bid.z) * a.per, int(bid.z + 1) * a.per);                 \
    }
SGK_KERNEL(mmsk_q4k, DQ4K64)
SGK_KERNEL(mmsk_q6k, DQ6K64)
SGK_KERNEL(mmsk_bf16, DBF1664)
SGK_KERNEL(mmsk_f32, DF3264)

struct SkrArgs {
    device const float* P;
    device float* Y;
    int ldy, rows, n, ks, beta;
};
// Y[t][row] (+)= sum over z of P[z][t][row], z in order; grid (ceil(rows/256), n)
kernel void splitk_reduce(constant SkrArgs& a [[buffer(0)]], TG_ARGS) {
    const int row = int(bid.x) * 256 + int(tid), t = int(bid.y);
    if (row >= a.rows || t >= a.n) return;
    const ulong st = (ulong)a.n * (ulong)a.rows;
    device const float* p = a.P + (ulong)t * a.rows + row;
    float s = 0.f;
    for (int z = 0; z < a.ks; z++) s += p[z * st];
    device float* y = a.Y + (ulong)t * a.ldy + row;
    *y = a.beta ? *y + s : s;
}

// Small-batch GEMM (decode steps, n <= 16; bf16 / f32): a threadgroup owns R rows and
// 8 tokens (grid y: token blocks); its 4 simdgroups split k into contiguous
// runs. Each simdgroup dequantizes its own 32-wide k chunks into a private
// tile (no threadgroup barriers in the loop) and multiplies with simdgroup
// matrices; the 4 partial sums are added in a fixed order at the end.
template <typename Q, int R, int KC>
void mmd_body(constant MmArgs& a, threadgroup uchar* smem, uint3 bid, uint tid, uint sg, uint lane) {
    constexpr int LDS = KC + 8;
    threadgroup half* Ws = (threadgroup half*)smem + sg * (R + 8) * LDS;
    threadgroup half* Xs = Ws + R * LDS;
    const int row0 = int(bid.x) * R, t0 = int(bid.y) * 8;
    const int rb = (a.k / 256) * Q::BYTES;
    const int nch = a.k / KC, per = (nch + 3) / 4;
    const int c0 = int(sg) * per, c1 = min(nch, c0 + per);
    simdgroup_float8x8 acc[R / 8];
    for (int j = 0; j < R / 8; j++) acc[j] = simdgroup_float8x8(0.f);
    for (int c = c0; c < c1; c++) {
        for (int u = int(lane); u < R * 2; u += 32) {
            const int r = u >> 1, part = u & 1;
            if (KC == 32) {
                threadgroup half* dst = Ws + r * LDS + part * 16;
                if (row0 + r < a.rows) {
                    Q::deq16(a.W + (ulong)(row0 + r) * rb, c, part, dst);
                } else {
                    for (int q = 0; q < 4; q++) *(threadgroup half4*)(dst + 4 * q) = half4(0.h);
                }
            } else {
                threadgroup half* dst = Ws + r * LDS;
                if (row0 + r < a.rows) {
                    Q::deq(a.W + (ulong)(row0 + r) * rb, c, part, dst);
                } else {
                    for (int q = 0; q < 8; q++) *(threadgroup half4*)(dst + part * 32 + 4 * q) = half4(0.h);
                }
            }
        }
        for (int u = int(lane); u < 8 * KC / 4; u += 32) {
            const int t = u / (KC / 4), q = u % (KC / 4);
            const float4 v = t0 + t < a.n ? *(device const float4*)(a.X + (ulong)(t0 + t) * a.ldx + c * KC + q * 4) : float4(0.f);
            *(threadgroup half4*)(Xs + t * LDS + q * 4) = half4(v);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < KC / 8; kk++) {
            simdgroup_half8x8 xb;
            simdgroup_load(xb, Xs + kk * 8, LDS, ulong2(0, 0), true);
            for (int j = 0; j < R / 8; j++) {
                simdgroup_half8x8 wa;
                simdgroup_load(wa, Ws + j * 8 * LDS + kk * 8, LDS);
                simdgroup_multiply_accumulate(acc[j], wa, xb, acc[j]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    // partials [sg][R][8] (aliases the tiles)
    SYNC;
    threadgroup float* red = (threadgroup float*)smem;
    for (int j = 0; j < R / 8; j++) simdgroup_store(acc[j], red + (sg * R + j * 8) * 8, 8);
    SYNC;
    for (int i = int(tid); i < R * 8; i += 128) {
        const int r = i >> 3, t = i & 7;
        if (row0 + r >= a.rows || t0 + t >= a.n) continue;
        const float v = ((red[i] + red[R * 8 + i]) + red[2 * R * 8 + i]) + red[3 * R * 8 + i];
        device float* y = a.Y + (ulong)(t0 + t) * a.ldy + row0 + r;
        *y = a.beta ? *y + v : v;
    }
}
#define MMD_KERNEL(NAME, Q, R, KC)                                                       \
    kernel void NAME(constant MmArgs& a [[buffer(0)]], TG_ARGS) {                        \
        threadgroup uchar smem[4 * ((R) + 8) * ((KC) + 8) * 2] __attribute__((aligned(16))); \
        mmd_body<Q, R, KC>(a, smem, bid, tid, sg, lane);                                 \
    }
// float weights (q4_K / q6_K use the register-fragment kernels below)
MMD_KERNEL(mmd_bf16, DBF1664, 16, 32)
MMD_KERNEL(mmd_f32, DF3264, 16, 32)

// Register-fragment small-batch GEMM (q4_K / q6_K, n <= 8 per grid y).
// The k order inside a simdgroup MMA is free, so k is permuted per 32-value
// "set" (16 bytes of the 4-bit array of a row) such that a lane's two A
// elements are the low and high nibble of one byte: one 32-bit load per lane
// gives its elements for 4 MMA steps, dequantized straight into registers.
// The token operand is gathered with the same permutation. No threadgroup
// memory but the final partials: occupancy is what matters here (M4 Pro,
// n=8: lm_head 4.7 -> 2.5 ms, about 160 GB/s). A threadgroup owns R rows;
// its 4 simdgroups split the super-blocks; partials add in a fixed order.
struct RQ4K {
    enum { BYTES = 144 };
    // k offset within the super-block of set g, step i, MMA column m
    static int kof(int g, int i, int m) { return (g >> 1) * 64 + (g & 1) * 16 + 4 * (m >> 1) + i + 32 * (m & 1); }
    static void a4(wptr_t b, int g, int cp, thread half2* o) {
        const int j = g >> 1, hf = g & 1;
        const float d = h2f(*(device const ushort*)b), dmin = h2f(*(device const ushort*)(b + 2));
        int s1, n1, s2, n2;
        scale_min_k4(2 * j, b + 4, s1, n1);
        scale_min_k4(2 * j + 1, b + 4, s2, n2);
        const float d1 = d * s1, d2 = d * s2, m1 = dmin * n1, m2 = dmin * n2;
        const uint u = *(device const uint*)(b + 16 + j * 32 + hf * 16 + 4 * cp);
        for (int i = 0; i < 4; i++) {
            const uint v = u >> (8 * i);
            o[i] = half2(d1 * float(v & 15u) - m1, d2 * float((v >> 4) & 15u) - m2);
        }
    }
};
struct RQ6K {
    enum { BYTES = 210 };
    // set g: half h = g/4, byte group mA = (g/2)%2 (quarters mA, mA+2), hf = g%2
    static int kof(int g, int i, int m) {
        return (g >> 2) * 128 + ((g >> 1) & 1) * 32 + (g & 1) * 16 + 4 * (m >> 1) + i + 64 * (m & 1);
    }
    static void a4(wptr_t b, int g, int cp, thread half2* o) {
        const int h = g >> 2, mA = (g >> 1) & 1, hf = g & 1;
        const float d = h2f(*(device const ushort*)(b + 208));
        device const char* sc = (device const char*)(b + 192) + h * 8 + hf;
        const float dl = d * float(sc[2 * mA]), dh = d * float(sc[2 * mA + 4]);
        const uint ql = ld_u32_2(b + h * 64 + mA * 32 + hf * 16 + 4 * cp);
        const uint qh = ld_u32_2(b + 128 + h * 32 + hf * 16 + 4 * cp) >> (2 * mA);
        for (int i = 0; i < 4; i++) {
            const uint v = ql >> (8 * i), w = qh >> (8 * i);
            const float lo = float((v & 15u) | ((w & 3u) << 4)), hi = float(((v >> 4) & 15u) | (((w >> 4) & 3u) << 4));
            o[i] = half2(dl * (lo - 32.f), dh * (hi - 32.f));
        }
    }
};
template <typename D, int R>
void mmr_body(constant MmArgs& a, threadgroup uchar* smem, uint3 bid, uint tid, uint sg, uint lane) {
    const int row0 = int(bid.x) * R, t0 = int(bid.y) * 8;
    const int nsb = a.k / 256, rb = nsb * D::BYTES;
    const int per = (nsb + 3) / 4, s0 = int(sg) * per, s1 = min(nsb, s0 + per);
    // this lane's fragment row and column pair
    const int fr = ((int(lane) >> 2) & 4) + ((int(lane) >> 1) & 3), cp = ((int(lane) >> 2) & 2) + (int(lane) & 1);
    simdgroup_float8x8 acc[R / 8];
    for (int f = 0; f < R / 8; f++) acc[f] = simdgroup_float8x8(0.f);
    // this lane's B elements are x[t][kof(g, i, fr)] for its two tokens
    // t = t0 + 2 * cp + {0, 1}, read straight from device memory (staging
    // x in threadgroup memory halves occupancy: 1.9x slower)
    const int tb = t0 + 2 * cp;
    device const float* xa = a.X + (ulong)min(tb, a.n - 1) * a.ldx;
    device const float* xb2 = a.X + (ulong)min(tb + 1, a.n - 1) * a.ldx;
    const float za = tb < a.n ? 1.f : 0.f, zb = tb + 1 < a.n ? 1.f : 0.f;
    for (int sb = s0; sb < s1; sb++) {
        for (int g = 0; g < 8; g++) {
            simdgroup_half8x8 xb[4];
            const int ko = sb * 256 + D::kof(g, 0, fr);
            for (int i = 0; i < 4; i++) FRAG(half, xb[i]) = half2(za * xa[ko + i], zb * xb2[ko + i]);
            for (int f = 0; f < R / 8; f++) {
                const int row = row0 + f * 8 + fr;
                half2 e[4];
                if (row < a.rows) {
                    D::a4(a.W + (ulong)row * rb + sb * D::BYTES, g, cp, e);
                } else {
                    for (int i = 0; i < 4; i++) e[i] = half2(0.h);
                }
                for (int i = 0; i < 4; i++) {
                    simdgroup_half8x8 wa;
                    FRAG(half, wa) = e[i];
                    simdgroup_multiply_accumulate(acc[f], wa, xb[i], acc[f]);
                }
            }
        }
    }
    SYNC;
    threadgroup float* red = (threadgroup float*)smem;
    for (int f = 0; f < R / 8; f++) simdgroup_store(acc[f], red + (sg * R + f * 8) * 8, 8);
    SYNC;
    for (int i = int(tid); i < R * 8; i += 128) {
        const int r = i >> 3, t = i & 7;
        if (row0 + r >= a.rows || t0 + t >= a.n) continue;
        const float v = ((red[i] + red[R * 8 + i]) + red[2 * R * 8 + i]) + red[3 * R * 8 + i];
        device float* y = a.Y + (ulong)(t0 + t) * a.ldy + row0 + r;
        *y = a.beta ? *y + v : v;
    }
}
#define MMR_KERNEL(NAME, D, R)                                                         \
    kernel void NAME(constant MmArgs& a [[buffer(0)]], TG_ARGS) {                      \
        threadgroup uchar smem[4 * (R) * 8 * 4] __attribute__((aligned(16)));          \
        mmr_body<D, R>(a, smem, bid, tid, sg, lane);                                   \
    }
MMR_KERNEL(mmr8_q4k, RQ4K, 8)
MMR_KERNEL(mmr8_q6k, RQ6K, 8)
MMR_KERNEL(mmr16_q4k, RQ4K, 16)
MMR_KERNEL(mmr16_q6k, RQ6K, 16)

// grouped (expert groups of T slots): grid (ceil(rows/64), n_groups), 128 threads
#define SGG_KERNEL(NAME, Q, T)                                                                         \
    kernel void NAME(constant GrpArgs& a [[buffer(0)]], TG_ARGS) {                                     \
        threadgroup uchar smem[SG_SMEM(T)] __attribute__((aligned(16)));                               \
        threadgroup int xs[T], ys[T];                                                                  \
        const int g = int(bid.y);                                                                      \
        if (a.ng && g >= *a.ng) return;                                                                \
        if (int(tid) < T) {                                                                            \
            xs[tid] = a.xr[g * T + int(tid)];                                                          \
            ys[tid] = a.yr[g * T + int(tid)];                                                          \
        }                                                                                              \
        SYNC;                                                                                          \
        const bool z = bid.z == 1;                                                                     \
        sg_body<Q, T>((z ? a.wptr2 : a.wptr)[g].p, a.k, a.rows, int(bid.x) * SG_R, a.X, a.ldx, xs,     \
                      z ? a.Y2 : a.Y, a.ldy, ys, 0, smem, tid, sg, lane);                              \
    }
SGG_KERNEL(grps32_q4k, DQ4K64, 32)
SGG_KERNEL(grps32_q6k, DQ6K64, 32)
SGG_KERNEL(grps16_q4k, DQ4K64, 16)
SGG_KERNEL(grps16_q6k, DQ6K64, 16)

// ---- larger simdgroup-matrix tiles: a threadgroup (4 simdgroups) owns RT
// weight rows x TT tokens; simdgroup (sgr, sgt) computes SR rows x ST tokens
// (RT/SR x TT/ST = 4); weight tile dequantized to f16 per 64-wide k chunk,
// results written straight from the accumulators' lane elements (lane l:
// token row (l/4 & 4) + (l/2)%4, weight cols (l/4 & 2)*2 + (l%2)*2 + {0,1}).
template <typename Q, int RT, int TT, int SR, int ST, int KC>
void sgx_body(wptr_t W, int k, int rows, int row0, device const float* X, int ldx, threadgroup const int* xs,
              device float* Y, int ldy, threadgroup const int* ys, int beta, threadgroup uchar* smem, uint tid, uint sg,
              uint lane) {
    constexpr int LDS = KC + 8;
    threadgroup half* Ws = (threadgroup half*)smem;
    threadgroup half* Xs = Ws + RT * LDS;
    const int rb = (k / 256) * Q::BYTES;
    const int sgr = int(sg) % (RT / SR), sgt = int(sg) / (RT / SR);
    simdgroup_float8x8 acc[ST / 8][SR / 8];
    for (int i = 0; i < ST / 8; i++)
        for (int j = 0; j < SR / 8; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    const int nch = k / KC;
    for (int c = 0; c < nch; c++) {
        if (KC == 64) {
            for (int u = int(tid); u < RT * 2; u += 128) {
                const int r = u >> 1, hp = u & 1;
                threadgroup half* dst = Ws + r * LDS;
                if (row0 + r < rows) {
                    Q::deq(W + (ulong)(row0 + r) * rb, c, hp, dst);
                } else {
                    for (int q = 0; q < 8; q++) *(threadgroup half4*)(dst + hp * 32 + 4 * q) = half4(0.h);
                }
            }
        } else {
            for (int u = int(tid); u < RT * 2; u += 128) {
                const int r = u >> 1, part = u & 1;
                threadgroup half* dst = Ws + r * LDS + part * 16;
                if (row0 + r < rows) {
                    Q::deq16(W + (ulong)(row0 + r) * rb, c, part, dst);
                } else {
                    for (int q = 0; q < 4; q++) *(threadgroup half4*)(dst + 4 * q) = half4(0.h);
                }
            }
        }
        for (int i = int(tid); i < TT * (KC / 4); i += 128) {
            const int t = i / (KC / 4), q = i % (KC / 4);
            const int xr = xs[t];
            const float4 v = xr >= 0 ? *(device const float4*)(X + (ulong)xr * ldx + c * KC + q * 4) : float4(0.f);
            *(threadgroup half4*)(Xs + t * LDS + q * 4) = half4(v);
        }
        SYNC;
        for (int kk = 0; kk < KC / 8; kk++) {
            simdgroup_half8x8 wt[SR / 8];
            for (int j = 0; j < SR / 8; j++)
                simdgroup_load(wt[j], Ws + (sgr * SR + j * 8) * LDS + kk * 8, LDS, ulong2(0, 0), true);
            for (int i = 0; i < ST / 8; i++) {
                simdgroup_half8x8 xa;
                simdgroup_load(xa, Xs + (sgt * ST + i * 8) * LDS + kk * 8, LDS);
                for (int j = 0; j < SR / 8; j++) simdgroup_multiply_accumulate(acc[i][j], xa, wt[j], acc[i][j]);
            }
        }
        SYNC;
    }
    const int qid = int(lane) >> 2;
    const int fm = (qid & 4) + ((int(lane) >> 1) & 3);
    const int fn = (qid & 2) * 2 + (int(lane) & 1) * 2;
    for (int i = 0; i < ST / 8; i++) {
        const int yr = ys[sgt * ST + i * 8 + fm];
        if (yr < 0) continue;
        device float* yrow = Y + (ulong)yr * ldy;
        for (int j = 0; j < SR / 8; j++) {
            const float2 v = FRAG(float, acc[i][j]);
            const int row = row0 + sgr * SR + j * 8 + fn;
            for (int e = 0; e < 2; e++)
                if (row + e < rows) yrow[row + e] = beta ? yrow[row + e] + v[e] : v[e];
        }
    }
}
#define SGX_SMEM(RT, TT, KC) (((RT) + (TT)) * ((KC) + 8) * 2)
// dense: grid (ceil(rows/RT), ceil(n/TT)), 128 threads
#define SGXD_KERNEL(NAME, Q, RT, TT, SR, ST, KC)                                                    \
    kernel void NAME(constant MmArgs& a [[buffer(0)]], TG_ARGS) {                                   \
        threadgroup uchar smem[SGX_SMEM(RT, TT, KC)] __attribute__((aligned(16)));                  \
        threadgroup int xs[TT];                                                                     \
        const int t0 = int(bid.y) * TT;                                                             \
        for (int t = int(tid); t < TT; t += 128) xs[t] = t0 + t < a.n ? t0 + t : -1;                \
        SYNC;                                                                                       \
        sgx_body<Q, RT, TT, SR, ST, KC>(a.W, a.k, a.rows, int(bid.x) * RT, a.X, a.ldx, xs, a.Y, a.ldy, \
                                    xs, a.beta, smem, tid, sg, lane);                               \
    }
// grouped (T = TT slots per group): grid (ceil(rows/RT), n_groups, 1 or 2)
#define SGXG_KERNEL(NAME, Q, RT, TT, SR, ST, KC)                                                    \
    kernel void NAME(constant GrpArgs& a [[buffer(0)]], TG_ARGS) {                                  \
        threadgroup uchar smem[SGX_SMEM(RT, TT, KC)] __attribute__((aligned(16)));                  \
        threadgroup int xs[TT], ys[TT];                                                             \
        const int g = int(bid.y);                                                                   \
        if (a.ng && g >= *a.ng) return;                                                             \
        for (int t = int(tid); t < TT; t += 128) {                                                  \
            xs[t] = a.xr[g * TT + t];                                                               \
            ys[t] = a.yr[g * TT + t];                                                               \
        }                                                                                           \
        SYNC;                                                                                       \
        const bool z = bid.z == 1;                                                                  \
        sgx_body<Q, RT, TT, SR, ST, KC>((z ? a.wptr2 : a.wptr)[g].p, a.k, a.rows, int(bid.x) * RT, a.X,  \
                                    a.ldx, xs, z ? a.Y2 : a.Y, a.ldy, ys, 0, smem, tid, sg, lane);  \
    }
#define SGX_ALLQ(M, PFX, RT, TT, SR, ST, KC) \
    M(PFX##_q4k, DQ4K64, RT, TT, SR, ST, KC) M(PFX##_q6k, DQ6K64, RT, TT, SR, ST, KC) M(PFX##_bf16, DBF1664, RT, TT, SR, ST, KC) M(PFX##_f32, DF3264, RT, TT, SR, ST, KC)
// 64 rows x 64 tokens per threadgroup, 32 x 32 per simdgroup (16
// accumulators: more spill), k chunks of 32 (10 KB of threadgroup memory,
// several threadgroups per core); measured best on M4 Pro (gkt bench=1)
SGX_ALLQ(SGXD_KERNEL, mmx, 64, 64, 32, 32, 32)
SGXG_KERNEL(grpx32_q4k, DQ4K64, 128, 32, 32, 32, 32)
SGXG_KERNEL(grpx32_q6k, DQ6K64, 128, 32, 32, 32, 32)
SGXG_KERNEL(grpx16_q4k, DQ4K64, 128, 16, 32, 16, 32)
SGXG_KERNEL(grpx16_q6k, DQ6K64, 128, 16, 32, 16, 32)

// Y[t][0..cols) = 0 for t < grid x (columns over grid y)
struct ZeroArgs {
    device float* Y;
    int ldy, cols;
};
kernel void zero_rows(constant ZeroArgs& a [[buffer(0)]], TG_ARGS) {
    COLS(i, a.cols) a.Y[(ulong)bid.x * a.ldy + i] = 0.f;
}

// dst[idx[i]] = src[i] (rows of h)
struct RowsArgs {
    device const float* src;
    device const int* idx;
    device float* dst;
    int h;
};
kernel void scatter_rows_f32(constant RowsArgs& a [[buffer(0)]], TG_ARGS) {
    const int r = int(bid.x);
    for (int d = int(tid); d < a.h; d += int(bdim)) a.dst[(ulong)a.idx[r] * a.h + d] = a.src[(ulong)r * a.h + d];
}
// dst[i] = src[idx[i]]
kernel void gather_rows_f32(constant RowsArgs& a [[buffer(0)]], TG_ARGS) {
    const int r = int(bid.x);
    for (int d = int(tid); d < a.h; d += int(bdim)) a.dst[(ulong)r * a.h + d] = a.src[(ulong)a.idx[r] * a.h + d];
}

// ---- block reductions
// sum over the threadgroup (any size up to 1024); red must hold 32 floats
inline float block_sum(float v, uint tid, uint nthr, uint lane, uint sg, threadgroup float* red) {
    v = simd_sum(v);
    SYNC;
    if (lane == 0) red[sg] = v;
    SYNC;
    float t = 0.f;
    const uint nsg = (nthr + 31) / 32;
    for (uint w = 0; w < nsg; w++) t += red[w];
    return t;
}

// ---- elementwise / norms

// Y[r] = rmsnorm(X[r]) * gamma[(r % groups)] ; one threadgroup per row of `dim`.
struct RmsArgs {
    device const float* X;
    int ldx;
    device const float* gamma;
    device float* Y;
    int ldy, dim, groups;
    float eps;
};
kernel void rmsnorm_g(constant RmsArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    const int r = int(bid.x);
    device const float* x = a.X + (ulong)r * a.ldx;
    device float* y = a.Y + (ulong)r * a.ldy;
    float s = 0.f;
    for (int i = int(tid); i < a.dim; i += int(bdim)) s += x[i] * x[i];
    const float tot = block_sum(s, tid, bdim, lane, sg, red);
    const float sc = rsqrt(tot / a.dim + a.eps);
    device const float* g = a.gamma ? a.gamma + (ulong)(r % a.groups) * a.dim : nullptr;
    for (int i = int(tid); i < a.dim; i += int(bdim)) y[i] = x[i] * sc * (g ? g[i] : 1.f);
}

// res[t] = hc copies of emb[t]
struct HcInitArgs {
    device const float* emb;
    device float* res;
    int h, hc, n;
};
kernel void hc_init(constant HcInitArgs& a [[buffer(0)]], TG_ARGS) {
    const int t = int(bid.x);
    for (int i = int(tid); i < a.h * a.hc; i += int(bdim)) a.res[(ulong)t * a.h * a.hc + i] = a.emb[(ulong)t * a.h + i % a.h];
}

// LI[t] = [lo(lr) | inject(hc)] raw; lo <- silu(lo/hc), inj <- inj/hc
struct HcLoArgs {
    device const float* LI;
    int ldli;
    device float* lo;
    device float* inj;
    int lr, hc, has_inj, n;
};
kernel void hc_lo(constant HcLoArgs& a [[buffer(0)]], TG_ARGS) {
    const int t = int(bid.x);
    const float inv = 1.f / a.hc;
    for (int j = int(tid); j < a.lr; j += int(bdim)) a.lo[(ulong)t * a.lr + j] = siluf(a.LI[(ulong)t * a.ldli + j] * inv);
    if (a.has_inj && int(tid) < a.hc) a.inj[t * a.hc + int(tid)] = a.LI[(ulong)t * a.ldli + a.lr + int(tid)] * inv;
}

// mixed[t][d] = 1/hc sum_s xn[t][s][d] * sigmoid(gate[t][s][d])
struct HcMeanArgs {
    device const float* xn;
    device const float* gate;
    device float* mixed;
    int h, hc;
};
// (hc_mean, hc_combine, moe_reduce, swiglu: the columns may be split over
// grid y; Dev::launch widens them)
kernel void hc_mean(constant HcMeanArgs& a [[buffer(0)]], TG_ARGS) {
    const int t = int(bid.x);
    const float inv = 1.f / a.hc;
    COLS(d, a.h) {
        float m = 0.f;
        for (int s = 0; s < a.hc; s++) {
            const ulong o = (ulong)t * a.h * a.hc + (ulong)s * a.h + d;
            m += a.xn[o] * sigm(a.gate[o]);
        }
        a.mixed[(ulong)t * a.h + d] = m * inv;
    }
}

// res[t][s][d] += 2 sigmoid(inj[t][s]) * out[t][d]
struct HcCombArgs {
    device float* res;
    device const float* out;
    device const float* inj;
    int h, hc;
};
kernel void hc_combine(constant HcCombArgs& a [[buffer(0)]], TG_ARGS) {
    const int t = int(bid.x);
    COLS(i, a.h * a.hc) {
        const int s = i / a.h, d = i % a.h;
        a.res[(ulong)t * a.h * a.hc + i] += 2.f * sigm(a.inj[t * a.hc + s]) * a.out[(ulong)t * a.h + d];
    }
}

// A[r][j] = silu(G[r][j]) * U[r][j]; G and U rows of `ff` at ld
struct SwigluArgs {
    device const float* G;
    device const float* U;
    int ld;
    device float* A;
    int lda, ff;
};
kernel void swiglu(constant SwigluArgs& a [[buffer(0)]], TG_ARGS) {
    const int r = int(bid.x);
    for (int j = int(tid); j < a.ff; j += int(bdim))
        a.A[(ulong)r * a.lda + j] = siluf(a.G[(ulong)r * a.ld + j]) * a.U[(ulong)r * a.ld + j];
}

// out[t] = sigmoid(shg[t]) * sh[t] + sum_k w[t][k] * Yp[pidx[t][k]]
struct MoeRedArgs {
    device const float* sh;
    device const float* shg;
    device const float* Yp;
    device const int* pidx;
    device const float* pw;
    device float* out;
    int h, topk;
};
kernel void moe_reduce(constant MoeRedArgs& a [[buffer(0)]], TG_ARGS) {
    const int t = int(bid.x);
    const float g = sigm(a.shg[t]);
    COLS(d, a.h) {
        float s = g * a.sh[(ulong)t * a.h + d];
        for (int k = 0; k < a.topk; k++) s += a.pw[t * a.topk + k] * a.Yp[(ulong)a.pidx[t * a.topk + k] * a.h + d];
        a.out[(ulong)t * a.h + d] = s;
    }
}

// ---- gated DeltaNet

// Run = (slot, first entry, count). Causal depthwise conv (kernel K) + SiLU
// over the qkv channels with each slot's conv state [K-1][cd].
// Grid: (ceil(cd/256), n_runs).
struct GdnConvArgs {
    device const float* QKV;
    int ldq;
    device const int* runs;
    device float* cstate;
    int cd;
    device const float* cw;
    int K;
    device float* Y;
};
kernel void gdn_conv(constant GdnConvArgs& a [[buffer(0)]], TG_ARGS) {
    const int ch = int(bid.x) * int(bdim) + int(tid);
    if (ch >= a.cd) return;
    const int K = a.K;
    const int slot = a.runs[3 * bid.y], e0 = a.runs[3 * bid.y + 1], cnt = a.runs[3 * bid.y + 2];
    device float* st = a.cstate + (ulong)slot * (K - 1) * a.cd;
    float w[8], hist[8];
    for (int i = 0; i < K; i++) w[i] = a.cw[ch * K + i];
    for (int i = 0; i < K - 1; i++) hist[i] = st[i * a.cd + ch];
    for (int e = e0; e < e0 + cnt; e++) {
        const float x = a.QKV[(ulong)e * a.ldq + ch];
        float s = w[K - 1] * x;
        for (int i = 0; i < K - 1; i++) s += w[i] * hist[i];
        a.Y[(ulong)e * a.cd + ch] = siluf(s);
        for (int i = 0; i + 1 < K - 1; i++) hist[i] = hist[i + 1];
        if (K > 1) hist[K - 2] = x;
    }
    for (int i = 0; i < K - 1; i++) st[i * a.cd + ch] = hist[i];
}

// L2-normalize q and k heads (dk each) of Y[e] in place, scale q by 1/sqrt(dk);
// decay/beta per value head. Grid: n entries; 128 threads.
struct GdnPrepArgs {
    device float* Y;
    int cd, nkh, dk;
    device const float* BA;
    int ldba, nvh;
    device const float* dt_bias;
    device const float* A;
    device float* decay;
    device float* beta;
    float eps;
};
kernel void gdn_prep(constant GdnPrepArgs& a [[buffer(0)]], TG_ARGS) {
    const int e = int(bid.x);
    device float* y = a.Y + (ulong)e * a.cd;
    const int nw = int(bdim) >> 5;
    const float qs = rsqrt((float)a.dk);
    for (int hh = int(sg); hh < 2 * a.nkh; hh += nw) {
        device float* v = y + hh * a.dk;
        float s = 0.f;
        for (int i = int(lane); i < a.dk; i += 32) s += v[i] * v[i];
        s = simd_sum(s);
        const float r = rsqrt(max(s, a.eps * a.eps)) * (hh < a.nkh ? qs : 1.f);
        for (int i = int(lane); i < a.dk; i += 32) v[i] *= r;
    }
    for (int hv = int(tid); hv < a.nvh; hv += int(bdim)) {
        const float al = a.BA[(ulong)e * a.ldba + a.nvh + hv] + a.dt_bias[hv];
        const float sp = al > 20.f ? al : log(1.f + exp(al));
        a.decay[e * a.nvh + hv] = exp(sp * a.A[hv]);
        a.beta[e * a.nvh + hv] = sigm(a.BA[(ulong)e * a.ldba + hv]);
    }
}

// Delta rule, simdgroup-cooperative: threadgroup = (run, value head), 512
// threads; simdgroup w owns state rows 8w..8w+7, lane owns columns
// 4*lane..4*lane+3 of each. Then gated RMSNorm over the 128 outputs.
struct GdnRecArgs {
    device const float* Y;
    int cd;
    device const int* runs;
    device float* S;
    int nkh, nvh;
    device const float* decay;
    device const float* beta;
    device const float* Z;
    int ldz;
    device const float* nw;
    float eps;
    device float* O;
};
kernel void gdn_rec_w(constant GdnRecArgs& a [[buffer(0)]], TG_ARGS) {
    const int DK = 128;
    const int run = int(bid.x) / a.nvh, hv = int(bid.x) % a.nvh;
    const int slot = a.runs[3 * run], e0 = a.runs[3 * run + 1], cnt = a.runs[3 * run + 2];
    const int kh = hv % a.nkh, kd = a.nkh * DK;
    device float* st = a.S + ((ulong)slot * a.nvh + hv) * DK * DK;
    float4 s[8];
    for (int r = 0; r < 8; r++) s[r] = *(device const float4*)(st + (ulong)(sg * 8 + r) * DK + lane * 4);
    threadgroup float osh[128];
    threadgroup float red[16];
    for (int e = e0; e < e0 + cnt; e++) {
        device const float* y = a.Y + (ulong)e * a.cd;
        const float4 kk = *(device const float4*)(y + kd + kh * DK + lane * 4);
        const float4 qq = *(device const float4*)(y + kh * DK + lane * 4);
        const float dc = a.decay[e * a.nvh + hv], bt = a.beta[e * a.nvh + hv];
        device const float* vv = y + 2 * kd + hv * DK;
        for (int r = 0; r < 8; r++) {
            s[r] *= dc;
            const float sk = simd_sum(dot(s[r], kk));
            const float d = (vv[sg * 8 + r] - sk) * bt;
            s[r] += d * kk;
            const float o = simd_sum(dot(s[r], qq));
            if (lane == 0) osh[sg * 8 + r] = o;
        }
        SYNC;
        float o = 0.f;
        if (int(tid) < DK) o = osh[tid];
        const float sq = simd_sum(o * o);
        if (int(tid) < DK && lane == 0) red[sg] = sq;
        SYNC;
        if (int(tid) < DK) {
            const float tot = red[0] + red[1] + red[2] + red[3];
            const int j = int(tid);
            const float z = a.Z[(ulong)e * a.ldz + hv * DK + j];
            a.O[(ulong)e * a.nvh * DK + hv * DK + j] = o * rsqrt(tot / DK + a.eps) * a.nw[j] * sigm(z);
        }
        SYNC;
    }
    for (int r = 0; r < 8; r++) *(device float4*)(st + (ulong)(sg * 8 + r) * DK + lane * 4) = s[r];
}

// Sums over the simdgroup of 8 per-lane values v[0..7] in 9 shuffles
// (reduce-scatter butterfly instead of 8 x 5): returns the total of row
// (lane >> 2) & 7, held by the 4 lanes of that row.
inline float sum8(thread const float* v, uint lane) {
    const bool b = (lane >> 4) & 1, c = (lane >> 3) & 1, d = (lane >> 2) & 1;
    float w[4], x[2];
    for (int i = 0; i < 4; i++) w[i] = (b ? v[4 + i] : v[i]) + simd_shuffle_xor(b ? v[i] : v[4 + i], ushort(16));
    for (int i = 0; i < 2; i++) x[i] = (c ? w[2 + i] : w[i]) + simd_shuffle_xor(c ? w[i] : w[2 + i], ushort(8));
    float y = (d ? x[1] : x[0]) + simd_shuffle_xor(d ? x[0] : x[1], ushort(4));
    y += simd_shuffle_xor(y, ushort(1));
    y += simd_shuffle_xor(y, ushort(2));
    return y;
}

// gdn_rec_w without the per-token epilogue: the token loop has no
// threadgroup barriers (each simdgroup owns 8 state rows and writes its 8
// raw outputs); gdn_out applies rmsnorm * w * sigmoid(z) over all tokens in
// parallel. The next token's operands are loaded before the current update.
kernel void gdn_rec_w2(constant GdnRecArgs& a [[buffer(0)]], TG_ARGS) {
    const int DK = 128;
    const int run = int(bid.x) / a.nvh, hv = int(bid.x) % a.nvh;
    const int slot = a.runs[3 * run], e0 = a.runs[3 * run + 1], cnt = a.runs[3 * run + 2];
    const int kh = hv % a.nkh, kd = a.nkh * DK;
    device float* st = a.S + ((ulong)slot * a.nvh + hv) * DK * DK;
    float4 s[8];
    for (int r = 0; r < 8; r++) s[r] = *(device const float4*)(st + (ulong)(sg * 8 + r) * DK + lane * 4);
    if (cnt > 0) {
        device const float* y = a.Y + (ulong)e0 * a.cd;
        float4 kk = *(device const float4*)(y + kd + kh * DK + lane * 4);
        float4 qq = *(device const float4*)(y + kh * DK + lane * 4);
        float dc = a.decay[e0 * a.nvh + hv], bt = a.beta[e0 * a.nvh + hv];
        float vr = lane < 8 ? y[2 * kd + hv * DK + sg * 8 + lane] : 0.f;
        for (int e = e0; e < e0 + cnt; e++) {
            // prefetch token e + 1
            const int en = min(e + 1, e0 + cnt - 1);
            device const float* yn = a.Y + (ulong)en * a.cd;
            const float4 kn = *(device const float4*)(yn + kd + kh * DK + lane * 4);
            const float4 qn = *(device const float4*)(yn + kh * DK + lane * 4);
            const float dcn = a.decay[en * a.nvh + hv], btn = a.beta[en * a.nvh + hv];
            const float vrn = lane < 8 ? yn[2 * kd + hv * DK + sg * 8 + lane] : 0.f;
            float p[8];
            for (int r = 0; r < 8; r++) {
                s[r] *= dc;
                p[r] = dot(s[r], kk);
            }
            // lanes 4r..4r+3 hold row r's S k; row r's value v is lane r's vr
            const float skr = sum8(p, lane);
            const float dr = (simd_shuffle(vr, ushort((lane >> 2) & 7)) - skr) * bt;
            for (int r = 0; r < 8; r++) {
                s[r] += simd_shuffle(dr, ushort(4 * r)) * kk;
                p[r] = dot(s[r], qq);
            }
            const float o = sum8(p, lane);
            if ((lane & 3) == 0) a.O[(ulong)e * a.nvh * DK + hv * DK + sg * 8 + (lane >> 2)] = o;
            kk = kn;
            qq = qn;
            dc = dcn;
            bt = btn;
            vr = vrn;
        }
    }
    for (int r = 0; r < 8; r++) *(device float4*)(st + (ulong)(sg * 8 + r) * DK + lane * 4) = s[r];
}
// O[e][hv][:] = rmsnorm(O) * nw * sigmoid(z): grid (n, nvh), 128 threads
kernel void gdn_out(constant GdnRecArgs& a [[buffer(0)]], TG_ARGS) {
    const int DK = 128;
    const int e = int(bid.x), hv = int(bid.y), j = int(tid);
    threadgroup float red[32];
    device float* o = a.O + (ulong)e * a.nvh * DK + hv * DK;
    const float v = o[j];
    const float tot = block_sum(v * v, tid, bdim, lane, sg, red);
    o[j] = v * rsqrt(tot / DK + a.eps) * a.nw[j] * sigm(a.Z[(ulong)e * a.ldz + hv * DK + j]);
}

// ---- gated attention

// rmsnorm * g then partial NeoX rope (first n_rot dims) of one vector held
// one element per thread (dim = bdim). Returns this thread's element.
inline float norm_rope(float x, device const float* g, device const float* inv_freq, int n_rot, int p, float eps, int dim,
                       uint tid, uint nthr, uint lane, uint sg, threadgroup float* buf, threadgroup float* red) {
    const int i = int(tid);
    const float tot = block_sum(x * x, tid, nthr, lane, sg, red);
    buf[i] = x * rsqrt(tot / dim + eps) * g[i];
    SYNC;
    float out = buf[i];
    const int half_ = n_rot / 2;
    if (i < n_rot) {
        const int fi = i < half_ ? i : i - half_;
        float cs;
        const float sn = precise::sincos((float)p * inv_freq[fi], cs);
        out = i < half_ ? buf[i] * cs - buf[i + half_] * sn : buf[i] * cs + buf[i - half_] * sn;
    }
    SYNC;
    return out;
}

// Per (entry, head): q = rmsnorm(Qf[e][h][0:hd]) * qn, rope; for kv heads
// also k = rmsnorm(K)*kn, rope, and append k,v (f16) at pos into the slot
// cache [slot][max_seq][nkv][hd]. Grid: (n, nh); hd threads.
struct AttnPrepArgs {
    device const float* Qf;
    int ldq;
    device const float* Kx;
    device const float* Vx;
    int ldkv;
    device const int* slot;
    device const int* pos;
    device const float* qn;
    device const float* kn;
    device const float* inv_freq;
    int n_rot, nh, nkv, hd;
    float eps;
    device float* Q;
    device half* Kc;
    device half* Vc;
    int max_seq;
};
kernel void attn_prep(constant AttnPrepArgs& a [[buffer(0)]], TG_ARGS) {
    const int e = int(bid.x), h = int(bid.y), i = int(tid);
    threadgroup float buf[512];
    threadgroup float red[32];
    const int p = a.pos[e];
    const float q = norm_rope(a.Qf[(ulong)e * a.ldq + (ulong)h * 2 * a.hd + i], a.qn, a.inv_freq, a.n_rot, p, a.eps, a.hd, tid, bdim, lane, sg, buf, red);
    a.Q[((ulong)e * a.nh + h) * a.hd + i] = q;
    if (h < a.nkv) {
        const float k = norm_rope(a.Kx[(ulong)e * a.ldkv + h * a.hd + i], a.kn, a.inv_freq, a.n_rot, p, a.eps, a.hd, tid, bdim, lane, sg, buf, red);
        const ulong o = (((ulong)a.slot[e] * a.max_seq + p) * a.nkv + h) * a.hd + i;
        a.Kc[o] = half(k);
        a.Vc[o] = half(a.Vx[(ulong)e * a.ldkv + h * a.hd + i]);
    }
}

// Flash-decode attention for one (entry, head) over keys 0..pos[e] of an
// f16 cache. 256 threads = 8 simdgroups; simdgroup w takes keys w, w+8, ...;
// lane owns hd/32 output dims. Output gated by sigmoid(gate) from Qf.
struct AttnFwdArgs {
    device const float* Q;
    device const half* Kc;
    device const half* Vc;
    device const int* slot;
    device const int* pos;
    int nh, nkv, hd, max_seq;
    float scale;
    device const float* Qf;
    int ldq;
    device float* O;
};
kernel void attn_fwd(constant AttnFwdArgs& a [[buffer(0)]], TG_ARGS) {
    const int e = int(bid.x), h = int(bid.y);
    const int kvh = h / (a.nh / a.nkv);
    const int D = a.hd / 32;
    device const float* q = a.Q + ((ulong)e * a.nh + h) * a.hd;
    float qr[16], acc[16];
    for (int d = 0; d < D; d++) {
        qr[d] = q[lane * D + d];
        acc[d] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    const int T = a.pos[e] + 1;
    const ulong base = (ulong)a.slot[e] * a.max_seq * a.nkv * a.hd;
    for (int t = int(sg); t < T; t += 8) {
        device const half* kr = a.Kc + base + ((ulong)t * a.nkv + kvh) * a.hd + lane * D;
        float s = 0.f;
        for (int d = 0; d < D; d++) s += qr[d] * float(kr[d]);
        s = simd_sum(s) * a.scale;
        const float mn = max(m, s);
        const float c = exp(m - mn), w = exp(s - mn);
        device const half* vr = a.Vc + base + ((ulong)t * a.nkv + kvh) * a.hd + lane * D;
        for (int d = 0; d < D; d++) acc[d] = acc[d] * c + w * float(vr[d]);
        l = l * c + w;
        m = mn;
    }
    threadgroup float sm[8], sl[8];
    threadgroup float sacc[8][512];
    if (lane == 0) {
        sm[sg] = m;
        sl[sg] = l;
    }
    for (int d = 0; d < D; d++) sacc[sg][lane * D + d] = acc[d];
    SYNC;
    float M = -INFINITY;
    for (int w = 0; w < 8; w++) M = max(M, sm[w]);
    float L = 0.f;
    for (int w = 0; w < 8; w++) L += sl[w] * (sm[w] == -INFINITY ? 0.f : exp(sm[w] - M));
    for (int i = int(tid); i < a.hd; i += int(bdim)) {
        float s = 0.f;
        for (int w = 0; w < 8; w++)
            if (sm[w] != -INFINITY) s += sacc[w][i] * exp(sm[w] - M);
        const float g = a.Qf[(ulong)e * a.ldq + (ulong)h * 2 * a.hd + a.hd + i];
        a.O[((ulong)e * a.nh + h) * a.hd + i] = s / L * sigm(g);
    }
}

// ---- TurboQuant 4-bit KV: random-sign Hadamard rotation + Lloyd-Max codes
constant float TQ_L4[16] = {-2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3881f, -0.1284f,
                            0.1284f,  0.3881f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f};
constant float TQ_T4[7] = {0.2582f, 0.5224f, 0.7996f, 1.0993f, 1.4371f, 1.8435f, 2.4008f};

// in-place normalised fast Walsh-Hadamard transform of buf[0..256) by 256 threads
inline void fwht256(threadgroup float* buf, uint tid) {
    const int i = int(tid);
    for (int h = 1; h < 256; h <<= 1) {
        SYNC;
        if ((i & h) == 0) {
            const float x = buf[i], y = buf[i + h];
            buf[i] = x + y;
            buf[i + h] = x - y;
        }
    }
    SYNC;
    buf[i] *= 0.0625f;
    SYNC;
}

// rotate x (thread i holds x_i) and quantize: 128 code bytes + f16 scale
inline void tq_store(float x, device const float* sgn, threadgroup float* buf, threadgroup float* red,
                     threadgroup uchar* codes_sm, device uchar* dst, device half* dsc, uint tid, uint nthr, uint lane,
                     uint sg) {
    const int i = int(tid);
    buf[i] = x * sgn[i];
    fwht256(buf, tid);
    const float y = buf[i];
    const float sig = sqrt(block_sum(y * y, tid, nthr, lane, sg, red) / 256.f) + 1e-20f;
    const float u = fabs(y) / sig;
    int c = 0;
    for (int k = 0; k < 7; k++) c += u > TQ_T4[k];
    const int idx = y < 0.f ? 7 - c : 8 + c;
    const float l = TQ_L4[idx];
    const float num = block_sum(y * l, tid, nthr, lane, sg, red);
    const float den = block_sum(l * l, tid, nthr, lane, sg, red);
    codes_sm[i] = (uchar)idx;
    SYNC;
    if (i < 128) dst[i] = codes_sm[2 * i] | (codes_sm[2 * i + 1] << 4);
    if (i == 0) *dsc = half(den > 0.f ? num / den : 0.f);
}

// attn_prep with a TurboQuant cache: q is rotated too (q.k is preserved).
// Kq/Vq: [slot][max_seq][nkv][128] bytes, Ks/Vs: [slot][max_seq][nkv] f16.
struct AttnPrepTqArgs {
    device const float* Qf;
    int ldq;
    device const float* Kx;
    device const float* Vx;
    int ldkv;
    device const int* slot;
    device const int* pos;
    device const float* qn;
    device const float* kn;
    device const float* inv_freq;
    int n_rot, nh, nkv, hd;
    float eps;
    device float* Q;
    device uchar* Kq;
    device half* Ks;
    device uchar* Vq;
    device half* Vs;
    int max_seq;
    device const float* sg;
};
kernel void attn_prep_tq(constant AttnPrepTqArgs& a [[buffer(0)]], TG_ARGS) {
    const int e = int(bid.x), h = int(bid.y), i = int(tid);  // 256 threads (hd == 256)
    threadgroup float buf[256], red[32];
    threadgroup uchar cs[256];
    const int p = a.pos[e];
    const float qv = norm_rope(a.Qf[(ulong)e * a.ldq + (ulong)h * 2 * a.hd + i], a.qn, a.inv_freq, a.n_rot, p, a.eps, a.hd, tid, bdim, lane, sg, buf, red);
    buf[i] = qv * a.sg[i];
    fwht256(buf, tid);
    a.Q[((ulong)e * a.nh + h) * a.hd + i] = buf[i];
    if (h < a.nkv) {
        const ulong rec = ((ulong)a.slot[e] * a.max_seq + p) * a.nkv + h;
        SYNC;
        const float kv = norm_rope(a.Kx[(ulong)e * a.ldkv + h * a.hd + i], a.kn, a.inv_freq, a.n_rot, p, a.eps, a.hd, tid, bdim, lane, sg, buf, red);
        tq_store(kv, a.sg, buf, red, cs, a.Kq + rec * 128, a.Ks + rec, tid, bdim, lane, sg);
        SYNC;
        tq_store(a.Vx[(ulong)e * a.ldkv + h * a.hd + i], a.sg, buf, red, cs, a.Vq + rec * 128, a.Vs + rec, tid, bdim, lane, sg);
    }
}

// O (rotated attention output, ungated) -> O = sign * H(O) * sigmoid(gate).
// Grid (n, nh), 256 threads.
struct UnrotArgs {
    device float* O;
    device const float* Qf;
    int ldq, nh;
    device const float* sg;
};
kernel void attn_unrot(constant UnrotArgs& a [[buffer(0)]], TG_ARGS) {
    const int e = int(bid.x), h = int(bid.y), i = int(tid);
    threadgroup float buf[256];
    device float* o = a.O + ((ulong)e * a.nh + h) * 256;
    buf[i] = o[i];
    fwht256(buf, tid);
    o[i] = buf[i] * a.sg[i] * sigm(a.Qf[(ulong)e * a.ldq + (ulong)h * 512 + 256 + i]);
}

// Attention over a slot's cache for the query tiles of the step (same
// interface as the CUDA tensor-core kernel): tile = up to 64/G consecutive
// entries of one sequence. Threadgroup = (tile, query head, token of the
// tile), 256 threads = 8 simdgroups taking keys round-robin, lane owns 8 of
// the 256 dims. Dense: keys 0..pos. Sparse (QSA): the tile's union of key
// groups L[tile][0..C) (4 keys each), masked per entry by its bitmap BM and
// causality. TurboQuant cache (Ksc != 0): 4-bit codes, rotated output left
// ungated for attn_unrot; f16 cache: gated output.
struct FaArgs {
    device const float* Q;
    device const uchar* Kc;
    device const uchar* Vc;
    device const int* slot;
    device const int* pos;
    int n, nh, nkv, max_seq;
    float scale;
    device const float* Qf;
    int ldq;
    device float* O;
    device const int* tiles;
    device const int* L;
    int lmax;
    device const int* C;
    device const uint* BM;
    int W;
    device const half* Ksc;
    device const half* Vsc;
};
kernel void attn_fa256(constant FaArgs& a [[buffer(0)]], TG_ARGS) {
    const int tile = int(bid.x), h = int(bid.y), z = int(bid.z);
    const int tok0 = a.tiles[2 * tile], cnt = a.tiles[2 * tile + 1];
    const int e = tok0 + z;
    if (z >= cnt || e >= a.n) return;
    const int G = a.nh / a.nkv, kvh = h / G;
    const int p = a.pos[e], s = a.slot[e];
    const bool tq = a.Ksc != nullptr;
    const bool sparse = a.L != nullptr;
    float qr[8], acc[8];
    {
        device const float* q = a.Q + ((ulong)e * a.nh + h) * 256 + lane * 8;
        for (int d = 0; d < 8; d++) {
            qr[d] = q[d] * a.scale;
            acc[d] = 0.f;
        }
    }
    const int nkeys = sparse ? a.C[tile] * 4 : p + 1;
    device const int* lst = sparse ? a.L + (ulong)tile * a.lmax : nullptr;
    device const uint* bm = sparse ? a.BM + (ulong)e * a.W : nullptr;
    float m = -INFINITY, l = 0.f;
    for (int j = int(sg); j < nkeys; j += 8) {
        const int kpos = sparse ? 4 * lst[j >> 2] + (j & 3) : j;
        if (kpos > p) continue;
        if (sparse) {
            const int grp = kpos >> 2;
            if (((bm[grp >> 5] >> (grp & 31)) & 1u) == 0u) continue;
        }
        float kv[8], vv[8];
        if (tq) {
            const ulong rec = ((ulong)s * a.max_seq + kpos) * a.nkv + kvh;
            const uint kc4 = *(device const uint*)(a.Kc + rec * 128 + lane * 4);
            const uint vc4 = *(device const uint*)(a.Vc + rec * 128 + lane * 4);
            const float ks = float(a.Ksc[rec]), vs = float(a.Vsc[rec]);
            for (int u = 0; u < 4; u++) {
                const uint kb = (kc4 >> (8 * u)) & 255u, vb = (vc4 >> (8 * u)) & 255u;
                kv[2 * u] = TQ_L4[kb & 15] * ks;
                kv[2 * u + 1] = TQ_L4[kb >> 4] * ks;
                vv[2 * u] = TQ_L4[vb & 15] * vs;
                vv[2 * u + 1] = TQ_L4[vb >> 4] * vs;
            }
        } else {
            const ulong off = (((ulong)s * a.max_seq + kpos) * a.nkv + kvh) * 256 + lane * 8;
            device const half* kh = (device const half*)a.Kc + off;
            device const half* vh = (device const half*)a.Vc + off;
            for (int d = 0; d < 8; d++) {
                kv[d] = float(kh[d]);
                vv[d] = float(vh[d]);
            }
        }
        float sc = 0.f;
        for (int d = 0; d < 8; d++) sc += qr[d] * kv[d];
        sc = simd_sum(sc);
        const float mn = max(m, sc);
        const float c = exp(m - mn), w = exp(sc - mn);
        for (int d = 0; d < 8; d++) acc[d] = acc[d] * c + w * vv[d];
        l = l * c + w;
        m = mn;
    }
    threadgroup float sm[8], sl[8];
    threadgroup float sacc[8][256];
    if (lane == 0) {
        sm[sg] = m;
        sl[sg] = l;
    }
    for (int d = 0; d < 8; d++) sacc[sg][lane * 8 + d] = acc[d];
    SYNC;
    float M = -INFINITY;
    for (int w = 0; w < 8; w++) M = max(M, sm[w]);
    float Lt = 0.f;
    for (int w = 0; w < 8; w++) Lt += sm[w] == -INFINITY ? 0.f : sl[w] * exp(sm[w] - M);
    const int i = int(tid);
    float o = 0.f;
    for (int w = 0; w < 8; w++)
        if (sm[w] != -INFINITY) o += sacc[w][i] * exp(sm[w] - M);
    o = Lt > 0.f ? o / Lt : 0.f;
    if (!tq) o *= sigm(a.Qf[(ulong)e * a.ldq + (ulong)h * 512 + 256 + i]);
    a.O[((ulong)e * a.nh + h) * 256 + i] = o;
}

// ---- GQA flash-decoding over the 4-bit (TQ) cache: one simdgroup per
// (single-token tile, KV head, key split z); the G = 8 query heads of the KV
// head are the rows of 8x8 simdgroup-matrix tiles, so each K/V byte is read
// once per token (not once per query head). Head dims are permuted so a
// lane's operands are contiguous bytes: for S = Q K^T, k-step s / B row m is
// dim m*32 + s (a lane's 32 dims of a key = 16 bytes); for O = P V the lane
// with column pair cp holds output dims cp*64 + 2f + {0, 1} of tile f (both
// nibbles of byte cp*32 + f). The K scale multiplies S columns, the V scale
// folds into P. Partials (m, l, O) per split go to `part`; attn_fd_comb
// merges them. Grid (n_tiles, nkv, FD_NS), 32 threads.
#define FD_NS 16
struct FdArgs {
    device const float* Q;
    device const uchar* Kc;
    device const uchar* Vc;
    device const int* slot;
    device const int* pos;
    int nh, nkv, max_seq;
    float scale;
    device const int* tiles;
    device const int* L;
    int lmax;
    device const int* C;
    device const uint* BM;
    int W;
    device const half* Ksc;
    device const half* Vsc;
    device float* part;
};
kernel void attn_fd(constant FdArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup half Qs[8 * 256];
    threadgroup float tq[16];
    const int tile = int(bid.x), kvh = int(bid.y), z = int(bid.z);
    const int e = a.tiles[2 * tile];
    const int p = a.pos[e], sl = a.slot[e];
    const bool sparse = a.L != nullptr;
    if (lane < 16) tq[lane] = TQ_L4[lane];
    // Qs[g][s*8 + m] = q[g][m*32 + s] * scale
    for (int i = int(lane); i < 8 * 256; i += 32) {
        const int g = i >> 8, d = i & 255;
        Qs[g * 256 + (d & 31) * 8 + (d >> 5)] = half(a.Q[((ulong)e * a.nh + kvh * 8 + g) * 256 + d] * a.scale);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const int fr = ((int(lane) >> 2) & 4) + ((int(lane) >> 1) & 3), cp = ((int(lane) >> 2) & 2) + (int(lane) & 1);
    const int nkeys = sparse ? a.C[tile] * 4 : p + 1;
    const int nblk = (nkeys + 7) / 8, per = (nblk + FD_NS - 1) / FD_NS;
    const int b0 = z * per, b1 = min(nblk, b0 + per);
    device const int* lst = sparse ? a.L + (ulong)tile * a.lmax : nullptr;
    device const uint* bm = sparse ? a.BM + (ulong)e * a.W : nullptr;
    const ulong base = (ulong)sl * a.max_seq;
    // key j of the list -> position, or -1 if not attended
    auto key = [&](int j) -> int {
        if (j >= nkeys) return -1;
        const int kp = sparse ? 4 * lst[j >> 2] + (j & 3) : j;
        if (kp > p) return -1;
        if (sparse) {
            const int grp = kp >> 2;
            if (((bm[grp >> 5] >> (grp & 31)) & 1u) == 0u) return -1;
        }
        return kp;
    };
    simdgroup_float8x8 acc[32];
    for (int f = 0; f < 32; f++) acc[f] = simdgroup_float8x8(0.f);
    float m = -INFINITY, l = 0.f;
    for (int b = b0; b < b1; b++) {
        const int j0 = b * 8;
        const int ka = key(j0 + 2 * cp), kb = key(j0 + 2 * cp + 1), kv = key(j0 + fr);
        const ulong ra = (base + (ka < 0 ? p : ka)) * a.nkv + kvh;
        const ulong rb = (base + (kb < 0 ? p : kb)) * a.nkv + kvh;
        const ulong rv = (base + (kv < 0 ? p : kv)) * a.nkv + kvh;
        const uint4 qa = *(device const uint4*)(a.Kc + ra * 128 + fr * 16);
        const uint4 qb = *(device const uint4*)(a.Kc + rb * 128 + fr * 16);
        // S = Q K^T (8 heads x 8 keys)
        simdgroup_float8x8 S = simdgroup_float8x8(0.f);
        for (int s = 0; s < 32; s++) {
            const uint wa = qa[s >> 3] >> (4 * (s & 7)), wb = qb[s >> 3] >> (4 * (s & 7));
            simdgroup_half8x8 kt, qf;
            FRAG(half, kt) = half2(tq[wa & 15u], tq[wb & 15u]);
            simdgroup_load(qf, Qs + s * 8, 256);
            simdgroup_multiply_accumulate(S, qf, kt, S);
        }
        float2 sc = float2(FRAG(float, S));
        sc.x = ka < 0 ? -INFINITY : sc.x * float(a.Ksc[ra]);
        sc.y = kb < 0 ? -INFINITY : sc.y * float(a.Ksc[rb]);
        float mx = max(sc.x, sc.y);
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 8));
        const float mn = max(m, mx);
        if (mn == -INFINITY) continue;  // uniform per row; rows differ only by heads
        const float c = exp(m - mn);
        const float p0 = exp(sc.x - mn), p1 = exp(sc.y - mn);
        float rs = p0 + p1;
        rs += simd_shuffle_xor(rs, 1);
        rs += simd_shuffle_xor(rs, 8);
        l = l * c + rs;
        m = mn;
        simdgroup_half8x8 P;
        FRAG(half, P) = half2(p0 * float(a.Vsc[ra]), p1 * float(a.Vsc[rb]));
        device const uint4* vp = (device const uint4*)(a.Vc + rv * 128 + cp * 32);
        const uint4 v0 = vp[0], v1 = vp[1];
        for (int f = 0; f < 32; f++) {
            const uint4 vv = f < 16 ? v0 : v1;
            const uint w = vv[(f >> 2) & 3] >> (8 * (f & 3));
            simdgroup_half8x8 vt;
            FRAG(half, vt) = half2(tq[w & 15u], tq[(w >> 4) & 15u]);
            FRAG(float, acc[f]) *= c;
            simdgroup_multiply_accumulate(acc[f], P, vt, acc[f]);
        }
    }
    // partial record: m[8], l[8], O[8][256] (natural dim order)
    device float* pr = a.part + (((ulong)tile * a.nkv + kvh) * FD_NS + z) * (16 + 8 * 256);
    if ((int(lane) & 9) == 0) {
        pr[fr] = m;
        pr[8 + fr] = l;
    }
    for (int f = 0; f < 32; f++) *(device float2*)(pr + 16 + fr * 256 + cp * 64 + 2 * f) = float2(FRAG(float, acc[f]));
}
// merge the FD_NS partials of each (tile, head): grid (n_tiles, nh), 256 threads
struct FdCombArgs {
    device const float* part;
    int nh, nkv;
    device const int* tiles;
    device float* O;
};
kernel void attn_fd_comb(constant FdCombArgs& a [[buffer(0)]], TG_ARGS) {
    const int nh = a.nh, nkv = a.nkv;
    device float* O = a.O;
    const int tile = int(bid.x), h = int(bid.y), G = nh / nkv, kvh = h / G, g = h % G;
    const int e = a.tiles[2 * tile];
    device const float* pr = a.part + ((ulong)tile * nkv + kvh) * FD_NS * (16 + 8 * 256);
    float M = -INFINITY;
    for (int z = 0; z < FD_NS; z++) M = max(M, pr[z * (16 + 8 * 256) + g]);
    float L = 0.f, o = 0.f;
    for (int z = 0; z < FD_NS; z++) {
        device const float* q = pr + z * (16 + 8 * 256);
        if (q[g] == -INFINITY) continue;
        const float w = exp(q[g] - M);
        L += q[8 + g] * w;
        o += q[16 + g * 256 + tid] * w;
    }
    O[((ulong)e * nh + h) * 256 + tid] = L > 0.f ? o / L : 0.f;
}

// ---- simdgroup-matrix flash attention (head_dim 256). One threadgroup per
// (tile, kv head), 16 simdgroups: pair (rg, rg+8) owns query rows
// r = rg*8 .. rg*8+7, row r = z*G + g (token z of the tile, query head
// kvh*G + g); within a pair simdgroup dh = sg/8 holds dims dh*128 .. +128 of
// Q and of the output, so neither spills registers. Per block of FA_KB keys
// (f16 in threadgroup memory; TQ codes dequantized on load) each half
// computes its partial Q K^T, the pair sums them through threadgroup
// memory, both run the same online softmax on their own accumulator
// elements (lane l holds row (l/4 & 4) + (l/2)%4, columns
// (l/4 & 2)*2 + (l%2)*2 + {0, 1}) and accumulate P V for their dims.
// Grid (n_tiles, nkv), 512 threads.
#define FA_KB 16
kernel void attn_fa_mma(constant FaArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup half KV[2 * FA_KB * 256];
    threadgroup float Sx[16][2][64];
    threadgroup half* Ks = KV;
    threadgroup half* Vs = KV + FA_KB * 256;
    const int tile = int(bid.x), kvh = int(bid.y);
    const int tok0 = a.tiles[2 * tile], cnt = a.tiles[2 * tile + 1];
    const int G = a.nh / a.nkv;
    const bool tq = a.Ksc != nullptr;
    const bool sparse = a.L != nullptr;
    const int s = a.slot[tok0];
    const int rg = int(sg) & 7, dh = int(sg) >> 3, dbase = dh * 128;
    const int qid = int(lane) >> 2;
    const int fm = (qid & 4) + ((int(lane) >> 1) & 3);
    const int fn = (qid & 2) * 2 + (int(lane) & 1) * 2;
    const int r = rg * 8 + fm;
    const int z = r / G, hq = kvh * G + r % G;
    const bool live = z < cnt;
    const int e = tok0 + min(z, cnt - 1);
    const int p = live ? a.pos[e] : -1;
    const bool active = rg * 8 < cnt * G;  // any live row in this pair
    // Q * scale -> f16 registers (own 128 dims), staged through KV 64 dims at a time
    simdgroup_half8x8 qm[16];
    {
        threadgroup half* qst = KV + sg * 8 * 64;
        const int rr = int(lane) >> 2, d0 = (int(lane) & 3) * 16;
        const int r2 = rg * 8 + rr, z2 = r2 / G, h2 = kvh * G + r2 % G;
        device const float* q = a.Q + ((ulong)(tok0 + min(z2, cnt - 1)) * a.nh + h2) * 256 + dbase + d0;
        for (int qq = 0; qq < 2; qq++) {
            for (int d = 0; d < 16; d++) qst[rr * 64 + d0 + d] = half(z2 < cnt ? q[qq * 64 + d] * a.scale : 0.f);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = 0; j < 8; j++) simdgroup_load(qm[qq * 8 + j], qst + j * 8, 64);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    SYNC;
    simdgroup_float8x8 om[16];
    for (int j = 0; j < 16; j++) om[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    float m = -INFINITY, l = 0.f;
    const int pmax = a.pos[tok0 + cnt - 1];
    const int nkeys = sparse ? a.C[tile] * 4 : pmax + 1;
    device const int* lst = sparse ? a.L + (ulong)tile * a.lmax : nullptr;
    device const uint* bm = sparse ? a.BM + (ulong)e * a.W : nullptr;
    for (int j0 = 0; j0 < nkeys; j0 += FA_KB) {
        {
            // 512 threads: key tid/32, 8 dims each
            const int kk = int(tid) >> 5, d0 = (int(tid) & 31) * 8;
            const int j = j0 + kk;
            const int kpos = j < nkeys ? (sparse ? 4 * lst[j >> 2] + (j & 3) : j) : -1;
            threadgroup half* kd = Ks + kk * 256 + d0;
            threadgroup half* vd = Vs + kk * 256 + d0;
            if (kpos >= 0 && kpos <= pmax) {
                const ulong rec = ((ulong)s * a.max_seq + kpos) * a.nkv + kvh;
                if (tq) {
                    const uint kc = *(device const uint*)(a.Kc + rec * 128 + d0 / 2);
                    const uint vc = *(device const uint*)(a.Vc + rec * 128 + d0 / 2);
                    const float ksc = float(a.Ksc[rec]), vsc = float(a.Vsc[rec]);
                    for (int u = 0; u < 4; u++) {
                        const uint kb = (kc >> (8 * u)) & 255u, vb = (vc >> (8 * u)) & 255u;
                        kd[2 * u] = half(TQ_L4[kb & 15] * ksc);
                        kd[2 * u + 1] = half(TQ_L4[kb >> 4] * ksc);
                        vd[2 * u] = half(TQ_L4[vb & 15] * vsc);
                        vd[2 * u + 1] = half(TQ_L4[vb >> 4] * vsc);
                    }
                } else {
                    device const half4* kh = (device const half4*)((device const half*)a.Kc + rec * 256 + d0);
                    device const half4* vh = (device const half4*)((device const half*)a.Vc + rec * 256 + d0);
                    for (int u = 0; u < 2; u++) {
                        *(threadgroup half4*)(kd + 4 * u) = kh[u];
                        *(threadgroup half4*)(vd + 4 * u) = vh[u];
                    }
                }
            } else {
                for (int u = 0; u < 2; u++) {
                    *(threadgroup half4*)(kd + 4 * u) = half4(0.h);
                    *(threadgroup half4*)(vd + 4 * u) = half4(0.h);
                }
            }
        }
        SYNC;
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        if (active) {
            for (int dj = 0; dj < 16; dj++) {
                simdgroup_half8x8 k0, k1;
                simdgroup_load(k0, Ks + dbase + dj * 8, 256, ulong2(0, 0), true);
                simdgroup_load(k1, Ks + 8 * 256 + dbase + dj * 8, 256, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, qm[dj], k0, s0);
                simdgroup_multiply_accumulate(s1, qm[dj], k1, s1);
            }
            simdgroup_store(s0, &Sx[sg][0][0], 8);
            simdgroup_store(s1, &Sx[sg][1][0], 8);
        }
        SYNC;
        if (active) {
            // full scores = own partial + the partner's
            const int pr = int(sg) ^ 8;
            simdgroup_float8x8 t0, t1;
            simdgroup_load(t0, &Sx[pr][0][0], 8);
            simdgroup_load(t1, &Sx[pr][1][0], 8);
            const float2 e0 = FRAG(float, s0) + FRAG(float, t0), e1 = FRAG(float, s1) + FRAG(float, t1);
            float v[4] = {e0.x, e0.y, e1.x, e1.y};
            const int cols[4] = {fn, fn + 1, 8 + fn, 9 + fn};
            float mx = -INFINITY;
            for (int c = 0; c < 4; c++) {
                const int j = j0 + cols[c];
                bool ok = live && j < nkeys;
                if (ok) {
                    const int kpos = sparse ? 4 * lst[j >> 2] + (j & 3) : j;
                    ok = kpos <= p;
                    if (ok && sparse) {
                        const int grp = kpos >> 2;
                        ok = ((bm[grp >> 5] >> (grp & 31)) & 1u) != 0u;
                    }
                }
                if (!ok) v[c] = -INFINITY;
                mx = max(mx, v[c]);
            }
            mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
            const float mn = max(m, mx);
            const float corr = mn == -INFINITY ? 1.f : exp(m - mn);
            float ps = 0.f;
            for (int c = 0; c < 4; c++) {
                v[c] = v[c] == -INFINITY ? 0.f : exp(v[c] - mn);
                ps += v[c];
            }
            ps += simd_shuffle_xor(ps, ushort(1));
            ps += simd_shuffle_xor(ps, ushort(8));
            l = l * corr + ps;
            m = mn;
            simdgroup_half8x8 p0, p1;
            FRAG(half, p0) = half2(half(v[0]), half(v[1]));
            FRAG(half, p1) = half2(half(v[2]), half(v[3]));
            for (int dj = 0; dj < 16; dj++) {
                FRAG(float, om[dj]) *= corr;
                simdgroup_half8x8 v0, v1;
                simdgroup_load(v0, Vs + dbase + dj * 8, 256);
                simdgroup_load(v1, Vs + 8 * 256 + dbase + dj * 8, 256);
                simdgroup_multiply_accumulate(om[dj], p0, v0, om[dj]);
                simdgroup_multiply_accumulate(om[dj], p1, v1, om[dj]);
            }
        }
        SYNC;
    }
    if (live) {
        const float inv = l > 0.f ? 1.f / l : 0.f;
        device float* o = a.O + ((ulong)e * a.nh + hq) * 256 + dbase;
        device const float* gq = a.Qf + (ulong)e * a.ldq + (ulong)hq * 512 + 256 + dbase;
        for (int dj = 0; dj < 16; dj++) {
            const float2 ov = FRAG(float, om[dj]) * inv;
            for (int i = 0; i < 2; i++) {
                const int d = dj * 8 + fn + i;
                o[d] = tq ? ov[i] : ov[i] * sigm(gq[d]);
            }
        }
    }
}

// ---- QSA sparse attention (indexer over pools of 4 cells, top-k pools + tail)

// Per entry: QI[e][h] = rope(rmsnorm(QIraw[e][h]) * qn) for the 4 indexer
// heads, and, for each entry that completes a pool (pos%4==3), the pooled
// key rope(rmsnorm(mean of the 4 raw keys) * kn) at the pool's first
// position. Raw keys of earlier steps come from the ring [slot][4][128].
// Grid (n), 128 threads.
struct QsaPrepArgs {
    device const float* QIraw;
    device const float* KR;
    device const int* slot;
    device const int* pos;
    int n_head_i;
    device const float* qn;
    device const float* kn;
    device const float* inv_freq;
    int n_rot;
    float eps;
    device const float* ring;
    device float* QI;
    device half* pooled;
    int max_pool;
};
kernel void qsa_prep(constant QsaPrepArgs& a [[buffer(0)]], TG_ARGS) {
    const int e = int(bid.x), i = int(tid);
    threadgroup float buf[128], red[32];
    const int p = a.pos[e];
    for (int h = 0; h < a.n_head_i; h++) {
        const float v = norm_rope(a.QIraw[((ulong)e * a.n_head_i + h) * 128 + i], a.qn, a.inv_freq, a.n_rot, p, a.eps, 128, tid, bdim, lane, sg, buf, red);
        a.QI[((ulong)e * a.n_head_i + h) * 128 + i] = v;
    }
    if ((p & 3) != 3) return;
    const int s = a.slot[e];
    float acc = 0.f;
    for (int m = 0; m < 4; m++) {
        const int q = p - m, ee = e - m;
        if (ee >= 0 && a.slot[ee] == s && a.pos[ee] == q)
            acc += a.KR[(ulong)ee * 128 + i];
        else
            acc += a.ring[((ulong)s * 4 + (q & 3)) * 128 + i];
    }
    const float v = norm_rope(acc * 0.25f, a.kn, a.inv_freq, a.n_rot, p - 3, a.eps, 128, tid, bdim, lane, sg, buf, red);
    a.pooled[((ulong)s * a.max_pool + (p >> 2)) * 128 + i] = half(v);
}

// Keep the raw indexer keys of each slot's last positions. Grid (n), 128.
struct QsaRingArgs {
    device const float* KR;
    device const int* slot;
    device const int* pos;
    int n;
    device float* ring;
};
kernel void qsa_ring(constant QsaRingArgs& a [[buffer(0)]], TG_ARGS) {
    const int e = int(bid.x), i = int(tid);
    const int s = a.slot[e], p = a.pos[e];
    if (e + 4 < a.n && a.slot[e + 4] == s && a.pos[e + 4] == p + 4) return;  // a later entry owns this cell
    a.ring[((ulong)s * 4 + (p & 3)) * 128 + i] = a.KR[(ulong)e * 128 + i];
}

// S[e][g] = sum_h relu(QI[e][h] . pooled[slot][g]) / sqrt(128) for visible
// pools g < (pos+1)/4. 256 threads = 8 entries x 64 pools (2 entries per
// thread). Grid (ceil(n/8), ceil(max_vis/64)).
struct QsaScoreArgs {
    device const float* QI;
    device const half* pooled;
    device const int* slot;
    device const int* pos;
    int n, max_pool;
    device float* S;
    int lds;
};
kernel void qsa_score(constant QsaScoreArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float qs[8][512];
    threadgroup half ks[64][128];
    const int e0 = int(bid.x) * 8, g0 = int(bid.y) * 64, t = int(tid);
    const int s = a.slot[min(e0, a.n - 1)];
    for (int i = t; i < 8 * 512; i += 256) {
        const int ee = e0 + i / 512;
        qs[i / 512][i % 512] = ee < a.n ? a.QI[(ulong)ee * 512 + i % 512] : 0.f;
    }
    for (int i = t; i < 64 * 128; i += 256) {
        const int g = g0 + i / 128;
        ks[i / 128][i % 128] = g < a.max_pool ? a.pooled[((ulong)s * a.max_pool + g) * 128 + i % 128] : half(0.f);
    }
    SYNC;
    const int j = t & 63, eb = (t >> 6) * 2, g = g0 + j;
    for (int u = 0; u < 2; u++) {
        const int ee = e0 + eb + u;
        if (ee >= a.n) continue;
        const int nv = (a.pos[ee] + 1) >> 2;
        if (g >= nv) continue;
        float tot = 0.f;
        if (a.slot[ee] == s) {
            for (int h = 0; h < 4; h++) {
                float d = 0.f;
                for (int k = 0; k < 128; k++) d += qs[eb + u][h * 128 + k] * float(ks[j][k]);
                tot += max(d, 0.f);
            }
        } else {
            device const half* kr = a.pooled + ((ulong)a.slot[ee] * a.max_pool + g) * 128;
            for (int h = 0; h < 4; h++) {
                float d = 0.f;
                for (int k = 0; k < 128; k++) d += qs[eb + u][h * 128 + k] * float(kr[k]);
                tot += max(d, 0.f);
            }
        }
        a.S[(ulong)ee * a.lds + g] = tot * 0.08838834764831845f;
    }
}

// Per entry: bitmap BM[e][W] of key groups to attend: the top `topk`
// visible pools by score (all when there are at most topk) plus the entry's
// own incomplete group. Radix select on the (non-negative) float bits.
// Grid (n), 256 threads.
struct QsaTopkArgs {
    device const float* S;
    int lds;
    device const int* pos;
    int topk;
    device atomic_uint* BM;
    int W;
};
kernel void qsa_topk(constant QsaTopkArgs& a [[buffer(0)]], TG_ARGS) {
    const int e = int(bid.x), t = int(tid);
    const int p = a.pos[e], nv = (p + 1) >> 2;
    device atomic_uint* bm = a.BM + (ulong)e * a.W;
    const int own = p >> 2;
    threadgroup atomic_uint hist[256];
    threadgroup uint prefix, want;
    threadgroup atomic_uint cnt_eq;
    for (int w = t; w < a.W; w += 256) atomic_store_explicit(&bm[w], 0u, memory_order_relaxed);
    SYNC_ALL;
    device const float* s = a.S + (ulong)e * a.lds;
    if (nv <= a.topk) {
        for (int w = t; w < a.W; w += 256) {
            const int lo = w * 32;
            uint m = 0u;
            if (lo + 32 <= nv) m = 0xffffffffu;
            else if (lo < nv) m = (1u << (nv - lo)) - 1u;
            atomic_store_explicit(&bm[w], m, memory_order_relaxed);
        }
    } else {
        if (t == 0) {
            prefix = 0u;
            want = uint(a.topk);
        }
        SYNC;
        for (int shift = 24; shift >= 0; shift -= 8) {
            atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
            SYNC;
            const uint hmask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            const uint pf = prefix;
            for (int g = t; g < nv; g += 256) {
                const uint u = as_type<uint>(s[g]);
                if ((u & hmask) == (pf & hmask)) atomic_fetch_add_explicit(&hist[(u >> shift) & 255], 1u, memory_order_relaxed);
            }
            SYNC;
            if (t == 0) {
                uint acc = 0;
                int b = 255;
                for (; b > 0; b--) {
                    const uint hb = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + hb >= want) break;
                    acc += hb;
                }
                prefix |= uint(b) << shift;
                want -= acc;
            }
            SYNC;
        }
        if (t == 0) atomic_store_explicit(&cnt_eq, 0u, memory_order_relaxed);
        SYNC;
        const uint thr = prefix, wnt = want;
        for (int g = t; g < nv; g += 256) {
            const uint u = as_type<uint>(s[g]);
            bool take = u > thr;
            if (u == thr) take = atomic_fetch_add_explicit(&cnt_eq, 1u, memory_order_relaxed) < wnt;
            if (take) atomic_fetch_or_explicit(&bm[g >> 5], 1u << (g & 31), memory_order_relaxed);
        }
    }
    SYNC_ALL;
    if (t == 0 && (p & 3) != 3) atomic_fetch_or_explicit(&bm[own >> 5], 1u << (own & 31), memory_order_relaxed);
}

// Per attention tile (consecutive entries of one sequence): sorted union of
// their key groups -> L[tile][...] and C[tile]. Grid (n_tiles), 256 threads.
struct QsaUnionArgs {
    device const uint* BM;
    int W;
    device const int* tiles;
    device int* L;
    int lmax;
    device int* C;
};
kernel void qsa_union(constant QsaUnionArgs& a [[buffer(0)]], TG_ARGS) {
    const int tile = int(bid.x), t = int(tid);
    const int e0 = a.tiles[2 * tile], e1 = e0 + a.tiles[2 * tile + 1];
    threadgroup int base;
    threadgroup int wc[8];
    if (t == 0) base = 0;
    SYNC;
    device int* l = a.L + (ulong)tile * a.lmax;
    for (int w0 = 0; w0 < a.W; w0 += 256) {
        const int w = w0 + t;
        uint m = 0u;
        if (w < a.W)
            for (int e = e0; e < e1; e++) m |= a.BM[(ulong)e * a.W + w];
        const int c = int(popcount(m));
        const int x = simd_prefix_inclusive_sum(c);
        if (lane == 31) wc[sg] = x;
        SYNC;
        int off = base;
        for (int i = 0; i < int(sg); i++) off += wc[i];
        off += x - c;
        while (m) {
            const int b = int(ctz(m));
            m &= m - 1;
            l[off++] = w * 32 + b;
        }
        SYNC;
        if (t == 255) base = off;
        SYNC;
    }
    if (t == 0) a.C[tile] = base;
}

// ---- PLE

// Per entry: key_s = rmsnorm(KEY[e][s]) * nk_s; q_s = rmsnorm(RES[e][s]) * nq_s;
// score_s = <key_s, q_s>/sqrt(h); gate_s = sigmoid(sign(score)*sqrt(max(|score|,1e-6)));
// G[e][s][d] = VAL[e][d] * gate_s; NG = rmsnorm(G[e][s]) * nc_s.
struct PleGateArgs {
    device const float* KEY;
    device const float* RES;
    device const float* VAL;
    device const float* nk;
    device const float* nq;
    device const float* nc;
    device float* G;
    device float* NG;
    int h, hc;
    float eps;
};
kernel void ple_gate(constant PleGateArgs& a [[buffer(0)]], TG_ARGS) {
    const int e = int(bid.x);
    threadgroup float red[32];
    const int h = a.h;
    const ulong eo = (ulong)e * h * a.hc;
    for (int s = 0; s < a.hc; s++) {
        device const float* k = a.KEY + eo + (ulong)s * h;
        device const float* r = a.RES + eo + (ulong)s * h;
        float kk = 0.f, rr = 0.f;
        for (int d = int(tid); d < h; d += int(bdim)) {
            kk += k[d] * k[d];
            rr += r[d] * r[d];
        }
        const float ks = rsqrt(block_sum(kk, tid, bdim, lane, sg, red) / h + a.eps);
        const float rs = rsqrt(block_sum(rr, tid, bdim, lane, sg, red) / h + a.eps);
        float dt = 0.f;
        for (int d = int(tid); d < h; d += int(bdim)) dt += (k[d] * ks * a.nk[s * h + d]) * (r[d] * rs * a.nq[s * h + d]);
        const float sc = block_sum(dt, tid, bdim, lane, sg, red) * rsqrt((float)h);
        const float sgn = sc > 0.f ? 1.f : (sc < 0.f ? -1.f : 0.f);
        const float gt = sigm(sgn * sqrt(max(fabs(sc), 1e-6f)));
        float gg = 0.f;
        for (int d = int(tid); d < h; d += int(bdim)) {
            const float v = a.VAL[(ulong)e * h + d] * gt;
            a.G[eo + (ulong)s * h + d] = v;
            gg += v * v;
        }
        const float gs = rsqrt(block_sum(gg, tid, bdim, lane, sg, red) / h + a.eps);
        for (int d = int(tid); d < h; d += int(bdim)) a.NG[eo + (ulong)s * h + d] = a.G[eo + (ulong)s * h + d] * gs * a.nc[s * h + d];
    }
}

// Dilated causal depthwise conv over NG with per-slot history [hist][hcd]
// (oldest first); RES += G + silu(conv). Grid: (ceil(hcd/256), n_runs).
struct PleConvArgs {
    device const float* NG;
    device const float* G;
    device float* RES;
    device const int* runs;
    device float* hist_all;
    int hcd;
    device const float* cw;
    int K, dil;
};
kernel void ple_conv(constant PleConvArgs& a [[buffer(0)]], TG_ARGS) {
    const int ch = int(bid.x) * int(bdim) + int(tid);
    if (ch >= a.hcd) return;
    const int K = a.K, dil = a.dil;
    const int slot = a.runs[3 * bid.y], e0 = a.runs[3 * bid.y + 1], cnt = a.runs[3 * bid.y + 2];
    const int hist = (K - 1) * dil;
    device float* hb = a.hist_all + (ulong)slot * hist * a.hcd;
    float w[8];
    for (int i = 0; i < K; i++) w[i] = a.cw[ch * K + i];
    float hv[32];
    for (int i = 0; i < hist; i++) hv[i] = hb[(ulong)i * a.hcd + ch];
    for (int e = e0; e < e0 + cnt; e++) {
        const float x = a.NG[(ulong)e * a.hcd + ch];
        float s = w[K - 1] * x;
        for (int k = 0; k < K - 1; k++) s += w[k] * hv[hist - (K - 1 - k) * dil];
        a.RES[(ulong)e * a.hcd + ch] += a.G[(ulong)e * a.hcd + ch] + siluf(s);
        for (int i = 0; i + 1 < hist; i++) hv[i] = hv[i + 1];
        if (hist > 0) hv[hist - 1] = x;
    }
    for (int i = 0; i < hist; i++) hb[(ulong)i * a.hcd + ch] = hv[i];
}

// ---- MoE routing on the GPU (unified memory: no host round trip)

// Per token: softmax over the router logits, top-k experts, weights
// renormalised over the selection. sel[t*topk+k] = expert, pw = weight,
// pidx = pair index (identity). Grid (n), 256 threads.
struct MoeRouteArgs {
    device const float* L;
    int ne, topk;
    device int* sel;
    device float* pw;
    device int* pidx;
};
kernel void moe_route(constant MoeRouteArgs& a [[buffer(0)]], TG_ARGS) {
    const int t = int(bid.x);
    device const float* l = a.L + (ulong)t * a.ne;
    threadgroup float rv[8];
    threadgroup int ri[8];
    threadgroup float bc;
    threadgroup int be;
    threadgroup float vals[64];
    // max for a stable softmax
    float mx = -INFINITY;
    for (int e = int(tid); e < a.ne; e += int(bdim)) mx = max(mx, l[e]);
    mx = simd_max(mx);
    if (lane == 0) rv[sg] = mx;
    SYNC;
    if (tid == 0) {
        float m = rv[0];
        for (uint w = 1; w < bdim / 32; w++) m = max(m, rv[w]);
        bc = m;
    }
    SYNC;
    mx = bc;
    // each thread keeps its experts' probabilities (ne <= 4 * bdim)
    float pv[4];
    int taken = 0;
    for (int q = 0; q < 4; q++) {
        const int e = int(tid) + q * int(bdim);
        pv[q] = e < a.ne ? precise::exp(l[e] - mx) : -1.f;
    }
    float sum = 0.f;
    for (int k = 0; k < a.topk; k++) {
        float bv = -1.f;
        int bi = 0x7fffffff;
        for (int q = 0; q < 4; q++) {
            const int e = int(tid) + q * int(bdim);
            if (!((taken >> q) & 1) && (pv[q] > bv || (pv[q] == bv && e < bi))) {
                bv = pv[q];
                bi = e;
            }
        }
        // simdgroup argmax (ties -> lower index)
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_xor(bv, ushort(o));
            const int oi = simd_shuffle_xor(bi, ushort(o));
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            rv[sg] = bv;
            ri[sg] = bi;
        }
        SYNC;
        if (tid == 0) {
            float v = rv[0];
            int i = ri[0];
            for (uint w = 1; w < bdim / 32; w++)
                if (rv[w] > v || (rv[w] == v && ri[w] < i)) {
                    v = rv[w];
                    i = ri[w];
                }
            be = i;
            bc = v;
            vals[k] = v;
            a.sel[t * a.topk + k] = i;
            a.pidx[t * a.topk + k] = t * a.topk + k;
        }
        SYNC;
        const int win = be;
        sum += bc;
        if (win % int(bdim) == int(tid)) taken |= 1 << (win / int(bdim));
        SYNC;
    }
    if (int(tid) < a.topk) a.pw[t * a.topk + int(tid)] = vals[tid] / sum;
}

// Group the P = n*topk (token, expert) pairs by expert into groups of S
// slots: group g gets weight pointers (gate, up, down) of its expert, slot
// i = g*S+j the token (xr), its compacted activation row (cr = i) and its
// pair (pr); empty slots -1; *ng = number of groups. One threadgroup.
struct MoeGroupArgs {
    device const int* sel;
    int P, ne, S, topk, gmax;
    ulong gbase, ubase, dbase, gstride, dstride;
    device ulong* wg;
    device ulong* wu;
    device ulong* wd;
    device int* xr;
    device int* cr;
    device int* pr;
    device int* ng;
    device int* rk;  // scratch: rank of each pair within its expert
};
kernel void moe_group(constant MoeGroupArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup atomic_int cnt[1024];
    threadgroup int goff[1024];
    device int* rk = a.rk;
    for (int e = int(tid); e < a.ne; e += int(bdim)) atomic_store_explicit(&cnt[e], 0, memory_order_relaxed);
    for (int i = int(tid); i < a.gmax * a.S; i += int(bdim)) {
        a.xr[i] = -1;
        a.cr[i] = -1;
        a.pr[i] = -1;
    }
    SYNC_ALL;
    for (int p = int(tid); p < a.P; p += int(bdim)) rk[p] = atomic_fetch_add_explicit(&cnt[a.sel[p]], 1, memory_order_relaxed);
    SYNC_ALL;
    {
        // group offsets: exclusive prefix sum of ceil(count / S) over experts
        // (ne <= bdim = 1024: one expert per thread)
        threadgroup int wsum[32];
        const int e = int(tid);
        const int c = e < a.ne ? (atomic_load_explicit(&cnt[e], memory_order_relaxed) + a.S - 1) / a.S : 0;
        const int ex = simd_prefix_exclusive_sum(c);
        if (lane == 31) wsum[sg] = ex + c;
        SYNC;
        if (sg == 0) {
            const int nsg = int(bdim) / 32;
            const int v = int(lane) < nsg ? wsum[lane] : 0;
            const int ex2 = simd_prefix_exclusive_sum(v);
            if (int(lane) < nsg) wsum[lane] = ex2;
            if (int(lane) == nsg - 1) *a.ng = ex2 + v;
        }
        SYNC;
        if (e < a.ne) goff[e] = ex + wsum[sg];
        SYNC;
    }
    for (int e = int(tid); e < a.ne; e += int(bdim)) {
        const int ngr = (atomic_load_explicit(&cnt[e], memory_order_relaxed) + a.S - 1) / a.S;
        for (int q = 0; q < ngr; q++) {
            const int g = goff[e] + q;
            a.wg[g] = a.gbase + (ulong)e * a.gstride;
            a.wu[g] = a.ubase + (ulong)e * a.gstride;
            a.wd[g] = a.dbase + (ulong)e * a.dstride;
        }
    }
    for (int p = int(tid); p < a.P; p += int(bdim)) {
        const int e = a.sel[p], r = int(rk[p]);
        const int i = (goff[e] + r / a.S) * a.S + r % a.S;
        a.xr[i] = p / a.topk;
        a.cr[i] = i;
        a.pr[i] = p;
    }
}

// ---- peak simdgroup-MMA throughput probe (gkt peak=1): every simdgroup runs
// iters x 16 independent 8x8x8 MMAs on register operands.
struct PeakArgs {
    device float* out;
    int iters;
};
kernel void mma_peak_h(constant PeakArgs& a [[buffer(0)]], TG_ARGS) {
    simdgroup_half8x8 x = make_filled_simdgroup_matrix<half, 8, 8>(half(0.001h * float(lane)));
    simdgroup_half8x8 y = make_filled_simdgroup_matrix<half, 8, 8>(half(0.002h));
    simdgroup_float8x8 c[16];
    for (int i = 0; i < 16; i++) c[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (int it = 0; it < a.iters; it++)
        for (int i = 0; i < 16; i++) simdgroup_multiply_accumulate(c[i], x, y, c[i]);
    float s = 0.f;
    for (int i = 0; i < 16; i++) s += FRAG(float, c[i]).x;
    if (s == 12345.f) a.out[tid] = s;
}
kernel void mma_peak_f(constant PeakArgs& a [[buffer(0)]], TG_ARGS) {
    simdgroup_float8x8 x = make_filled_simdgroup_matrix<float, 8, 8>(0.001f * float(lane));
    simdgroup_float8x8 y = make_filled_simdgroup_matrix<float, 8, 8>(0.002f);
    simdgroup_float8x8 c[16];
    for (int i = 0; i < 16; i++) c[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (int it = 0; it < a.iters; it++)
        for (int i = 0; i < 16; i++) simdgroup_multiply_accumulate(c[i], x, y, c[i]);
    float s = 0.f;
    for (int i = 0; i < 16; i++) s += FRAG(float, c[i]).x;
    if (s == 12345.f) a.out[tid] = s;
}
