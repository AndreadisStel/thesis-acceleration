#define D 16
#define MAX_L 32
#define PAD 17   // row stride in shared memory: one thread per row reads without bank conflicts

__device__ __forceinline__ float uniform01(unsigned seed, unsigned idx) {
    unsigned x = idx * 0x9E3779B9u ^ seed;
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return (x >> 8) * (1.0f / 16777216.0f);
}

// Warp-cooperative copy of an [L, D] tile: neighbouring lanes touch neighbouring
// floats in global memory (two 64-byte rows per instruction), whatever the row stride.
__device__ __forceinline__ void load_rows(float* dst, const float* src, int row_stride, int L, int lane) {
    for (int idx = lane; idx < L * D; idx += 32) {
        const int r = idx / D, d = idx % D;
        dst[r * PAD + d] = src[r * row_stride + d];
    }
}

__device__ __forceinline__ void store_rows(float* dst, int row_stride, const float* src, int L, int lane) {
    for (int idx = lane; idx < L * D; idx += 32) {
        const int r = idx / D, d = idx % D;
        dst[r * row_stride + d] = src[r * PAD + d];
    }
}

extern "C" __global__ void attn_fwd(
    const float* Q, const float* K, const float* V, float* O, float* LSE, const int* SEED,
    int NH, int H, int L,
    int sqn, int sqh, int sql, int skn, int skh, int skl, int svn, int svh, int svl,
    int son, int soh, int sol,
    double scale_d, double p_drop_d)
{
    extern __shared__ float smem[];
    const int lane = threadIdx.x, w = threadIdx.y;
    const int seq = blockIdx.x * blockDim.y + w;
    if (seq >= NH) return;   // whole warp
    const int n = seq / H, h = seq % H;
    const float scale = (float)scale_d, p_drop = (float)p_drop_d;
    float* Qs = smem + w * 3 * L * PAD;   // reused for the output rows
    float* Ks = Qs + L * PAD;
    float* Vs = Ks + L * PAD;

    load_rows(Qs, Q + n * sqn + h * sqh, sql, L, lane);
    load_rows(Ks, K + n * skn + h * skh, skl, L, lane);
    load_rows(Vs, V + n * svn + h * svh, svl, L, lane);
    __syncwarp();

    if (lane < L) {
        float q[D];
        #pragma unroll
        for (int d = 0; d < D; d++) q[d] = Qs[lane * PAD + d] * scale;

        float s[MAX_L];
        float m = __int_as_float(0xff800000);  // -inf
        #pragma unroll
        for (int j = 0; j < MAX_L; j++) {
            if (j < L) {
                float a = 0.f;
                #pragma unroll
                for (int d = 0; d < D; d++) a += q[d] * Ks[j * PAD + d];
                s[j] = a;
                m = fmaxf(m, a);
            }
        }

        const unsigned seed = (unsigned)SEED[0];
        const unsigned base = (unsigned)seq * L * L + lane * L;
        const float inv_keep = 1.f / (1.f - p_drop);
        float z = 0.f, o[D];
        #pragma unroll
        for (int d = 0; d < D; d++) o[d] = 0.f;
        #pragma unroll
        for (int j = 0; j < MAX_L; j++) {
            if (j < L) {
                float e = expf(s[j] - m);
                z += e;  // normaliser uses the probabilities before dropout
                if (p_drop > 0.f) e = uniform01(seed, base + j) >= p_drop ? e * inv_keep : 0.f;
                #pragma unroll
                for (int d = 0; d < D; d++) o[d] += e * Vs[j * PAD + d];
            }
        }
        const float inv_z = 1.f / z;
        #pragma unroll
        for (int d = 0; d < D; d++) Qs[lane * PAD + d] = o[d] * inv_z;   // own row only
        LSE[seq * L + lane] = m + logf(z);
    }
    __syncwarp();
    store_rows(O + n * son + h * soh, sol, Qs, L, lane);
}

extern "C" __global__ void attn_bwd(
    const float* Q, const float* K, const float* V, const float* O, const float* DO,
    const float* LSE, float* DQ, float* DK, float* DV, const int* SEED,
    int NH, int H, int L,
    int sqn, int sqh, int sql, int skn, int skh, int skl, int svn, int svh, int svl,
    int son, int soh, int sol, int sdn, int sdh, int sdl, int sgn, int sgh, int sgl,
    double scale_d, double p_drop_d)
{
    extern __shared__ float smem[];
    const int lane = threadIdx.x, w = threadIdx.y;
    const int seq = blockIdx.x * blockDim.y + w;
    if (seq >= NH) return;   // whole warp
    const int n = seq / H, h = seq % H;
    const float scale = (float)scale_d, p_drop = (float)p_drop_d;
    float* Qs = smem + w * (5 * L * PAD + 2 * L);
    float* Ks = Qs + L * PAD;                        // reused for dk
    float* Vs = Ks + L * PAD;                        // reused for dv
    float* DOs = Vs + L * PAD;
    float* Os = DOs + L * PAD;                       // reused for dq
    float* lse_s = Os + L * PAD;
    float* delta_s = lse_s + L;

    load_rows(Qs, Q + n * sqn + h * sqh, sql, L, lane);
    load_rows(Ks, K + n * skn + h * skh, skl, L, lane);
    load_rows(Vs, V + n * svn + h * svh, svl, L, lane);
    load_rows(DOs, DO + n * sdn + h * sdh, sdl, L, lane);
    load_rows(Os, O + n * son + h * soh, sol, L, lane);
    if (lane < L) lse_s[lane] = LSE[seq * L + lane];
    __syncwarp();
    if (lane < L) {
        float delta = 0.f;
        #pragma unroll
        for (int d = 0; d < D; d++) delta += DOs[lane * PAD + d] * Os[lane * PAD + d];
        delta_s[lane] = delta;
    }
    __syncwarp();

    const unsigned seed = (unsigned)SEED[0];
    const unsigned seq_base = (unsigned)seq * L * L;
    const float inv_keep = 1.f / (1.f - p_drop);

    // Pass 1: thread = query row i -> dq_i = scale * sum_j dS_ij k_j
    if (lane < L) {
        const int i = lane;
        const float lse = lse_s[i], delta = delta_s[i];
        float q[D], dout[D], dq[D];
        #pragma unroll
        for (int d = 0; d < D; d++) { q[d] = Qs[i * PAD + d]; dout[d] = DOs[i * PAD + d]; dq[d] = 0.f; }
        for (int j = 0; j < L; j++) {
            float s = 0.f, dpd = 0.f;
            #pragma unroll
            for (int d = 0; d < D; d++) {
                s += q[d] * Ks[j * PAD + d];
                dpd += dout[d] * Vs[j * PAD + d];
            }
            const float p = expf(s * scale - lse);
            float dp = dpd;
            if (p_drop > 0.f) dp = uniform01(seed, seq_base + i * L + j) >= p_drop ? dpd * inv_keep : 0.f;
            const float ds = p * (dp - delta);
            #pragma unroll
            for (int d = 0; d < D; d++) dq[d] += ds * Ks[j * PAD + d];
        }
        #pragma unroll
        for (int d = 0; d < D; d++) Os[i * PAD + d] = dq[d] * scale;   // own row; Os is no longer read
    }

    // Pass 2: thread = key row j -> dk_j = scale * sum_i dS_ij q_i, dv_j = sum_i Pdrop_ij do_i
    float dk[D], dv[D];
    if (lane < L) {
        const int j = lane;
        float k[D], v[D];
        #pragma unroll
        for (int d = 0; d < D; d++) { k[d] = Ks[j * PAD + d]; v[d] = Vs[j * PAD + d]; dk[d] = 0.f; dv[d] = 0.f; }
        for (int i = 0; i < L; i++) {
            float s = 0.f, dpd = 0.f;
            #pragma unroll
            for (int d = 0; d < D; d++) {
                s += Qs[i * PAD + d] * k[d];
                dpd += DOs[i * PAD + d] * v[d];
            }
            const float p = expf(s * scale - lse_s[i]);
            float pd = p, dp = dpd;
            if (p_drop > 0.f) {
                const bool keep = uniform01(seed, seq_base + i * L + j) >= p_drop;
                pd = keep ? p * inv_keep : 0.f;
                dp = keep ? dpd * inv_keep : 0.f;
            }
            const float ds = p * (dp - delta_s[i]);
            #pragma unroll
            for (int d = 0; d < D; d++) {
                dk[d] += ds * Qs[i * PAD + d];
                dv[d] += pd * DOs[i * PAD + d];
            }
        }
    }
    __syncwarp();   // every thread is done reading Ks and Vs
    if (lane < L) {
        #pragma unroll
        for (int d = 0; d < D; d++) { Ks[lane * PAD + d] = dk[d] * scale; Vs[lane * PAD + d] = dv[d]; }
    }
    __syncwarp();
    const int g = n * sgn + h * sgh;   // dq, dk, dv share one layout
    store_rows(DQ + g, sgl, Os, L, lane);
    store_rows(DK + g, sgl, Ks, L, lane);
    store_rows(DV + g, sgl, Vs, L, lane);
}
