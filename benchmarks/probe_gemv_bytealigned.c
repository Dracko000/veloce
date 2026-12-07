/* Probe: does eliminating the 5-of-8 lane waste pay for the single-query
 * (M == 1) trit GEMV?  The shipped kernel packs 5 base-3 trits into each
 * byte and feeds them to an 8-wide FMA, so 3 of every 8 lanes are padding:
 * one FMA carries only 5 useful trits.  A byte-aligned layout can put one
 * trit per lane and do 8 useful trits per FMA (1.6x fewer FMAs), at the cost
 * of more weight bytes.  The chain probe already showed the weight *stream*
 * is free (variant J, 0.97-1.01x), so extra bytes may be affordable -- that is
 * the one lever the rescheduling/lookahead/prefetch/8-row-ALU families never
 * touched.
 *
 * Two candidates, both 4 output rows sharing each x load, both keeping the
 * shipped kernel's two accumulator chains per (row, neuron) so the reduction
 * order is comparable:
 *
 *   B8  one trit per int8 byte (values 0,1,2).  Decode = vpmovsxbd +
 *       cvtdq2ps - 1.  Reads 5x the shipped bytes but every FMA lane is live.
 *   B2  four trits per byte, 2 bits each.  Decode = vpsrlvd + and.  Reads
 *       only 1.25x the shipped bytes, still full lanes.
 *
 * The suggested final mechanism was a per-word vpshufb; here the unpack is
 * plain AVX2 shift/mask, which is at least as cheap as a shuffle would be, so
 * this gives the layout family its most favourable decode -- if it still loses
 * the family is dead, not merely the decode.  Both are checked against an
 * independent scalar base-3 reference built from the *same* trits the shipped
 * kernel reads.
 *
 * Build and run (plain C, no repo dependencies):
 *   cc -O3 -march=native probe_gemv_bytealigned.c -o probe && ./probe 4080 4096 21
 */
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
/* Mirrors VELOCE_TRIT_LUT_F32: one packed byte -> five {-1,0,+1}, padded to 8. */
static float LUT[256][8] __attribute__((aligned(32)));
static void build_lut(void) {
    for (int b = 0; b < 256; b++) {
        int v = b;
        for (int s = 0; s < 5; s++) { LUT[b][s] = (float)(v % 3 - 1); v /= 3; }
        for (int s = 5; s < 8; s++) LUT[b][s] = 0.0f;
    }
}
static uint32_t ld4(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

/* ---- shipped-style 4 rows, base-3 flat layout, LUT loads (baseline) ---- */
static void shipped4(const float *x, const uint8_t *w, size_t rowbytes,
                     size_t full /*=K/5*/, size_t K, float *out) {
    size_t b = 0, q = 0;
    __m256 a[4][2];
    for (int r = 0; r < 4; r++) { a[r][0] = a[r][1] = _mm256_setzero_ps(); out[r] = 0.0f; }
    for (; b + 4 <= full && q + 23 <= K; b += 4, q += 20) {
        __m256 x0 = _mm256_loadu_ps(x + q), x1 = _mm256_loadu_ps(x + q + 5);
        __m256 x2 = _mm256_loadu_ps(x + q + 10), x3 = _mm256_loadu_ps(x + q + 15);
        for (int r = 0; r < 4; r++) {
            uint32_t pk = ld4(w + (size_t)r * rowbytes + b);
            a[r][0] = _mm256_fmadd_ps(x0, _mm256_load_ps(LUT[pk & 255]), a[r][0]);
            a[r][1] = _mm256_fmadd_ps(x1, _mm256_load_ps(LUT[(pk >> 8) & 255]), a[r][1]);
            a[r][0] = _mm256_fmadd_ps(x2, _mm256_load_ps(LUT[(pk >> 16) & 255]), a[r][0]);
            a[r][1] = _mm256_fmadd_ps(x3, _mm256_load_ps(LUT[(pk >> 24) & 255]), a[r][1]);
        }
    }
    for (int r = 0; r < 4; r++) {
        __m256 s = _mm256_add_ps(a[r][0], a[r][1]);
        __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
        __m128 t = _mm_add_ps(lo, hi); t = _mm_hadd_ps(t, t); t = _mm_hadd_ps(t, t);
        float acc = out[r] + _mm_cvtss_f32(t);
        const uint8_t *wr = w + (size_t)r * rowbytes;
        size_t ee = b, qq = q;
        for (; ee < full; ee++, qq += 5) {
            const float *v = LUT[wr[ee]];
            acc += x[qq]*v[0] + x[qq+1]*v[1] + x[qq+2]*v[2] + x[qq+3]*v[3] + x[qq+4]*v[4];
        }
        out[r] = acc;
    }
}

/* ---- B8: one trit per int8 byte, full 8-wide lanes ---- */
static void b8_4row(const float *x, const uint8_t *w8, size_t K, float *out) {
    const uint8_t *rp[4] = { w8, w8 + K, w8 + 2 * K, w8 + 3 * K };
    __m256 a[4][2];
    for (int r = 0; r < 4; r++) { a[r][0] = a[r][1] = _mm256_setzero_ps(); out[r] = 0.0f; }
    const __m256 one = _mm256_set1_ps(1.0f);
    size_t k = 0; int c = 0;
    for (; k + 8 <= K; k += 8, c ^= 1) {
        __m256 xv = _mm256_loadu_ps(x + k);
        for (int r = 0; r < 4; r++) {
            __m256i iv = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(rp[r] + k)));
            __m256 f = _mm256_sub_ps(_mm256_cvtepi32_ps(iv), one);
            a[r][c] = _mm256_fmadd_ps(xv, f, a[r][c]);
        }
    }
    for (int r = 0; r < 4; r++) {
        __m256 s = _mm256_add_ps(a[r][0], a[r][1]);
        __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
        __m128 t = _mm_add_ps(lo, hi); t = _mm_hadd_ps(t, t); t = _mm_hadd_ps(t, t);
        float acc = out[r] + _mm_cvtss_f32(t);
        for (size_t kk = k; kk < K; kk++) acc += x[kk] * (float)((int)rp[r][kk] - 1);
        out[r] = acc;
    }
}

/* ---- B2: four trits per byte, 2 bits each, full 8-wide lanes ---- */
static void b2_4row(const float *x, const uint8_t *w2, size_t K, float *out) {
    const size_t rb = K / 4;                    /* bytes per row */
    const uint8_t *rp[4] = { w2, w2 + rb, w2 + 2 * rb, w2 + 3 * rb };
    __m256 a[4][2];
    for (int r = 0; r < 4; r++) { a[r][0] = a[r][1] = _mm256_setzero_ps(); out[r] = 0.0f; }
    const __m256i sh = _mm256_set_epi32(14, 12, 10, 8, 6, 4, 2, 0);
    const __m256i m3 = _mm256_set1_epi32(3);
    const __m256 one = _mm256_set1_ps(1.0f);
    size_t k = 0; int c = 0;
    for (; k + 8 <= K; k += 8, c ^= 1) {
        __m256 xv = _mm256_loadu_ps(x + k);
        size_t by = k / 4;                      /* 8 trits = 2 bytes */
        for (int r = 0; r < 4; r++) {
            uint32_t w16; memcpy(&w16, rp[r] + by, 2);
            __m256i bcast = _mm256_set1_epi32((int)w16);
            __m256i d = _mm256_and_si256(_mm256_srlv_epi32(bcast, sh), m3);
            __m256 f = _mm256_sub_ps(_mm256_cvtepi32_ps(d), one);
            a[r][c] = _mm256_fmadd_ps(xv, f, a[r][c]);
        }
    }
    for (int r = 0; r < 4; r++) {
        __m256 s = _mm256_add_ps(a[r][0], a[r][1]);
        __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
        __m128 t = _mm_add_ps(lo, hi); t = _mm_hadd_ps(t, t); t = _mm_hadd_ps(t, t);
        float acc = out[r] + _mm_cvtss_f32(t);
        for (size_t kk = k; kk < K; kk++) {
            uint8_t by = rp[r][kk / 4];
            acc += x[kk] * (float)((int)((by >> (2 * (kk % 4))) & 3) - 1);
        }
        out[r] = acc;
    }
}

/* scalar base-3 reference for row `row` of a flat trit matrix */
static float ref_flat(const float *x, const uint8_t *w, size_t rowbytes,
                      size_t K, size_t row) {
    double a = 0.0;
    for (size_t k = 0; k < K; k++) {
        uint8_t by = w[row * rowbytes + k / 5];
        int sh = (int)(k % 5), v = by;
        for (int s = 0; s < sh; s++) v /= 3;
        a += (double)x[k] * (v % 3 - 1);
    }
    return (float)a;
}

int main(int argc, char **argv) {
    build_lut();
    size_t K = argc > 1 ? strtoull(argv[1], 0, 10) : 4080;
    size_t N = argc > 2 ? strtoull(argv[2], 0, 10) : 4096;
    int rounds = argc > 3 ? atoi(argv[3]) : 21;
    if (K % 40 != 0 || K < 200 || N < 64 || N % 4 != 0) {
        fprintf(stderr, "need K%%40==0, K>=200, N>=64, N%%4==0\n");
        return 2;
    }
    uint32_t rng = 0x1234567u;
    float *x = aligned_alloc(32, K * sizeof(float));
    for (size_t i = 0; i < K; i++) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        x[i] = (float)((int)(rng >> 8) % 2001 - 1000) / 1000.0f;
    }
    size_t full = K / 5, rowbytes = full;
    uint8_t *wflat = malloc(N * rowbytes + 64);
    for (size_t i = 0; i < N * rowbytes; i++) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; wflat[i] = (uint8_t)(rng >> 7);
    }
    /* Derive the SAME trits into the two byte-aligned layouts. */
    uint8_t *w8 = malloc(N * K + 64);
    uint8_t *w2 = malloc(N * (K / 4) + 64);
    for (size_t r = 0; r < N; r++) {
        memset(w2 + r * (K / 4), 0, K / 4);
        for (size_t k = 0; k < K; k++) {
            uint8_t by = wflat[r * rowbytes + k / 5];
            int v = by; for (size_t s = 0; s < k % 5; s++) v /= 3;
            int trit = v % 3 - 1;                 /* -1,0,+1 */
            w8[r * K + k] = (uint8_t)(trit + 1);
            w2[r * (K / 4) + k / 4] |= (uint8_t)((trit + 1) << (2 * (k % 4)));
        }
    }

    /* correctness against scalar base-3 reference for group 0 rows 0..3 */
    {
        float o4[4], o8[4], o2[4];
        shipped4(x, wflat, rowbytes, full, K, o4);
        b8_4row(x, w8, K, o8);
        b2_4row(x, w2, K, o2);
        int bad = 0;
        for (int r = 0; r < 4; r++) {
            float want = ref_flat(x, wflat, rowbytes, K, (size_t)r);
            if (!(fabsf(o4[r] - want) <= 1e-2f + 1e-4f * fabsf(want)))
                { printf("shipped r=%d got %f want %f\n", r, o4[r], want); bad = 1; }
            if (!(fabsf(o8[r] - want) <= 1e-2f + 1e-4f * fabsf(want)))
                { printf("B8 r=%d got %f want %f\n", r, o8[r], want); bad = 1; }
            if (!(fabsf(o2[r] - want) <= 1e-2f + 1e-4f * fabsf(want)))
                { printf("B2 r=%d got %f want %f\n", r, o2[r], want); bad = 1; }
        }
        printf("correctness: %s\n", bad ? "FAIL"
               : "shipped / B8 / B2 all match the scalar base-3 reference");
        if (bad) return 1;
    }

    float *out = aligned_alloc(32, N * sizeof(float));
    static double t0[400], t8[400], t2[400];
    for (int rd = 0; rd < rounds; rd++) {
        double a = now_s();
        for (size_t g = 0; g + 4 <= N; g += 4)
            shipped4(x, wflat + g * rowbytes, rowbytes, full, K, out + g);
        t0[rd] = now_s() - a;
        double c = now_s();
        for (size_t g = 0; g + 4 <= N; g += 4)
            b8_4row(x, w8 + g * K, K, out + g);
        t8[rd] = now_s() - c;
        double d = now_s();
        for (size_t g = 0; g + 4 <= N; g += 4)
            b2_4row(x, w2 + g * (K / 4), K, out + g);
        t2[rd] = now_s() - d;
    }
    for (int a = 0; a < rounds; a++)
        for (int b2 = a + 1; b2 < rounds; b2++) {
            if (t0[b2] < t0[a]) { double m = t0[a]; t0[a] = t0[b2]; t0[b2] = m; }
            if (t8[b2] < t8[a]) { double m = t8[a]; t8[a] = t8[b2]; t8[b2] = m; }
            if (t2[b2] < t2[a]) { double m = t2[a]; t2[a] = t2[b2]; t2[b2] = m; }
        }
    double macs = (double)N * (double)K;
    double m0 = t0[rounds / 2], m8 = t8[rounds / 2], m2 = t2[rounds / 2];
    double b0 = t0[0], b8 = t8[0], b2 = t2[0];   /* sorted -> [0] is best */
    printf("K=%zu N=%zu rounds=%d\n", K, N, rounds);
    printf("  shipped 4-row base-3   med %8.4f ms  %6.2f GMAC/s  | best %8.4f ms\n", m0*1e3, macs/m0/1e9, b0*1e3);
    printf("  B8  byte-per-trit      med %8.4f ms  %6.2f GMAC/s  %5.2fx | best %5.2fx\n", m8*1e3, macs/m8/1e9, m0/m8, b0/b8);
    printf("  B2  2-bit packed       med %8.4f ms  %6.2f GMAC/s  %5.2fx | best %5.2fx\n", m2*1e3, macs/m2/1e9, m0/m2, b0/b2);
    return 0;
}
