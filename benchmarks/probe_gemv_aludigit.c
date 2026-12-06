/* Probe: can an 8-row inner loop that decodes base-3 digits with integer
 * multiply-high (no per-byte LUT load) beat the shipped 4-row LUT-load loop on
 * the single-query (M == 1) trit GEMV?  The chain probe ruled out rescheduling
 * the existing loop; this tests the one *layout* idea left -- a block
 * interleave where the eight rows' bytes for the same five trits sit in eight
 * contiguous bytes, so each 32-bit weight word feeds eight lanes at once and
 * the digit decode is pure ALU (vpmulld/vpsrld/vpsubd) instead of a dependent
 * `LUT[byte]` load.
 *
 * Both kernels do the same total FMA work per trit and read the same number of
 * packed bytes.  The 4-row kernel walks the flat layout (rows contiguous);
 * the 8-row kernel walks the interleaved block layout
 *     byte[group][block b][lane i] = flat row (8*group + i), block b
 * which is a one-time offline transform of the quantised weights (like quant
 * packing), not a per-token cost -- so it is built once here, outside the timed
 * region.
 *
 * Both are checked against an independent scalar base-3 reference.  K must be a
 * multiple of 5 and N a multiple of 8 (tail handling is out of scope: the point
 * is the inner loop, and tails are the same elementwise work for both).
 *
 * Build and run (plain C, no repo dependencies):
 *   cc -O3 -march=native probe_gemv_aludigit.c -o probe && ./probe 4095 4096 21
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

/* ---- shipped-style 4 rows, LUT loads, flat layout ---- */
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

/* ---- 8-row ALU-digit, interleaved block layout (winter[block*8 + lane]) ---- */
static void digit8(const float *x, const uint8_t *winter, size_t nb /*=K/5*/,
                   float *out /* [8] */) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    const __m256i three = _mm256_set1_epi32(3), m171 = _mm256_set1_epi32(171);
    const __m256i onei = _mm256_set1_epi32(1);
    for (size_t b = 0; b < nb; b++) {
        const uint8_t *p = winter + b * 8;      /* eight contiguous bytes */
        uint32_t lo = ld4(p), hi = ld4(p + 4);
        __m256i bv = _mm256_set_epi32(
            (int)((hi >> 24) & 255), (int)((hi >> 16) & 255), (int)((hi >> 8) & 255), (int)(hi & 255),
            (int)((lo >> 24) & 255), (int)((lo >> 16) & 255), (int)((lo >> 8) & 255), (int)(lo & 255));
        /* d_j = (v / 3^j) % 3 via multiply-high division by 3 (v < 256). */
        __m256i q1 = _mm256_srli_epi32(_mm256_mullo_epi32(bv, m171), 9);
        __m256i d0 = _mm256_sub_epi32(bv, _mm256_mullo_epi32(q1, three));
        __m256i q2 = _mm256_srli_epi32(_mm256_mullo_epi32(q1, m171), 9);
        __m256i d1 = _mm256_sub_epi32(q1, _mm256_mullo_epi32(q2, three));
        __m256i q3 = _mm256_srli_epi32(_mm256_mullo_epi32(q2, m171), 9);
        __m256i d2 = _mm256_sub_epi32(q2, _mm256_mullo_epi32(q3, three));
        __m256i q4 = _mm256_srli_epi32(_mm256_mullo_epi32(q3, m171), 9);
        __m256i d3 = _mm256_sub_epi32(q3, _mm256_mullo_epi32(q4, three));
        __m256i q5 = _mm256_srli_epi32(_mm256_mullo_epi32(q4, m171), 9);
        __m256i d4 = _mm256_sub_epi32(q4, _mm256_mullo_epi32(q5, three));
        __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(d0, onei));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(d1, onei));
        __m256 f2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(d2, onei));
        __m256 f3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(d3, onei));
        __m256 f4 = _mm256_cvtepi32_ps(_mm256_sub_epi32(d4, onei));
        const float *xb = x + 5 * b;
        a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(xb + 0), f0, a0);
        a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(xb + 1), f1, a1);
        a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(xb + 2), f2, a0);
        a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(xb + 3), f3, a1);
        a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(xb + 4), f4, a0);
    }
    _mm256_storeu_ps(out, _mm256_add_ps(a0, a1));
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
    size_t K = argc > 1 ? strtoull(argv[1], 0, 10) : 4095;
    size_t N = argc > 2 ? strtoull(argv[2], 0, 10) : 4096;
    int rounds = argc > 3 ? atoi(argv[3]) : 21;
    if (K % 5 != 0 || K < 200 || N < 64 || N % 8 != 0) {
        fprintf(stderr, "need K%%5==0, K>=200, N>=64, N%%8==0\n");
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
    size_t ngroups = N / 8;
    uint8_t *winter = malloc(N * rowbytes + 64);
    for (size_t g = 0; g < ngroups; g++)
        for (size_t b = 0; b < full; b++)
            for (int i = 0; i < 8; i++)
                winter[(g * full + b) * 8 + i] = wflat[((size_t)8 * g + i) * rowbytes + b];

    /* correctness: group 0's eight rows vs scalar refs of flat rows 0..7 */
    {
        float o4[4], o8[8];
        shipped4(x, wflat, rowbytes, full, K, o4);
        digit8(x, winter, full, o8);
        int bad = 0;
        for (int r = 0; r < 4; r++) {
            float want = ref_flat(x, wflat, rowbytes, K, (size_t)r);
            if (!(fabsf(o4[r] - want) <= 1e-2f + 1e-4f * fabsf(want)))
                { printf("4row r=%d got %f want %f\n", r, o4[r], want); bad = 1; }
        }
        for (int r = 0; r < 8; r++) {
            float want = ref_flat(x, wflat, rowbytes, K, (size_t)r);
            if (!(fabsf(o8[r] - want) <= 1e-2f + 1e-4f * fabsf(want)))
                { printf("8row r=%d got %f want %f\n", r, o8[r], want); bad = 1; }
        }
        printf("correctness: %s\n",
               bad ? "FAIL" : "4-row and 8-row both match the scalar base-3 reference");
        if (bad) return 1;
    }

    float *out = aligned_alloc(32, N * sizeof(float));
    static double t4[400], t8[400];
    for (int rd = 0; rd < rounds; rd++) {
        double a = now_s();
        for (size_t g = 0; g + 4 <= N; g += 4)
            shipped4(x, wflat + g * rowbytes, rowbytes, full, K, out + g);
        t4[rd] = now_s() - a;
        double c = now_s();
        for (size_t g = 0; g < ngroups; g++)
            digit8(x, winter + g * full * 8, full, out + 8 * g);
        t8[rd] = now_s() - c;
    }
    for (int a = 0; a < rounds; a++)
        for (int b2 = a + 1; b2 < rounds; b2++) {
            if (t4[b2] < t4[a]) { double m = t4[a]; t4[a] = t4[b2]; t4[b2] = m; }
            if (t8[b2] < t8[a]) { double m = t8[a]; t8[a] = t8[b2]; t8[b2] = m; }
        }
    double macs = (double)N * (double)K;
    double m4 = t4[rounds / 2], m8 = t8[rounds / 2];
    printf("K=%zu N=%zu rounds=%d\n", K, N, rounds);
    printf("  4-row LUT-load   %8.4f ms  %6.2f GMAC/s  1.00x\n", m4 * 1e3, macs / m4 / 1e9);
    printf("  8-row ALU-digit  %8.4f ms  %6.2f GMAC/s  %5.2fx\n", m8 * 1e3, macs / m8 / 1e9, m4 / m8);
    return 0;
}
