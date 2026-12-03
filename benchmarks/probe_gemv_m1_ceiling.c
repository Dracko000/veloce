/* Probe: how much of the single-query (M == 1) trit GEMV is LUT decode?
 *
 * The question this answers, and only this question: given the *same* trip
 * count, the same x loads and the same FMA count, how fast does the loop run
 * once the per-byte decode disappears?  It is not a kernel and it does not
 * compute a dot product -- variants B/C produce meaningless values on
 * purpose.  It exists so a rewrite can be judged against a measured headroom
 * instead of a guess.
 *
 *   A  real       : shipped shape -- dword weight load, byte extract, 32-byte
 *                   float LUT row load per five MACs, 4 rows * 2 chains.
 *   B  no decode  : identical loads/FMAs, weight replaced by a constant
 *                   register.  Upper bound if decode were free.
 *   C  decode only: dword load + byte extract + broadcast, no LUT load.
 *                   Isolates "is the L1 LUT load the expensive part?".
 *   D  int8 LUT   : 8-byte int8 row -> vpmovsxbd -> vcvtdq2ps, quarter the
 *                   bytes per decode, same everything else.
 *
 * Build and run (plain C, no repo dependencies):
 *   cc -O3 -march=native probe_gemv_m1_ceiling.c -o probe && ./probe 4096 4096 40
 */
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* Mirrors VELOCE_TRIT_LUT_F32: one packed byte -> five {-1,0,+1}, padded to 8. */
static float LUT[256][8] __attribute__((aligned(32)));
static int8_t LUT8[256][8] __attribute__((aligned(32)));
static void build_lut(void) {
    for (int b = 0; b < 256; b++) {
        int v = b;
        for (int s = 0; s < 5; s++) { LUT[b][s] = (float)(v % 3 - 1); LUT8[b][s] = (int8_t)(v % 3 - 1); v /= 3; }
        for (int s = 5; s < 8; s++) { LUT[b][s] = 0.0f; LUT8[b][s] = 0; }
    }
}

#define KERNEL(NAME, WEIGHT_EXPR)                                              \
static void NAME(const float *restrict x, const uint8_t *restrict w,            \
                 size_t base, size_t stride5, size_t K, float *restrict out) { \
    __m256 acc[4][2];                                                          \
    for (int r = 0; r < 4; r++) { acc[r][0] = acc[r][1] = _mm256_setzero_ps(); out[r] = 0.0f; } \
    const size_t bi = base / 5, full = K / 5;                                  \
    for (size_t b = 0, q = 0; b + 4 <= full && q + 23 <= K; b += 4, q += 20) {  \
        const __m256 x0 = _mm256_loadu_ps(x + q), x1 = _mm256_loadu_ps(x + q + 5); \
        const __m256 x2 = _mm256_loadu_ps(x + q + 10), x3 = _mm256_loadu_ps(x + q + 15); \
        for (int r = 0; r < 4; r++) {                                          \
            const uint8_t *wr = w + bi + (size_t)r * stride5 + b;               \
            uint32_t pk; memcpy(&pk, wr, 4);                                    \
            const __m256 d0 = WEIGHT_EXPR(0), d1 = WEIGHT_EXPR(1);              \
            const __m256 d2 = WEIGHT_EXPR(2), d3 = WEIGHT_EXPR(3);              \
            acc[r][0] = _mm256_fmadd_ps(x0, d0, acc[r][0]);                     \
            acc[r][1] = _mm256_fmadd_ps(x1, d1, acc[r][1]);                     \
            acc[r][0] = _mm256_fmadd_ps(x2, d2, acc[r][0]);                     \
            acc[r][1] = _mm256_fmadd_ps(x3, d3, acc[r][1]);                     \
        }                                                                      \
    }                                                                          \
    for (int r = 0; r < 4; r++) {                                              \
        const __m256 s = _mm256_add_ps(acc[r][0], acc[r][1]);                  \
        const __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1); \
        __m128 t = _mm_add_ps(lo, hi); t = _mm_hadd_ps(t, t); t = _mm_hadd_ps(t, t); \
        out[r] += _mm_cvtss_f32(t);                                            \
    }                                                                          \
}

/* A: the shipped decode. */
#define W_REAL(S) _mm256_load_ps(LUT[(pk >> (8 * (S))) & 255])
KERNEL(k_real, W_REAL)
/* B: no weight at all -- the headroom if decode were free. */
#define W_NONE(S) _mm256_set1_ps(1.0f)
KERNEL(k_nodecode, W_NONE)
/* C: load and extract the byte, but skip the LUT fetch. */
#define W_BROADCAST(S) _mm256_castsi256_ps(_mm256_set1_epi32((int)((pk >> (8 * (S))) & 255)))
KERNEL(k_extract, W_BROADCAST)
/* D: int8 table, 8-byte load, sign-extend and convert. */
#define W_I8(S) _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)LUT8[(pk >> (8 * (S))) & 255])))
KERNEL(k_int8, W_I8)

typedef void (*kernel)(const float *, const uint8_t *, size_t, size_t, size_t, float *);

static void run(kernel f, float *out, const float *x, const uint8_t *w, size_t K, size_t N) {
    const size_t ph = (K % 5 == 0) ? 1 : 5, tile = 4 * ph, stride5 = ph * (K / 5);
    for (size_t j0 = 0; j0 + tile <= N; j0 += tile)
        for (size_t p = 0; p < ph; p++) {
            float part[4];
            f(x, w, (j0 + p) * K, stride5, K, part);
            for (int r = 0; r < 4; r++) out[j0 + p + (size_t)r * ph] = part[r];
        }
}

int main(int argc, char **argv) {
    build_lut();
    size_t K = argc > 1 ? strtoull(argv[1], 0, 10) : 4096;
    size_t N = argc > 2 ? strtoull(argv[2], 0, 10) : 4096;
    int rounds = argc > 3 ? atoi(argv[3]) : 40;
    if (K % 5 == 0 || K < 32 || N < 8) { fprintf(stderr, "need K %% 5 != 0, K >= 32, N >= 8\n"); return 2; }
    uint32_t rng = 0x1234567u;
    float *x = aligned_alloc(32, K * sizeof(float)), *out = aligned_alloc(32, N * sizeof(float));
    uint8_t *w = malloc((N * K + 4) / 5 + 64);
    for (size_t i = 0; i < K; i++) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; x[i] = (float)((int)(rng >> 8) % 2001 - 1000) / 1000.0f; }
    for (size_t i = 0; i < (N * K + 4) / 5; i++) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; w[i] = (uint8_t)(rng >> 7); }

    kernel fs[4] = { k_real, k_nodecode, k_extract, k_int8 };
    const char *nm[4] = { "A real (LUT load)", "B no decode (headroom)",
                          "C extract, no LUT", "D int8 LUT" };
    double t[4][512];
    for (int rd = 0; rd < rounds; rd++)
        for (int i = 0; i < 4; i++) {
            const int k = (i + rd) % 4;             /* rotate order: no variant is always first */
            const double t0 = now_s();
            run(fs[k], out, x, w, K, N);
            t[k][rd] = now_s() - t0;
        }
    printf("K=%zu N=%zu, %d interleaved rounds (median)\n", K, N, rounds);
    /* Only whole tiles run; every tile is 4 rows x K MACs. */
    const size_t ph = (K % 5 == 0) ? 1 : 5;
    const double rows = (double)(N / (4 * ph)) * (4 * ph);
    const double macs = rows * (double)K;
    for (int i = 0; i < 4; i++) {
        for (int a = 0; a < rounds; a++)
            for (int b = a + 1; b < rounds; b++)
                if (t[i][b] < t[i][a]) { double m = t[i][a]; t[i][a] = t[i][b]; t[i][b] = m; }
        const double med = t[i][rounds / 2];
        printf("  %-22s %8.4f ms  %6.2f GMAC/s  %5.2fx vs A\n",
               nm[i], med * 1e3, macs / med / 1e9, t[0][rounds / 2] / med);
    }
    return 0;
}
