/* Probe: WHICH part of the single-query (M == 1) trit GEMV decode costs time?
 *
 * `probe_gemv_m1_ceiling.c` answers "how much headroom is there" (2.2-2.5x) and
 * stops there.  Its variants C and D were read as "the LUT load costs nothing",
 * because swapping the 32-byte float LUT row for a `vpbroadcastd` from a GPR
 * made the loop slower -- but a broadcast is not free, so that pair never
 * isolated the load: both variants removed the *dependency* and added an
 * instruction.  This probe separates the three candidates that are actually
 * distinguishable, by changing exactly one thing at a time while keeping the
 * weight stream, the byte extract, the sixteen LUT loads and the sixteen FMAs
 * of the real block loop:
 *
 *   A  shipped      : dword weight load -> byte extract -> LUT row -> FMA.
 *   Q  reg index    : same 16 LUT loads and same weight dword loads, but the
 *                     LUT index comes from the loop counter, not from the
 *                     loaded byte.  Removes only extract -> address.
 *   J  no stream    : bytes from an LCG in a register, real extract and real
 *                     LUT loads.  Removes only the weight byte traffic.
 *   K  small table  : real extract, but the index is masked to 4 rows, so the
 *                     whole table is one cache line.  Removes only footprint.
 *   M  dwords first : all four row dwords load before the four decode chains.
 *   P  lookahead    : block b+1's dwords load during block b's FMAs.
 *   R  pair split    : rows 0/1 then 2/3, four accumulators live instead of
 *                      eight -- tests whether the accumulator spill is the cost.
 *   S  prefetch      : software prefetch of block b+32 -- tests whether the
 *                      weight load latency, not the extract, is the cost.
 *
 * A, M, P, R and S compute the real dot product and are checked against a
 * scalar base-3 reference for four K values (including a partial first byte, a
 * non-multiple-of-five K, and the exact-byte K).  Q/J/K compute garbage on
 * purpose; they exist to price a single effect, not to be kernels.
 *
 * Build and run (plain C, no repo dependencies):
 *   cc -O3 -march=native probe_gemv_m1_chain.c -o probe && ./probe 4096 4096 31
 */
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ROWS 4

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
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

#define REDUCE2(s, o)                                                          \
    do {                                                                       \
        const __m128 lo = _mm256_castps256_ps128(s);                           \
        const __m128 hi = _mm256_extractf128_ps(s, 1);                         \
        __m128 t = _mm_add_ps(lo, hi);                                         \
        t = _mm_hadd_ps(t, t); t = _mm_hadd_ps(t, t);                          \
        o += _mm_cvtss_f32(t);                                                 \
    } while (0)

/* The shipped per-row tail: leftover whole bytes in scalar, then the row's last
 * partial byte.  Every variant keeps it, so no variant skips work the shipped
 * kernel does (an earlier harness that skipped it reported a fake 2.7x). */
#define FINISH(r, a)                                                           \
    do {                                                                       \
        const uint8_t *wr = w + bi + (size_t)(r)*stride5;                      \
        size_t ee = b, qq = q;                                                 \
        for (; ee < full; ee++, qq += 5) {                                     \
            const float *v = LUT[wr[ee]];                                      \
            a += x[qq]*v[0] + x[qq+1]*v[1] + x[qq+2]*v[2]                       \
               + x[qq+3]*v[3] + x[qq+4]*v[4];                                  \
        }                                                                      \
        if (qq < K) {                                                          \
            const float *v = LUT[wr[ee]];                                      \
            for (size_t k = qq, slot = 0; k < K; k++, slot++) a += x[k]*v[slot];\
        }                                                                      \
    } while (0)

/* Partial first byte (at most four trits), shared by every variant so the
 * scalar prologue cannot differ between them. */
#define PROLOGUE()                                                             \
    const size_t skip = base % 5;                                              \
    size_t bi = base / 5, q = 0;                                               \
    if (skip) {                                                                \
        const size_t n = (5 - skip < K) ? 5 - skip : K;                        \
        for (int r = 0; r < ROWS; r++) {                                       \
            const float *v = LUT[w[bi + (size_t)r * stride5]];                 \
            float t = 0.0f;                                                    \
            for (size_t s = 0; s < n; s++) t += x[s] * v[skip + s];            \
            out[r] = t;                                                        \
        }                                                                      \
        q = n; bi += 1;                                                        \
    }                                                                          \
    const size_t full = (K - q) / 5;                                           \
    size_t b = 0;

/* A: the shipped chain -- load dword, extract byte, load LUT row, FMA. */
static void k_shipped(const float *restrict x, const uint8_t *restrict w,
                      size_t base, size_t stride5, size_t K, float *restrict out) {
    __m256 acc[ROWS][2];
    for (int r = 0; r < ROWS; r++) { acc[r][0] = acc[r][1] = _mm256_setzero_ps(); out[r] = 0.0f; }
    PROLOGUE()
    for (; b + 4 <= full && q + 23 <= K; b += 4, q += 20) {
        const __m256 x0 = _mm256_loadu_ps(x + q), x1 = _mm256_loadu_ps(x + q + 5);
        const __m256 x2 = _mm256_loadu_ps(x + q + 10), x3 = _mm256_loadu_ps(x + q + 15);
        for (int r = 0; r < ROWS; r++) {
            const uint32_t pk = ld4(w + bi + (size_t)r * stride5 + b);
            acc[r][0] = _mm256_fmadd_ps(x0, _mm256_load_ps(LUT[pk & 255]), acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(x1, _mm256_load_ps(LUT[(pk >> 8) & 255]), acc[r][1]);
            acc[r][0] = _mm256_fmadd_ps(x2, _mm256_load_ps(LUT[(pk >> 16) & 255]), acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(x3, _mm256_load_ps(LUT[(pk >> 24) & 255]), acc[r][1]);
        }
    }
    for (int r = 0; r < ROWS; r++) {
        const __m256 s = _mm256_add_ps(acc[r][0], acc[r][1]);
        float a = out[r];
        REDUCE2(s, a);
        FINISH(r, a);
        out[r] = a;
    }
}

/* Q: identical loads, extract still performed, but the index does not depend
 * on it.  Only "extract -> LUT address" is removed. */
static void k_reg_index(const float *restrict x, const uint8_t *restrict w,
                        size_t base, size_t stride5, size_t K, float *restrict out) {
    __m256 acc[ROWS][2];
    uint32_t sink = 0;
    for (int r = 0; r < ROWS; r++) { acc[r][0] = acc[r][1] = _mm256_setzero_ps(); out[r] = 0.0f; }
    PROLOGUE()
    for (; b + 4 <= full && q + 23 <= K; b += 4, q += 20) {
        const __m256 x0 = _mm256_loadu_ps(x + q), x1 = _mm256_loadu_ps(x + q + 5);
        const __m256 x2 = _mm256_loadu_ps(x + q + 10), x3 = _mm256_loadu_ps(x + q + 15);
        for (int r = 0; r < ROWS; r++) {
            const uint32_t pk = ld4(w + bi + (size_t)r * stride5 + b);
            sink ^= pk;
            acc[r][0] = _mm256_fmadd_ps(x0, _mm256_load_ps(LUT[(b * 4u) & 255]), acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(x1, _mm256_load_ps(LUT[(b * 4u + 1u) & 255]), acc[r][1]);
            acc[r][0] = _mm256_fmadd_ps(x2, _mm256_load_ps(LUT[(b * 4u + 2u) & 255]), acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(x3, _mm256_load_ps(LUT[(b * 4u + 3u) & 255]), acc[r][1]);
        }
    }
    for (int r = 0; r < ROWS; r++) {
        const __m256 s = _mm256_add_ps(acc[r][0], acc[r][1]);
        float a = out[r];
        REDUCE2(s, a);
        FINISH(r, a);
        out[r] = a;
    }
    if (sink == 0xffffffffu) out[0] += 1.0f;   /* keep every weight load live */
}

/* J: no weight stream (bytes from an LCG in a register), real extract and real
 * LUT loads.  Only the packed byte traffic is removed. */
static void k_no_stream(const float *restrict x, const uint8_t *restrict w,
                        size_t base, size_t stride5, size_t K, float *restrict out) {
    __m256 acc[ROWS][2];
    uint32_t seed = (uint32_t)base;
    for (int r = 0; r < ROWS; r++) { acc[r][0] = acc[r][1] = _mm256_setzero_ps(); out[r] = 0.0f; }
    PROLOGUE()
    (void)w; (void)stride5;
    for (; b + 4 <= full && q + 23 <= K; b += 4, q += 20) {
        const __m256 x0 = _mm256_loadu_ps(x + q), x1 = _mm256_loadu_ps(x + q + 5);
        const __m256 x2 = _mm256_loadu_ps(x + q + 10), x3 = _mm256_loadu_ps(x + q + 15);
        for (int r = 0; r < ROWS; r++) {
            seed = seed * 1664525u + 1013904223u;
            const uint32_t pk = seed >> 13;
            acc[r][0] = _mm256_fmadd_ps(x0, _mm256_load_ps(LUT[pk & 255]), acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(x1, _mm256_load_ps(LUT[(pk >> 8) & 255]), acc[r][1]);
            acc[r][0] = _mm256_fmadd_ps(x2, _mm256_load_ps(LUT[(pk >> 16) & 255]), acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(x3, _mm256_load_ps(LUT[(pk >> 24) & 255]), acc[r][1]);
        }
    }
    for (int r = 0; r < ROWS; r++) {
        const __m256 s = _mm256_add_ps(acc[r][0], acc[r][1]);
        float a = out[r];
        REDUCE2(s, a);
        FINISH(r, a);
        out[r] = a;
    }
}

/* K: real everything, every index masked into four rows, so the table the loads
 * hit is one cache line.  Only the LUT footprint is removed. */
static void k_small_table(const float *restrict x, const uint8_t *restrict w,
                          size_t base, size_t stride5, size_t K, float *restrict out) {
    __m256 acc[ROWS][2];
    for (int r = 0; r < ROWS; r++) { acc[r][0] = acc[r][1] = _mm256_setzero_ps(); out[r] = 0.0f; }
    PROLOGUE()
    for (; b + 4 <= full && q + 23 <= K; b += 4, q += 20) {
        const __m256 x0 = _mm256_loadu_ps(x + q), x1 = _mm256_loadu_ps(x + q + 5);
        const __m256 x2 = _mm256_loadu_ps(x + q + 10), x3 = _mm256_loadu_ps(x + q + 15);
        for (int r = 0; r < ROWS; r++) {
            const uint32_t pk = ld4(w + bi + (size_t)r * stride5 + b);
            acc[r][0] = _mm256_fmadd_ps(x0, _mm256_load_ps(LUT[pk & 3]), acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(x1, _mm256_load_ps(LUT[(pk >> 8) & 3]), acc[r][1]);
            acc[r][0] = _mm256_fmadd_ps(x2, _mm256_load_ps(LUT[(pk >> 16) & 3]), acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(x3, _mm256_load_ps(LUT[(pk >> 24) & 3]), acc[r][1]);
        }
    }
    for (int r = 0; r < ROWS; r++) {
        const __m256 s = _mm256_add_ps(acc[r][0], acc[r][1]);
        float a = out[r];
        REDUCE2(s, a);
        FINISH(r, a);
        out[r] = a;
    }
}

/* M: the four row dwords load before any decode chain starts. */
static void k_dwords_first(const float *restrict x, const uint8_t *restrict w,
                           size_t base, size_t stride5, size_t K, float *restrict out) {
    __m256 acc[ROWS][2];
    for (int r = 0; r < ROWS; r++) { acc[r][0] = acc[r][1] = _mm256_setzero_ps(); out[r] = 0.0f; }
    PROLOGUE()
    for (; b + 4 <= full && q + 23 <= K; b += 4, q += 20) {
        const __m256 x0 = _mm256_loadu_ps(x + q), x1 = _mm256_loadu_ps(x + q + 5);
        const __m256 x2 = _mm256_loadu_ps(x + q + 10), x3 = _mm256_loadu_ps(x + q + 15);
        uint32_t pk[ROWS];
        for (int r = 0; r < ROWS; r++) pk[r] = ld4(w + bi + (size_t)r * stride5 + b);
        for (int r = 0; r < ROWS; r++) {
            acc[r][0] = _mm256_fmadd_ps(x0, _mm256_load_ps(LUT[pk[r] & 255]), acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(x1, _mm256_load_ps(LUT[(pk[r] >> 8) & 255]), acc[r][1]);
            acc[r][0] = _mm256_fmadd_ps(x2, _mm256_load_ps(LUT[(pk[r] >> 16) & 255]), acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(x3, _mm256_load_ps(LUT[(pk[r] >> 24) & 255]), acc[r][1]);
        }
    }
    for (int r = 0; r < ROWS; r++) {
        const __m256 s = _mm256_add_ps(acc[r][0], acc[r][1]);
        float a = out[r];
        REDUCE2(s, a);
        FINISH(r, a);
        out[r] = a;
    }
}

/* P: one block of lookahead -- block b+1's dwords load during block b's FMAs. */
static void k_lookahead(const float *restrict x, const uint8_t *restrict w,
                        size_t base, size_t stride5, size_t K, float *restrict out) {
    __m256 acc[ROWS][2];
    for (int r = 0; r < ROWS; r++) { acc[r][0] = acc[r][1] = _mm256_setzero_ps(); out[r] = 0.0f; }
    PROLOGUE()
    uint32_t cur[ROWS];
    if (full >= 4 && q + 23 <= K)
        for (int r = 0; r < ROWS; r++) cur[r] = ld4(w + bi + (size_t)r * stride5);
    for (; b + 4 <= full && q + 23 <= K; b += 4, q += 20) {
        const __m256 x0 = _mm256_loadu_ps(x + q), x1 = _mm256_loadu_ps(x + q + 5);
        const __m256 x2 = _mm256_loadu_ps(x + q + 10), x3 = _mm256_loadu_ps(x + q + 15);
        const int has_next = (b + 8 <= full) && (q + 43 <= K);
        uint32_t nxt[ROWS];
        if (has_next)
            for (int r = 0; r < ROWS; r++) nxt[r] = ld4(w + bi + (size_t)r * stride5 + b + 4);
        for (int r = 0; r < ROWS; r++) {
            acc[r][0] = _mm256_fmadd_ps(x0, _mm256_load_ps(LUT[cur[r] & 255]), acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(x1, _mm256_load_ps(LUT[(cur[r] >> 8) & 255]), acc[r][1]);
            acc[r][0] = _mm256_fmadd_ps(x2, _mm256_load_ps(LUT[(cur[r] >> 16) & 255]), acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(x3, _mm256_load_ps(LUT[(cur[r] >> 24) & 255]), acc[r][1]);
        }
        if (has_next) for (int r = 0; r < ROWS; r++) cur[r] = nxt[r];
    }
    for (int r = 0; r < ROWS; r++) {
        const __m256 s = _mm256_add_ps(acc[r][0], acc[r][1]);
        float a = out[r];
        REDUCE2(s, a);
        FINISH(r, a);
        out[r] = a;
    }
}


/* R: two row-pairs, four accumulators at a time.  A keeps 8 accumulators + 4 x
 * vectors live, which overflows AVX2's 16 YMM registers and makes GCC spill
 * all eight accumulators to the stack every block.  Here rows 0/1 run to
 * completion, then rows 2/3, so only four accumulators and four x vectors are
 * live; the four x loads are simply repeated from L1.  Same weight stream,
 * same extract, same 16 LUT loads per byte, same FMA order -- only the live
 * range of the accumulators changes. */
static void k_pair_split(const float *restrict x, const uint8_t *restrict w,
                         size_t base, size_t stride5, size_t K, float *restrict out) {
    for (int r = 0; r < ROWS; r++) out[r] = 0.0f;
    PROLOGUE()
    for (int p = 0; p < 2; p++) {
        __m256 a0[2], a1[2];
        a0[0] = a0[1] = a1[0] = a1[1] = _mm256_setzero_ps();
        size_t bb = b, qq = q;
        for (; bb + 4 <= full && qq + 23 <= K; bb += 4, qq += 20) {
            const __m256 x0 = _mm256_loadu_ps(x + qq);
            const __m256 x1 = _mm256_loadu_ps(x + qq + 5);
            const __m256 x2 = _mm256_loadu_ps(x + qq + 10);
            const __m256 x3 = _mm256_loadu_ps(x + qq + 15);
            const uint32_t pk0 = ld4(w + bi + (size_t)(2*p) * stride5 + bb);
            const uint32_t pk1 = ld4(w + bi + (size_t)(2*p+1) * stride5 + bb);
            a0[0] = _mm256_fmadd_ps(x0, _mm256_load_ps(LUT[pk0 & 255]), a0[0]);
            a0[1] = _mm256_fmadd_ps(x1, _mm256_load_ps(LUT[(pk0 >> 8) & 255]), a0[1]);
            a0[0] = _mm256_fmadd_ps(x2, _mm256_load_ps(LUT[(pk0 >> 16) & 255]), a0[0]);
            a0[1] = _mm256_fmadd_ps(x3, _mm256_load_ps(LUT[(pk0 >> 24) & 255]), a0[1]);
            a1[0] = _mm256_fmadd_ps(x0, _mm256_load_ps(LUT[pk1 & 255]), a1[0]);
            a1[1] = _mm256_fmadd_ps(x1, _mm256_load_ps(LUT[(pk1 >> 8) & 255]), a1[1]);
            a1[0] = _mm256_fmadd_ps(x2, _mm256_load_ps(LUT[(pk1 >> 16) & 255]), a1[0]);
            a1[1] = _mm256_fmadd_ps(x3, _mm256_load_ps(LUT[(pk1 >> 24) & 255]), a1[1]);
        }
        for (int r = 0; r < 2; r++) {
            const __m256 s = _mm256_add_ps(r == 0 ? a0[0] : a1[0], r == 0 ? a0[1] : a1[1]);
            float a = out[2*p + r];
            REDUCE2(s, a);
            const uint8_t *wr = w + bi + (size_t)(2*p + r) * stride5;
            size_t ee = bb, q2 = qq;
            for (; ee < full; ee++, q2 += 5) {
                const float *v = LUT[wr[ee]];
                a += x[q2]*v[0] + x[q2+1]*v[1] + x[q2+2]*v[2]
                   + x[q2+3]*v[3] + x[q2+4]*v[4];
            }
            if (q2 < K) {
                const float *v = LUT[wr[ee]];
                for (size_t k = q2, slot = 0; k < K; k++, slot++) a += x[k]*v[slot];
            }
            out[2*p + r] = a;
        }
    }
}


/* S: the shipped loop plus a software prefetch of block b+PF for each row, so the
 * weight load that feeds the extract->LUT chain is already in flight.  It adds
 * no live accumulator or x registers (unlike P's lookahead), so it cannot push
 * the eight accumulators further into spill. */
#ifndef PF_AHEAD
#define PF_AHEAD 32
#endif
static void k_prefetch(const float *restrict x, const uint8_t *restrict w,
                       size_t base, size_t stride5, size_t K, float *restrict out) {
    __m256 acc[ROWS][2];
    for (int r = 0; r < ROWS; r++) { acc[r][0] = acc[r][1] = _mm256_setzero_ps(); out[r] = 0.0f; }
    PROLOGUE()
    for (; b + 4 <= full && q + 23 <= K; b += 4, q += 20) {
        const __m256 x0 = _mm256_loadu_ps(x + q), x1 = _mm256_loadu_ps(x + q + 5);
        const __m256 x2 = _mm256_loadu_ps(x + q + 10), x3 = _mm256_loadu_ps(x + q + 15);
        if (b + 4 + PF_AHEAD <= full)
            for (int r = 0; r < ROWS; r++)
                __builtin_prefetch(w + bi + (size_t)r * stride5 + b + PF_AHEAD, 0, 1);
        for (int r = 0; r < ROWS; r++) {
            const uint32_t pk = ld4(w + bi + (size_t)r * stride5 + b);
            acc[r][0] = _mm256_fmadd_ps(x0, _mm256_load_ps(LUT[pk & 255]), acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(x1, _mm256_load_ps(LUT[(pk >> 8) & 255]), acc[r][1]);
            acc[r][0] = _mm256_fmadd_ps(x2, _mm256_load_ps(LUT[(pk >> 16) & 255]), acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(x3, _mm256_load_ps(LUT[(pk >> 24) & 255]), acc[r][1]);
        }
    }
    for (int r = 0; r < ROWS; r++) {
        const __m256 s = _mm256_add_ps(acc[r][0], acc[r][1]);
        float a = out[r];
        REDUCE2(s, a);
        FINISH(r, a);
        out[r] = a;
    }
}

typedef void (*kernel)(const float *, const uint8_t *, size_t, size_t, size_t, float *);

static void drive(kernel f, float *out, const float *x, const uint8_t *w,
                  size_t K, size_t N) {
    const size_t period = (K % 5 == 0) ? 1 : 5;
    const size_t tile = ROWS * period, stride5 = period * K / 5;
    for (size_t t0 = 0; t0 + tile <= N; t0 += tile)
        for (size_t ph = 0; ph < period; ph++) {
            float part[ROWS];
            f(x, w, (t0 + ph) * K, stride5, K, part);
            for (int r = 0; r < ROWS; r++) out[t0 + ph + (size_t)r * period] = part[r];
        }
}

/* Scalar base-3 decode, independent of every kernel above. */
static double ref_dot(const float *x, const uint8_t *w, size_t base,
                      size_t stride5, size_t K, size_t row) {
    const size_t start = base + row * stride5 * 5;
    double a = 0.0;
    for (size_t k = 0; k < K; k++) {
        size_t idx = start + k;
        uint8_t byte = w[idx / 5];
        int shift = (int)(idx % 5), v = byte;
        for (int s = 0; s < shift; s++) v /= 3;
        a += (double)x[k] * (v % 3 - 1);
    }
    return a;
}

/* The three real variants must reproduce the scalar reference at shapes that
 * exercise the partial first byte, the four-byte loop, the scalar tail and the
 * last partial byte -- the same shapes the runtime tests use. */
static int verify(void) {
    static const size_t Ks[4] = { 64, 203, 1003, 1531 };
    int bad = 0;
    for (int t = 0; t < 4; t++) {
        const size_t K = Ks[t], N = 40;
        uint32_t rng = 0xbeefu + (uint32_t)t;
        float *x = malloc(K * sizeof(float));
        uint8_t *w = malloc((N * K + 4) / 5 + 64);
        if (!x || !w) { fprintf(stderr, "allocation failed\n"); return 1; }
        for (size_t i = 0; i < K; i++) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; x[i] = (float)((int)(rng >> 8) % 2001 - 1000) / 1000.0f; }
        for (size_t i = 0; i < (N * K + 4) / 5; i++) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; w[i] = (uint8_t)(rng >> 7); }
        kernel fs[5] = { k_shipped, k_dwords_first, k_lookahead, k_pair_split, k_prefetch };
        const char *nm[5] = { "A shipped", "M dwords_first", "P lookahead", "R pair_split", "S prefetch" };
        float got[5][40];
        for (int v = 0; v < 5; v++) { memset(got[v], 0, sizeof got[v]); drive(fs[v], got[v], x, w, K, N); }
        const size_t period = (K % 5 == 0) ? 1 : 5, tile = ROWS * period, stride5 = period * K / 5;
        for (size_t t0 = 0; t0 + tile <= N; t0 += tile)
            for (size_t ph = 0; ph < period; ph++)
                for (int r = 0; r < ROWS; r++) {
                    const double want = ref_dot(x, w, (t0 + ph) * K, stride5, K, (size_t)r);
                    for (int v = 0; v < 5; v++) {
                        const size_t j = t0 + ph + (size_t)r * period;
                        const double e = fabs((double)got[v][j] - want);
                        if (!(e <= 1e-3 + 1e-5 * fabs(want))) {
                            fprintf(stderr, "MISMATCH %s K=%zu j=%zu got=%.6f want=%.6f\n",
                                    nm[v], K, j, (double)got[v][j], want);
                            bad = 1;
                        }
                    }
                }
        free(x); free(w);
    }
    printf("correctness: %s\n",
           bad ? "FAIL" : "A/M/P/R/S match the scalar base-3 reference at K=64,203,1003,1531");
    return bad;
}

int main(int argc, char **argv) {
    build_lut();
    if (verify()) return 1;
    const size_t K = argc > 1 ? strtoull(argv[1], 0, 10) : 4096;
    const size_t N = argc > 2 ? strtoull(argv[2], 0, 10) : 4096;
    int rounds = argc > 3 ? atoi(argv[3]) : 31;
    if (K % 5 == 0 || K < 32 || N < 8) { fprintf(stderr, "need K %% 5 != 0, K >= 32, N >= 8\n"); return 2; }
    if (rounds < 5) rounds = 5;
    if (rounds > 200) rounds = 200;
    uint32_t rng = 0x1234567u;
    float *x = aligned_alloc(32, K * sizeof(float)), *out = aligned_alloc(32, N * sizeof(float));
    uint8_t *w = malloc((N * K + 4) / 5 + 64);
    if (!x || !out || !w) { fprintf(stderr, "allocation failed\n"); return 2; }
    for (size_t i = 0; i < K; i++) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; x[i] = (float)((int)(rng >> 8) % 2001 - 1000) / 1000.0f; }
    for (size_t i = 0; i < (N * K + 4) / 5; i++) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; w[i] = (uint8_t)(rng >> 7); }

    static const char *nm[8] = {
        "A shipped (extract->LUT)", "Q index from loop counter",
        "J no weight stream", "K table in one cache line",
        "M dwords hoisted", "P one block lookahead", "R pair_split", "S prefetch"
    };
    kernel fs[8] = { k_shipped, k_reg_index, k_no_stream, k_small_table, k_dwords_first, k_lookahead, k_pair_split, k_prefetch };
    static double t[8][200];
    for (int rd = 0; rd < rounds; rd++)
        for (int i = 0; i < 8; i++) {
            const int k = (i + rd) % 8;            /* rotate: none is always first */
            const double t0 = now_s();
            drive(fs[k], out, x, w, K, N);
            t[k][rd] = now_s() - t0;
        }
    const size_t period = (K % 5 == 0) ? 1 : 5;
    const double macs = (double)(N / (ROWS * period)) * (ROWS * period) * (double)K;
    printf("K=%zu N=%zu, %d interleaved rounds (median)\n", K, N, rounds);
    for (int i = 0; i < 8; i++) {
        for (int a = 0; a < rounds; a++)
            for (int b2 = a + 1; b2 < rounds; b2++)
                if (t[i][b2] < t[i][a]) { double m = t[i][a]; t[i][a] = t[i][b2]; t[i][b2] = m; }
        const double med = t[i][rounds / 2];
        printf("  %-26s %8.4f ms  %6.2f GMAC/s  %5.2fx vs A\n",
               nm[i], med * 1e3, macs / med / 1e9, t[0][rounds / 2] / med);
    }
    return 0;
}
