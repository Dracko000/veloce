#!/usr/bin/env python3
"""Compare single-token trit GEMV builds in one interleaved process.

Example (the reference header is a local, trusted C source file):
    git show HEAD:runtime/veloce_runtime.h > build/reference_runtime.h
    .venv/bin/python benchmarks/bench_gemv_compare.py \
        --reference-header build/reference_runtime.h --json build/compare.json

Both headers are compiled in separate translation units with identical flags.
Each round alternates which kernel goes first; the JSON retains all samples,
not just a best time that can conceal host noise. Correctness is checked before
and after timing against an independent scalar base-3 decode. This measures
M == 1 only, not multi-query amortization or end-to-end model throughput.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shlex
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent
FLAGS = ["-std=c11", "-O3", "-march=native", "-ffast-math", "-pthread"]
IMPL = r'''
#include "veloce_runtime.h"
#ifndef RUN_FN
#error "RUN_FN must name this translation unit's kernel"
#endif
void RUN_FN(float *out, const float *x, const uint8_t *w, size_t K, size_t N) {
    veloce_matmul_trit(out, x, w, 1, K, N);
}
'''
DRIVER = r'''
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
extern void run_reference(float *, const float *, const uint8_t *, size_t, size_t);
extern void run_candidate(float *, const float *, const uint8_t *, size_t, size_t);
typedef void (*kernel)(float *, const float *, const uint8_t *, size_t, size_t);
static double now_s(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) { perror("clock_gettime"); exit(2); }
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static void *allocate(size_t n) {
    void *p = malloc(n);
    if (!p) { fprintf(stderr, "allocation failed: %zu bytes\n", n); exit(2); }
    return p;
}
static void check(const float *out, const double *expected, size_t N, int which) {
    for (size_t j = 0; j < N; j++) {
        double error = fabs((double)out[j] - expected[j]);
        if (!isfinite(out[j]) || error > 1e-4 + 1e-5 * fabs(expected[j])) {
            fprintf(stderr, "numeric mismatch kernel=%d j=%zu got=%a expected=%a\n",
                    which, j, (double)out[j], expected[j]);
            exit(1);
        }
    }
}
int main(int argc, char **argv) {
    if (argc != 5) return 2;
    const size_t K = (size_t)strtoull(argv[1], NULL, 10);
    const size_t N = (size_t)strtoull(argv[2], NULL, 10);
    const int rounds = atoi(argv[3]), warmup = atoi(argv[4]);
    float *x = allocate(K * sizeof(float));
    float *out[2] = { allocate(N * sizeof(float)), allocate(N * sizeof(float)) };
    double *expected = allocate(N * sizeof(double));
    uint8_t *w = allocate((N*K+4)/5);
    uint32_t rng = 0x631a27u;
    for (size_t k = 0; k < K; k++) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        x[k] = (float)((int)(rng & 1023)-512) / 1024.0f;
    }
    for (size_t i = 0; i < (N*K+4)/5; i++) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        w[i] = (uint8_t)(rng % 243);
    }
    for (size_t j = 0; j < N; j++) {
        double sum = 0;
        for (size_t k = 0; k < K; k++) {
            size_t e = j*K+k;
            unsigned byte = w[e/5];
            for (size_t slot = 0; slot < e%5; slot++) byte /= 3;
            sum += (double)x[k] * ((int)(byte%3)-1);
        }
        expected[j] = sum;
    }
    kernel kernels[2] = { run_reference, run_candidate };
    for (int i = 0; i < 2; i++) {
        kernels[i](out[i], x, w, K, N);
        check(out[i], expected, N, i);
    }
    printf("{\"verified_outputs\":%zu,\"samples_ms\":[", 2*N);
    volatile float sink = 0;
    for (int r = 0; r < rounds + warmup; r++) {
        double times[2];
        for (int t = 0; t < 2; t++) {
            int i = (r+t)%2;
            double start = now_s();
            kernels[i](out[i], x, w, K, N);
            times[i] = (now_s()-start)*1e3;
            sink += out[i][(size_t)r%N];
        }
        if (r >= warmup)
            printf("%s[%.9f,%.9f]", r == warmup ? "" : ",", times[0], times[1]);
    }
    printf("]}\n");
    for (int i = 0; i < 2; i++) check(out[i], expected, N, i);
    (void)sink;
    free(x); free(w); free(out[0]); free(out[1]); free(expected);
    return 0;
}
'''


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def shape(value):
    try:
        K, N = map(positive, value.lower().split("x"))
    except (ValueError, argparse.ArgumentTypeError):
        raise argparse.ArgumentTypeError("use positive KxN, e.g. 4096x4096") from None
    if K*N > (1 << 30):
        raise argparse.ArgumentTypeError("shape exceeds the benchmark's 2^30-MAC limit")
    return K, N


def summarize(raw, K, N):
    samples = raw["samples_ms"]
    if not samples or any(len(pair) != 2 or any(not math.isfinite(t) or t <= 0
                                               for t in pair) for pair in samples):
        raise ValueError("invalid timing samples")
    result = {"K": K, "N": N, **raw}
    for i, name in enumerate(("reference", "candidate")):
        times = [pair[i] for pair in samples]
        result[name] = dict(best_ms=min(times), median_ms=statistics.median(times),
                            mean_ms=statistics.mean(times),
                            best_gmac_s=K*N/min(times)/1e6)
    for metric in ("best_ms", "median_ms", "mean_ms"):
        result[metric.replace("_ms", "_speedup")] = (
            result["reference"][metric] / result["candidate"][metric])
    return result


def run(args):
    candidate = ROOT / "runtime/veloce_runtime.h"
    reference = args.reference_header.resolve()
    cc = shlex.split(os.environ.get("CC", "cc"))
    flags = [*FLAGS, f"-DVELOCE_THREADS={args.threads}",
             f"-DVELOCE_POOL={0 if args.threads == 1 else 1}"]
    cpu = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    report = {
        "measured_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": {"platform": platform.platform(), "cpu": cpu, "cores": os.cpu_count(),
                    "load_average": list(os.getloadavg())},
        "compiler": subprocess.run([*cc, "--version"], check=True, capture_output=True,
                                   text=True).stdout.splitlines()[0],
        "flags": flags, "threads": args.threads, "rounds": args.rounds,
        "warmup": args.warmup, "repeats": args.repeats,
        "reference_header_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "candidate_header_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        "cases": [],
    }
    with tempfile.TemporaryDirectory(prefix="veloce_gemv_compare_") as tmp:
        folder = Path(tmp)
        impl = folder / "impl.c"
        impl.write_text(IMPL)
        objects = []
        for name, header in (("reference", reference), ("candidate", candidate)):
            include = folder / name
            include.mkdir()
            (include / "veloce_runtime.h").write_bytes(header.read_bytes())
            obj = folder / f"{name}.o"
            subprocess.run([*cc, *flags, "-I", str(include), f"-DRUN_FN=run_{name}",
                            "-c", str(impl), "-o", str(obj)], check=True, capture_output=True,
                           text=True)
            objects.append(str(obj))
        driver = folder / "driver.c"
        driver.write_text(DRIVER)
        exe = folder / "compare"
        # Keep correctness checks outside -ffast-math: isfinite must stay real.
        subprocess.run([*cc, "-std=c11", "-O2", "-pthread", str(driver), *objects,
                        "-lm", "-o", str(exe)], check=True, capture_output=True, text=True)
        for K, N in args.shape or [(4096, 4096), (1536, 1536), (11008, 4096)]:
            for repeat in range(args.repeats):
                measured = subprocess.run([str(exe), str(K), str(N), str(args.rounds),
                                           str(args.warmup)], check=True, capture_output=True,
                                          text=True, timeout=600)
                case = summarize(json.loads(measured.stdout), K, N)
                case["repeat"] = repeat + 1
                report["cases"].append(case)
                print(f"K={K} N={N} repeat={repeat + 1} "
                      f"verified={case['verified_outputs']} "
                      f"best={case['best_speedup']:.3f}x "
                      f"median={case['median_speedup']:.3f}x "
                      f"mean={case['mean_speedup']:.3f}x", flush=True)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-header", required=True, type=Path)
    parser.add_argument("--json", type=Path, help="write all samples and build metadata")
    parser.add_argument("--rounds", type=positive, default=100)
    parser.add_argument("--repeats", type=positive, default=3, help="fresh processes per shape")
    parser.add_argument("--warmup", type=positive, default=5)
    parser.add_argument("--threads", type=positive, default=1)
    parser.add_argument("--shape", action="append", type=shape, help="repeatable KxN")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n{getattr(error, 'stderr', '') or ''}")


if __name__ == "__main__":
    main()
