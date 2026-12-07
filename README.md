<p align="center">
  <img src="assets/logo.svg" alt="Veloce" width="420">
</p>

# Veloce

A **low-bit, zero-allocation programming language and AOT compiler for LLM
inference**, implementing the PRD and ERD in this repository.

Veloce treats sub-byte quantization as a first-class language feature, removes
imperative loops from tensor code, plans every buffer at compile time into a
static arena, and lowers ternary (1.58-bit) matrix multiplies to integer
add/sub. The compiler emits portable **C11** that builds into a self-contained
object with no runtime dependency.

```
 .vel source ──► lexer ─► parser ─► type/shape checker ─► static arena planner ─► C11 codegen ─► cc -O3 -march=native
                     │                 │                        │                      │
                 declarative      sub-byte dtype          liveness + buffer        static inline kernels,
                 tensor algebra   & shape inference       reuse (peak memory)      mmap'd weight blobs
```

## Quick start

```bash
# Compile a module to C
./velocec emit examples/transformer_block.vel -o build/tb.c

# Inspect the plan (trit matmuls, arena reuse)
./velocec check examples/transformer_block.vel

# Dump the compiler's internal entity graph (ERD.md entities)
./velocec erd examples/transformer_block.vel --format mermaid

# Build & run the tiny-LM inference demo
make demo

# Run the full test-suite (compiles + runs real C, checks vs. NumPy)
# (first run auto-creates .venv and installs NumPy from requirements-test.txt)
make test

# End-to-end examples: transformer vs NumPy, KV-cache decoding, and
# train -> ternarize -> deploy
make examples
make kv
make train

# Measure real kernel/model throughput against the PRD targets
make bench-throughput

# Print the capability model card embedded in a .veloce export
./velocec model-card examples/tiny_lm.veloce
```

## Brand assets

`assets/` holds the mark, the lockup and the icon set. Everything there is
generated — edit `assets/make_logo.py` and re-run it, never the SVGs by hand:

```bash
python3 assets/make_logo.py     # writes all of assets/, stdlib only
```

* `logo.svg` / `logo-light.svg` — lockup (mark + wordmark + tagline)
* `logo-mark.svg` / `logo-mark-light.svg` — mark alone, for avatars
* `logo-wordmark.svg` — wordmark alone
* `logo.png` (1024²), `logo-256.png`, `favicon.ico` (16–64 px)

The mark is a bold amber V — "veloce" — on the project's near-black slate.
A five-tick "one packed byte" motif was tried twice (below the vertex, then
inside its counter) and dropped both times: at every size it read as a separate
UI progress indicator or collided with the stroke, which made the mark weaker,
not richer.

Requirements: **Python 3.10+** and a **C11 compiler** (`cc`/`gcc`). The
compiler itself is stdlib-only; the test/example targets use NumPy as an
independent reference and run in an auto-created `.venv`.

## A taste of Veloce

```veloce
module transformer_block

dim T = 4
dim D = 16
dim F = 32

fn attention(q: f32[T, D], k: f32[T, D], v: f32[T, D]) -> f32[T, D] {
    let kt = transpose(k)            # [D, T]
    let scores = matmul(q, kt)       # [T, T]
    let probs = softmax(scores * 0.25)
    return matmul(probs, v)          # [T, D]
}

fn mlp(x: f32[T, D], w1: trit[F, D], w2: trit[D, F]) -> f32[T, D] {
    let h = matmul_trit(x, w1)       # [T, F]  — add/sub only, no multiply
    let a = silu(h)
    return matmul_trit(a, w2)        # [T, D]
}
```

No `for`/`while` loops in tensor code. `trit` weights are stored packed
(5 trits per byte); `matmul_trit` lowers to integer addition/subtraction.

## What's implemented

| Area | Feature | Status |
|------|---------|--------|
| **Language** | functions, typed `let`/`const`, multi-return, scalar `if`/`while`, casts, `extern` | ✅ |
| | first-class dtypes: `trit`, `fp16`, `f32`, `i32`, `i64`, `i8`/`u8`, `i4` (packed 2/byte) | ✅ |
| | declarative tensor ops: `matmul`, `matmul_trit`, `matmul_i4`, `rmsnorm`, `silu`, `relu`, `softmax`, `rope`, `embedding`, `embedding_seq`, `meanpool`, `transpose`, `argmax`, `+ - * /`, `@` | ✅ |
| | bias/row broadcasting, `dim` size bindings, `target`/`cache` directives | ✅ |
| **FR-1.1–1.3** | sub-byte types, automatic bit-packing (5 trits/byte, 2 `i4`/byte), matmul-free trit lowering | ✅ |
| **FR-2.1–2.2** | loop-free tensor algebra, elementwise operator fusion (single register loop) | ✅ |
| **FR-2.3** | implicit SIMD vectorization (delegated to the C compiler's autovectorizer) | ✅ (via `-O3 -march=native`) |
| **FR-3.1–3.2** | static liveness analysis + in-place arena buffer reuse | ✅ |
| **FR-3.3** | zero-copy `.veloce` mmap weight loading | ✅ |
| **FR-4.1** | portable C11 multi-target codegen | ✅ (C11 as the portable target) |
| **FR-4.2** | implicit cache-aware CPU parallelism | ✅ OpenMP / C11-threads backend, cache-aware split, bit-identical at any thread count |
| **NFR** | 100% deterministic execution; C ABI (`extern "C"`); static arena, no heap `malloc` | ✅ |

## Performance (measured, 4-vCPU dev VM)

`make bench-throughput` runs compiled C against the real `veloce_runtime.h`
kernels. Results below are dated; shared-host load changes absolute rates.
The current throughput artefact is from 2026-12-02; chunk-comparison rows
are historical November measurements.

| Metric | Measured | PRD target |
|--------|----------|------------|
| trit GEMV 4096×4096 (1 thread → 4 threads, 2026-12-02) | 12.21 → 18.72 GMAC/s (**1.53× speedup**) | — |
| trit GEMV read bandwidth (2026-12-02) | 3.74 GB/s = **39% of same-run peak** (decode-bound) | — |
| trit GEMV, four rows per pass vs one neuron at a time | **1.30–1.34×** median of 3 runs (K = 1024, 1536, 4096) | — |
| trit GEMV, two tokens per call vs one (shared weight pass) | **1.25–1.41× per token** (4096²: 7.59 → 10.71 GMAC/s, 2.21 → 1.57 ms/token) | — |
| trit GEMV, four tokens per call vs one (quarter the weight traffic) | **1.63× per token** (4096², one thread: 8.6 → 13.5 GMAC/s per token, 1.94 → 1.19 ms/token) | — |
| trit GEMV, three tokens per call vs one (a third the weight traffic) | **1.30–1.42× per token** (4096², one thread: 8.7–9.0 → 12.3–12.6 GMAC/s per token) | — |
| attention block (QK^T + softmax + AV, 2026-12-02) | 29.21 GFLOP/s | — |
| **end-to-end 275.6M ternary decoder** (2026-12-02, 6L, d=1536, ffn=6144, V=32000) | **20.12 tok/s one thread, 28.31 two, 15.77 four**; verify rel err 1.44e-6 | — |
| same model, **KV-cached** decode (2026-12-02, 32 tokens, 64 slots/layer, 2 tokens/call) | **30.36 tok/s one thread, 47.48 three, 16.52 four**; verify rel err 1.47e-6 | — |
| projected 7B-class decode (2026-12-02) | **2.89 tok/s** (compiled layer: 3.73 tok/s; same-run bandwidth ceiling 7.18 tok/s) | ≥ 15 tok/s (**5.19× short**) |
| 7B-shaped layer split (1 thread, 2026-12-02) | **93.9% matmul**: 25.55 ms matmul, 0.082 ms elementwise, 27.22 ms whole layer; residual includes timing noise | — |
| weight footprint (7B-class) | 1.3 GB vs 13.2 GB fp16 (90% saved) | ≥ 80% smaller ✅ |
| compile time (2026-12-02) | 3.14 ms | < 2 s ✅ |
| heap allocation in generated C | none | zero ✅ |

The 7B-class target remains **FAIL**. In the 2026-12-02 run the four-thread
streaming probe reaches 9.48 GB/s (7.18 tok/s bandwidth ceiling), while trit
GEMV streams 3.74 GB/s. These figures are host-state measurements, not hardware
constants or evidence of a regression against an older unpaired run.

The kernel groups four output rows that share a byte phase: rows
`j, j+p, j+2p, j+3p`, with `p = 5/gcd(K,5)`. Its AVX2 inner loop now reads
four consecutive packed bytes through one alignment-safe 32-bit load per row,
then selects the same four float-LUT rows and keeps the same two accumulator
chains and reduction order. Flat base-3 storage, `.veloce` compatibility,
thread splitting, scalar tails and the portable fallback are unchanged.

`benchmarks/bench_gemv_compare.py` compiles a reference header and the current
header with identical flags in separate translation units, then alternates
which runs first in one process. It checks both against scalar base-3 decode
before and after timing. JSON retains every sample, header hashes and build
flags, and reports best, median and mean separately. Reproduce the comparison
against the last pre-change revision with:

```sh
git show f5b3232:runtime/veloce_runtime.h > build/reference_runtime.h
.venv/bin/python benchmarks/bench_gemv_compare.py \
    --reference-header build/reference_runtime.h --rounds 300 --repeats 3 \
    --json build/gemv_compare.json
```

Where the remaining time goes is measured, not assumed.
`benchmarks/probe_gemv_m1_ceiling.c` prices the *headroom*: the shipped loop
runs at **8.72 GMAC/s** (4096²) and **8.81** (K=1531), against **21.55 / 19.50**
with the weight operand replaced by a register constant — **2.2-2.5×**.

`benchmarks/probe_gemv_m1_chain.c` then separates the three candidate *causes*
by changing exactly one thing at a time, keeping the real weight stream, the
real byte extract, the sixteen LUT loads and the sixteen FMAs of the shipped
block loop. Interleaved medians as a ratio to shipped, four fresh processes:

```
4096² (1 thread)                 x vs shipped
A  shipped, extract -> LUT load      1.00    8.0-8.4 GMAC/s
Q  index from the loop counter       1.64-1.71
J  no weight stream (bytes from LCG) 0.97-1.01
K  LUT masked into one cache line    0.88-0.93
M  four dwords hoisted before chains 1.03-1.06
P  one block of lookahead            0.86-0.88
```

The same ordering holds at K=11008 (**Q 1.72×**, J 0.88×, K 0.88×) and K=1531
(**Q 1.73×**, J 1.04×, K 0.95×). So the 1.6-1.7× is the *byte extract feeding
the LUT address*, not the weight bandwidth (J is free) and not the table
footprint (K is slower, not faster) — the earlier reading that "the LUT fetch
costs nothing" came from variants that replaced a load with a
`vpbroadcastd` from a GPR, which is not a freed instruction. GCC emits
`movzbl`/`salq $5` per byte and folds them into a scaled-index memory operand
on the `vfmadd231ps`, spilling all eight accumulators to the stack; reordering
the chain (M, P), widening the loop (two blocks, 0.98-1.03×), a byte-view
extract (0.90-1.04×) and an `int32` trit table (0.87-0.93×) were all measured
and none helps. That ruled out the *rescheduling* family by name: variant **R**
splits the four rows into pairs so only four accumulators stay live (0.87-0.96×,
so the spill is not the cost) and variant **S** software-prefetches the weight
stream (0.87-1.01×, so load latency is not the cost). `probe_gemv_aludigit.c`
then tries the layout change — an 8-row block interleave where a word feeds
eight lanes and base-3 digits are decoded with `vpmulld`/`vpsrld` instead of a
`LUT[byte]` load: **0.46-0.62×**, worse at every K, so even removing the LUT
load does not pay once eight live vectors have to be scheduled.
`probe_gemv_bytealigned.c` closes the last layout family by attacking the
kernel's **5-of-8 lane waste** directly: one trit per byte (**B8**, minimal
`vpmovsxbd`+`cvtdq2ps` decode, 5× the weight bytes) measures **0.93-0.98×** and
four trits per 2-bit byte (**B2**, only 1.25× the bytes but a `vpsrlvd` unpack)
**0.67-0.78×**, so even full lanes with ~1.6× fewer FMAs lose to the base-3 LUT
loop — lane utilisation is not the lever either. This is a decoder *layout*
problem, and every layout that removes the dependent load or the lane waste
costs more than it saves. `cc -O3 -march=native benchmarks/probe_gemv_m1_chain.c`
(and `probe_gemv_aludigit.c`) is self-contained, and
`test_probe_gemv_m1_chain_isolates_the_extract` compiles and runs all three,
checks A/M/P/R/S against a scalar base-3 reference at K=64/203/1003/1531, fails
if Q stops isolating the extract, if J/K stop removing what they claim, or if
R/S, the 8-row ALU layout, or the byte-aligned B8/B2 layouts ever beat shipped. The committed
`benchmarks/gemv_word_load_results.json` records three fresh
processes per shape, 300 timed pairs each: one-thread median speedups are
**1.017–1.033× at 4096²**, **1.020–1.039× at 1536²** and
**1.040–1.042× at K=11008/N=4096**. Best-time ratios are larger (up to 1.314×),
so they must not be presented as typical speedups. Four-thread measurements
in `benchmarks/gemv_word_load_threads4.json` are mixed (4096² median
0.996–1.055×); no four-thread speedup is claimed. This is a small single-query
optimization, not a solution to the 7B target. A guard-page regression checks
344 matrix shapes through both
AVX2 and portable paths, including partial tiles and widths around the first
23-element vector-load boundary; three index/bounds mutations fail it.

Historical layer investigation (2026-11-22):
`bench_throughput.py --layer-profile` answers this without fitting end-to-end
times: it compiles the layer and
times it as a whole, then times the same seven trit matmuls one by one and the
elementwise work separately, all in one process with means over ten
interleaved repetitions. Result at 1 thread: **25–27 ms in matmuls,
0.08 ms in `silu` + multiply, 96–98% of the layer is matmul** (non-matmul
1.2–4.7% across runs, the remainder being arena dispatch). The same module also
caught a stale claim: the compiled layer used a two-matmul MLP while the
projection assumed three, so its `GMAC` was 29% too high (202.6M vs 157.3M MACs
per layer). The layer now runs the real three-matmul SwiGLU shape (`w1`, `w3`,
`w2`), so its per-token work matches the projection — at the cost of the ~29%
more real arithmetic that had been missing, which is why the same-run compiled
figure measured **1.6 tok/s** rather than the pre-fix 3.3–4.4
(host-load dependent).

The mid-size number is a *real* end-to-end run, not a projection:
`benchmarks/bench_midi_lm.py` generates a 275.6M-ternary-parameter decoder with
deterministic weights, writes it as a `.veloce` file, renders the module with
`veloce/lmmodule.py` (the same text as `examples/midi_lm.vel`, which a test
keeps in sync), compiles it and times the generated C against the mmap'd file.
`--config D=2048 --config F=5632 --config layers=7` measures a second,
0.5B-shaped network from the same command; `make bench-midi-05b` does it.
In the 2026-12-02 artefact the eager path measures 20.12/28.31/15.00/15.77 tok/s
at 1/2/3/4 threads; the cache measures 30.36/33.15/47.48/16.52 tok/s.
Both match NumPy (relative errors 1.44e-6 and 1.47e-6) and hash identically
across thread counts within each build. Four threads are slower than one in
this noisy run, unlike the historical 2026-11-20 result (62.9 eager / 63.6
cached tok/s on four); these independent runs do not measure a kernel speedup.
The cached driver decodes **two tokens per call**, so the attention mask
carries one row per query row
(`i32[T, CT]`) and different rows hide different slots -- a mask read as a
single broadcast row would change the logits. The two tokens also share one
weight pass: the two-row GEMV decodes each packed byte and LUT row once and
feeds both query rows from it, which is where the 0.99× → 1.37× came from,
and its result is bit-identical to two one-row passes (tested). Four tokens
per call now run a four-query kernel: two output rows at a time, 16
accumulators, each packed byte and LUT row shared by all four rows — 4096² measures
1.94 → 1.19 ms per token (1.63×, one thread, three runs), bit-identical to
four one-row passes. Three tokens per call run a three-query kernel the same
way: two output rows at a time, 12 accumulators, each packed byte and LUT row
shared by all three — 4096² measures 5.58 → 4.02 ms per token (1.40–1.42×, one
thread, three runs), bit-identical to three one-row passes. Until 2026-11-20 four threads were *slower* than one: the work split
clamped the chunk to `VELOCE_PAR_GRAIN` *elements*, which handed every loop
with fewer than 512×lanes items to a single worker (a 4096² two-row GEMV ran
at 1.06 CPUs utilised). With the grain treated as a byte budget, four threads
now scale the decode 2.5× and the cached decode 1.89×; the rest of the
shortfall is the kernel's decode-bound inner loop, not the team.

The VM is shared, so numbers vary run to run; every benchmark reports medians
and best-of-N, plus a same-run streaming-bandwidth probe so a tok/s figure can
be read against what the host can actually deliver.

`benchmarks/results.json` and `benchmarks/midi_lm_results.json` hold the last
full runs; the midi_lm file carries the eager *and* cached (KV-cache) numbers
in one place. All are stamped with `measured_at` (UTC) and the CPU they were
taken on, because a figure is only comparable against the host state that
produced it. `make bench-midi` regenerates the midi_lm artefact with
`--cached --cached-chunk 2`, so the cache block cannot go missing again and
the recorded decode goes through the per-row mask kernel rather than the
broadcast one.

## Serving & export scope

Three export/serving paths exist, each exercised by a `make` target:

| Path | Scale | Command |
|------|-------|---------|
| QAT train → ternarize → pack → compile → mmap-deploy | 26.9k params (92% ternary) | `make train` |
| Production packing → `.veloce` → mmap'd forward pass | 275.6M ternary params | `make bench-midi` |
| 1B-class ternary decoder → eager + KV-cache decode | 1.06B params (990M trits, 329 MB file) | `make model-1b` |

`make train` is the full quantization-aware-training loop: a NumPy trainer
trains with a straight-through ternary estimator, `weights.save_veloce` writes
the packed file, `velocec` compiles the `.vel` module to C, and the resulting
binary memory-maps the weights and serves predictions (32/32 match the NumPy
reference). `make bench-midi` takes the same export path at 275.6M parameters
and measures real decode throughput from the memory map.

`make model-1b` compiles and runs an 18-layer, d=2048 decoder with 990M ternary
weights (329 MB mmap) on this 4-vCPU box: **7.25 tok/s on one thread**, 12.42 on
two, 11.0 with a 64-slot KV cache on four, one logit hash across every thread
count. The weights are initialised, not trained — the number measures the runtime,
not language ability; `models/veloce-1b/README.md` states that limitation in full.

The training demos are separate and self-contained: `make train-native` (a
hand-written C byte-LM trainer, 262 steps/s, bit-identical reruns),
`make bigram` (closed-form bigram MLE, 4.2838 bit/byte) and
`benchmarks/np_baseline_same_arch.py` (the same architecture in NumPy, 229.8
steps/s); all three read `data/corpus.txt`, which `make corpus` regenerates from
this repository's own documentation.

Not implemented: QAT at 100M+ parameter scale. Training a 275M-parameter
model needs GPUs and days; the mid-size harness therefore uses deterministic
pseudo-random weights and measures *throughput*, not quality. The serving
runtime, packing, and mmap path are identical either way, so a QAT-trained
checkpoint at that scale would drop into the same `.veloce` file format.

## Model capability defaults

Every `.veloce` export carries a **capability model card**. The default profile
defines four pillars — deeper specialist knowledge, richer world
understanding, stronger coding and agentic behaviour, and real-world task
focus — each with a status of `declared`, `trained`, or `verified`. `trained`
and `verified` require attached evidence; `declared` is explicitly not a
capability claim. The compiler enforces this when writing and reading cards:

```bash
./velocec model-card examples/tiny_lm.veloce   # prints the embedded card
```

Both current checkpoints (the 27k-parameter QAT classifier and the 275.6M
throughput demonstrator) declare all four pillars at `declared`. Veloce is the
inference compiler — the capabilities themselves come from the trained model,
not from the language. See [`docs/model-capabilities.md`](docs/model-capabilities.md)
for the full contract and the metrics each pillar is evaluated with.

See [`docs/implementation-status.md`](docs/implementation-status.md) for the
exact FR-by-FR mapping and [`docs/language.md`](docs/language.md) for the
language reference.

## Repository layout

```
velocec                 compiler driver (build / emit / check / erd / ast)
veloce/                 the compiler
  lexer.py parser.py ast.py
  typecheck.py          resolution, type & shape checking, purity
  memplan.py            static liveness + arena allocator
  codegen.py            C11 lowering (+ operator fusion)
  lmmodule.py           renders a decoder .vel module from a shape config
  erd.py                internal-entity introspection (ERD.md)
  weights.py            .veloce weight-file format (zero-copy) + VeloceFile reader
  capabilities.py       default capability profile + model-card builder/validator
runtime/veloce_runtime.h  static-inline kernels: arena, trit unpack, matmul, parallel work splitting (FR-4.2), …
examples/               hello.vel, transformer_block.vel, tiny_lm.vel, midi_lm.vel
                        (generated by veloce/lmmodule.py), kv_decode.vel,
                        tiny_lm_cls.vel (trained classifier)
  run_transformer.py    transformer layer vs NumPy reference
  train_tiny_lm.py      train (QAT) -> ternarize -> pack -> compile -> mmap-deploy
demo/tiny_lm.c          runnable inference demo driver
benchmarks/bench_throughput.py  real throughput vs PRD targets (GMAC/s, tok/s, roofline)
benchmarks/bench_midi_lm.py     end-to-end 275.6M ternary decoder (--config for other shapes)
tests/test_veloce.py    end-to-end test-suite (40 tests, incl. FR-4.2)
tests/test_compiler.py  front-end / codegen / packing / model-card suite (40 tests)
requirements-test.txt   NumPy pin for the auto-created .venv
```

## Design notes

* **Compute dtype is `f32`; `trit`/`fp16` are storage dtypes** — activations
  stay in float, weights are quantized on disk and decoded/used in the kernel.
  This mirrors real low-bit inference engines.
* **Trit packing is flat, base-3, 5 per byte** — the same layout the C runtime
  writes and the `.veloce` file stores, so mmap'd weights are used in place.
* **`matmul_trit(x, w)` takes `w` shaped `[out, in]`** (the LLM weight layout)
  so the reduction runs over `in` and lowers to `acc += x[k]` / `acc -= x[k]`.
* **The arena is per-function `static`** — a direct realisation of "0 bytes
  allocated on the heap during inference".
