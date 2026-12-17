# Qwen3-VL-4B vs baseline perception - run lfm_rules_20261217

All numbers below are local measurements from this run on a desktop x86-64 CPU (no GPU, no Qualcomm hardware). Nothing here is AR1 / HTP / Adreno data.

## Environment

- CPU: Intel(R) Xeon(R) Processor (8 logical CPUs, ISA avx2, avx512f, avx512_vnni, amx_tile, amx_int8, amx_bf16), RAM 15.63 GB, Linux-6.12.115+-x86_64-with-glibc2.41, Python 3.12.16
- Qwen: Qwen/Qwen3-VL-4B-Instruct-GGUF@1cd86afb9a95 (Apache-2.0), LLM Q4_K_M, mmproj F16, context 4096, max tokens {'parking': 128, 'product': 160, 'object_match': 48}, prompts {'parking': 'parking-v1', 'product': 'product-v1', 'object_match': 'object-match-v1'}, decoding: temperature 0, top_k 1, seed 42, cache_prompt=false, --cache-ram 0, 1 slot, offload: -ngl 0 --no-mmproj-offload
- llama.cpp b13401 (e9be3d8), Release, GGML_NATIVE=ON, CPU only, LLAMA_CURL=OFF, LLAMA_OPENSSL=OFF, static
- Images: source frames {'parking_and_products': '1280x720 JPEG', 'objects': '1280x720 JPEG'}; Qwen label/scene longest side 896/896 px, reference tiles [224, 126] px; parking frames read by Qwen: up to 3 of 5 (early stop on 2 agreeing)
- Baseline precision: YOLOv8n FP32 ONNX, MobileNetV3-Small FP32 TFLite, PP-OCRv5 mobile det/rec FP32 ONNX

## Accuracy on unique cases (perception only, fixed commands, 4 threads)

Unique cases are counted once (decoding is deterministic); timing repetitions are reported separately. 'untuned' excludes every fixture inspected while the prompts were written (parking p01/p09/p12, products pr03/pr05/pr06/pr08/pr14, COIL object 13 and the first unknown query tried).

### Parking

| mode | subset | exact fields (readable signs) | multi-number sign flagged | non-sign correctly empty | avoidable refusals | wrong field values | clarifications | median latency ms |
|---|---|---|---|---|---|---|---|---|

### Shopping labels

| mode | subset | identity (name+pack), all cases | price+currency+MRP exact (readable) | full success (readable) | conflict/missing handled | unsupported prices | clarifications | median latency ms |
|---|---|---|---|---|---|---|---|---|

### Savings arithmetic from each mode's own readings (Decimal, Python)

| mode | previous -> current | expected saving / % | computed saving / % | correct |
|---|---|---|---|---|

### Personal objects (anonymous-ID selection for qwen; calibrated cosine for baseline/hybrid)

| mode | set | subset | top-1 known | false accepts (unknown) | false rejects | wrong identity | abstentions (invalid output) | overall | median latency ms |
|---|---|---|---|---|---|---|---|---|---|

'coil_test' = COIL-100 object photographs composited on synthetic scenes (10 enrolled objects x 3 views; unknown queries include similar bottles); 'real_photo' = Wikimedia photographs (1 reference view, held-out objects as unknowns); 'real_aug' = synthetic augmentations of those photos. Baseline/hybrid latency here is per query with cached gallery vectors.

### Accuracy difference vs baseline (percentage points)

| metric | subset | baseline | hybrid | qwen |
|---|---|---|---|---|

### Models that actually ran (routing)

| mode | story | models invoked (union over cases) | forbidden-model attempts |
|---|---|---|---|
| lfm | parking | lfm3vl | none |
| lfm | products | lfm3vl | none |

## Qwen internals (every Qwen request in this run)

Vision encode = mtmd vision-encoder forward pass (llama.cpp debug-log timestamps); image-token decode = LLM pass over the image tokens; prompt ms = llama.cpp prompt processing (includes both); TTFT measured client-side on the streamed response. Means over requests.

| task | threads | requests | preprocess | vision encode | image-token decode | prompt tokens | prompt ms | TTFT | output tokens | decode tok/s | time to validated JSON | total p50 / p95 | invalid | timeouts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| parking | 4 | 113 | 5 | 5563 | 3662 | 631 | 7421 | 7449 | 75 | 15.19 | 16357 | 9890 / 44061 | 0 | 1 |
| product | 4 | 31 | 4 | 2166 | 1748 | 671 | 7993 | 8023 | 89 | 18.44 | 13021 | 8936 / 14003 | 0 | 0 |

Invalid / failed responses by reason: timeout: 1

Not separately measurable with llama-server: vision-transformer vs projector split (reported together as vision encode).

## Paired comparison on identical cases


## Trial counts vs specification

| item | specified | actual |
|---|---|---|

Resume command (completes the specification counts in the same run directory; finished trials are skipped):

    python -m b_recall compare --backends baseline,qwen,hybrid --device cpu --threads 1,4 --warmup 10 --runs 100 --workflow-runs 30 --seed 42 --offline --run-id lfm_rules_20261217

