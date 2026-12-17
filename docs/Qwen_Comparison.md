# Qwen3-VL-4B vs baseline perception (FINAL-PARTIAL)

Full report: [results/qwen_comparison/qwen_cpu_20261217/report.md](../results/qwen_comparison/qwen_cpu_20261217/report.md); demo script: [demo_script_90s.md](../results/qwen_comparison/qwen_cpu_20261217/demo_script_90s.md).

> The comparison was stopped on request before every planned phase finished. Everything below comes from
> completed, measured trials only. Nothing missing has been estimated or filled in.
>
> | phase | status |
> |---|---|
> | accuracy, 4 threads: baseline / qwen / hybrid, all 247 unique cases each (55 parking, 30 products, 162 objects) | measured |
> | state transitions (yes / no / cancel / new command / 10 s expiry / restart / stale), 4 threads: all three modes | measured |
> | workflow replays, 4 threads: baseline 30 per story | measured |
> | workflow replays, 4 threads: qwen 5 per story (agreed minimum 5) | measured |
> | workflow replays, 4 threads: hybrid, planned 5 per story | **partial**: 4 parking, 4 object_memory, 3 price_comparison completed replays; interrupted mid-run. Shown for reference only, labelled partial |
> | standalone per-model timing, 4 threads (baseline 100 runs; Qwen 20 timed calls per prompt) | **not measured** |
> | workflow replays, 1 thread: baseline 30 per story | **not measured** |
> | standalone per-model timing, 1 thread (baseline 100 runs; Qwen 10 timed calls per prompt) | **not measured** |
> | Qwen workflow replays at 1 thread | not planned (agreed 0) |
>
> Latency figures in this report are per-case accuracy latencies and end-of-speech-to-first-audio workflow
> latencies recorded at 4 threads. There are no isolated per-model standalone timings (warmup + repeated runs).
> Another job shared the VM during part of the run (from about 10:29 IST), which may have affected timings.
> Resume command (only if the remaining phases are wanted): `python -m b_recall compare --backends baseline,qwen,hybrid --device cpu --threads 1,4 --warmup 10 --runs 100 --workflow-runs 30 --seed 42 --offline --run-id qwen_cpu_20261217 --qwen-runs-t4 20 --qwen-runs-t1 10 --qwen-warmup 2 --qwen-workflow-runs 5 --qwen-workflow-runs-t1 0`

## Recommendations per story and one-VLM verdict (FINAL-PARTIAL, measured data only)

Scope: desktop x86-64 CPU, 4 threads, offline. Nothing here was measured on Qualcomm hardware. Standalone
per-model timing at 1 and 4 threads was not measured (run stopped).

### Summary table (4 threads)

| story | metric | subset | baseline | qwen | hybrid |
|---|---|---|---|---|---|
| parking | exact fields, readable signs | full | 48/48 (100%) | 46/48 (95.8%) | 46/48 (95.8%) |
| parking | exact fields, readable signs | untuned | 40/40 (100%) | 39/40 (97.5%) | 39/40 (97.5%) |
| parking | median per-case latency | full | 625 ms | 39,405 ms | 38,179 ms |
| shopping | full success, readable labels | full | 20/26 (76.9%) | 26/26 (100%) | 26/26 (100%) |
| shopping | full success, readable labels | untuned | 15/18 (83.3%) | 18/18 (100%) | 18/18 (100%) |
| shopping | identity (name+pack) | full / untuned | 26/30 / 17/20 | 30/30 / 20/20 | 30/30 / 20/20 |
| shopping | conflict/missing handled | full / untuned | 2/4 / 2/2 | 3/4 / 1/2 | 3/4 / 1/2 |
| shopping | median per-case latency | full | 151 ms | 23,471 ms | 22,755 ms |
| objects | overall correct | full | 120/162 (74.1%) | 145/162 (89.5%) | 120/162 (74.1%) |
| objects | overall correct | untuned | 116/155 (74.8%) | 140/155 (90.3%) | 116/155 (74.8%) |
| objects | false accepts, unknown objects | full | 17/82 (20.7%) | 6/82 (7.3%) | 17/82 (20.7%) |
| objects | median per-case latency | full | 35 ms | 31,238 ms | 44 ms |
| workflow parking | turns passed; vision-turn e2e p50 | - | 210/210; 784 ms (30 replays) | 35/35; 39,137 ms (5 replays) | 28/28; 43,692 ms (4 replays, partial) |
| workflow objects | turns passed; vision-turn e2e p50 | - | 324/330; 186 ms (30 replays) | 55/55; 530 ms over all vision turns, 16,221 ms on the recognition turn that calls Qwen (5 replays) | 44/44; 212 ms (4 replays, partial) |
| workflow shopping | turns passed; vision-turn e2e p50 | - | 210/210; 544 ms (30 replays) | 35/35; 24,975 ms (5 replays) | 21/21; 27,149 ms (3 replays, partial) |

Untuned = full set minus the fixtures inspected while writing the prompts (parking p01/p09/p12, products
pr03/pr05/pr06/pr08/pr14, COIL object 13 and the first unknown query tried).

### Parking: retain baseline
The baseline read every readable sign exactly (48/48 full, 40/40 untuned). Qwen and hybrid each made 2 wrong
field values: p09 low-light, where the pillar number was read as a bay, and p13, a conflicting 047-vs-048 sign
where Qwen/hybrid answered 048 while the baseline answered the labelled 047. Neither flagged the conflict, and
in the transition script none of the three modes flagged the p13 conflict (step failed in all modes, no write
happened because the pending action was not confirmed). Qwen/hybrid take about 62-63x the baseline latency per
case and about 39-44 s per spoken parking turn. Recommendation: **retain** the PP-OCRv5 baseline for parking.

### Shopping: replace labels with Qwen only if ~25 s per label turn is acceptable; otherwise hybrid as an optional accuracy mode
Qwen and hybrid read every readable label fully (26/26 full, 18/18 untuned) versus the baseline 20/26 and 15/18,
and identified every product (30/30 vs 26/30). On conflict/missing handling they were 3/4 vs 2/4 on the full set
but 1/2 vs 2/2 on the untuned subset, with one unsupported price. The gain costs about 153-155x latency
(about 23 s per label, about 25-27 s per spoken shopping turn vs 544 ms). Savings arithmetic was correct for
every mode. Recommendation: **retain baseline by default** for responsiveness; **hybrid (Qwen labels)** is the
accuracy option where a ~25 s answer is acceptable. Not a default replacement.

### Personal objects: retain baseline (YOLOv8n + MobileNetV3) for responsiveness; Qwen is more accurate
Qwen object matching was clearly more accurate: overall 145/162 vs 120/162 (untuned 140/155 vs 116/155), false
accepts 6/82 vs 17/82, and 35 disagreements in Qwen's favour vs 10 in the baseline's. It costs a median
31.2 s per query (872x), and its reference views live only in memory, so after a restart the user must show the
object again (observed in the qwen workflow replay: "I don't have reference views ... in this session").
One query timed out and was turned into a clarification. Hybrid uses the baseline object pipeline, so its object
accuracy equals the baseline. Recommendation: **retain** the baseline for objects; Qwen matching is an accuracy
option only if tens of seconds per query and re-enrolment after restart are acceptable.

### Workflows (spoken replays): retain baseline
All modes had zero unintended and zero missing writes in transitions and workflow replays. Qwen passed 125/125
workflow turns and hybrid 93/93 (partial), baseline 744/750 (6 failed turns in 2 object_memory replays, caused by
a speech-recognition miss). Transitions passed 38/39 steps in every mode, the one failure being the p13 conflict
step. But Qwen/hybrid vision turns take about 25-44 s for parking and shopping, against under 1.2 s for the
baseline. Recommendation: **retain baseline** for interactive use.

### Verdict: can one VLM replace all three vision components?
**No, not on this desktop CPU.** Qwen3-VL-4B can read labels and match objects, and it is more accurate than the
baseline on shopping labels and personal objects, with no loss of write safety (0 unintended writes) and no
hidden calls to the baseline models in qwen mode. It loses parking accuracy slightly (46/48 vs 48/48) and is
62x-872x slower per perception case, with about 6.5 GB peak RSS for the llama-server in addition to the Python
process. The measured evidence supports keeping the baseline pipeline and, optionally, offering hybrid mode
(Qwen for labels) where accuracy matters more than a response within about a second.

### Caveats
- Standalone per-model timings (baseline and Qwen, 1 and 4 threads) were not measured; hybrid workflow replays are partial.
- Qwen/hybrid workflow counts are 5 and 3-4 replays per story, vs 30 for the baseline.
- Parking signs and price labels are synthetic; object samples are COIL-100 composites plus Wikimedia photos.
- Latencies are from a shared VM; another job ran on it from about 10:29 IST.

## Modes and commands

See README, section 'Optional Qwen3-VL perception backend', and docs/Architecture.md section 9. Tests: tests/test_qwen.py (routing guard, schema/evidence checks on mocked outputs, no write on invalid/conflicting output, transitions per mode, re-enrolment after restart, loopback-only offline guard, real image conditioning).
