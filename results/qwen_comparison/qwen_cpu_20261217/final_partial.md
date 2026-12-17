> ## FINAL-PARTIAL: run stopped by the user at 13:21 IST (17 Dec 2026)
>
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
