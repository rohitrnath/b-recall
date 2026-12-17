# B Recall pipeline decision (17 Dec 2026, final from the data collected)

This is based on measured runs only:
- qwen_cpu_20261217: final, partial. The Qwen run was stopped by the user.
- lfm_cpu_20261217, lfm_rules_20261217 and lfm_router_20261217: partial. The LFM runs were stopped by the user.

Full tables are in results/lfm_comparison/lfm_cpu_20261217/report.md and pipeline_table.md. Latencies from contended or partial phases are not used as headlines.

## Accuracy (4 threads; full set / untuned subset)
The untuned subset excludes pr03, pr05, pr06, pr08, pr14, p09 and p12, plus the tuned object set.

| pipeline | parking exact | shopping success | objects overall | object false accepts |
|---|---|---|---|---|
| baseline | 48/48 / 40/40 | 20/26 / 15/18 | 120/162 (74.1%) / 74.8% | 17/82 (20.7%) |
| qwen | 46/48 / 39/40 | 26/26 / 18/18 | 145/162 (89.5%) / 90.3% | 6/82 (7.3%) |
| hybrid (Qwen labels + baseline objects) | 46/48 / 39/40 | 26/26 / 18/18 | 120/162 / 74.8% | 17/82 |
| lfm (frozen v1 prompts) | 10/48 / 9/40 | 1/26 / 0/18 | 63/162 (38.9%) / 39.4% | 75/82 (91.5%) |
| lfm-hybrid | 11/48 / 10/40 | 1/26 / 0/18 | 120/162 / 74.8% | 17/82 |
| lfm+rules (LFM transcribes, rules parse) | 46/48 / 38/40 | 25/26 / 18/18 | not measured | not measured |
| lfm-router (OCR parking, LFM+rules shopping, baseline objects) | 48/48 / 40/40 | 25/26 / 18/18 | 120/162 / 74.8% | 17/82 |
| cascade: baseline + Qwen confirms object matches (composed) | 48/48 / 40/40 | 22/26 / 17/18 | 131/162 (80.9%) / 81.9% | 1/82 (1.2%) |
| cascade: baseline + Qwen decides objects in score band (composed) | 48/48 / 40/40 | 22/26 / 17/18 | 137/162 (84.6%) / 85.8% | 8/82 (9.8%) |

State transitions: baseline, qwen, hybrid and lfm-router each passed 38/39. lfm passed 16/39 and lfm-hybrid 24/39, because LFM's JSON field filling failed on the frozen prompts.

## Clean runtimes
- Baseline components, standalone and isolated, p50 at 4 threads / 1 thread: OCR 114 / 290 ms, YOLOv8n 29 / 74 ms, MobileNetV3 3 / 3 ms.
- LFM3-VL-2B standalone and isolated, p50 at 4 threads: parking prompt 9.3 s, product prompt 10.2 s, object prompt 13.4 s. The 1-thread LFM standalone run is contended.
- Qwen standalone was not measured. Its accuracy-phase per-case medians at 4 threads were parking 39.4 s, shopping 23.5 s and objects 31.2 s.
- lfm-router has no clean per-story latency: its workflow at 4 threads is contended and its workflow at 1 thread is partial. Its components are the baseline for parking and objects, and one LFM product call (p50 10.2 s at 4 threads) for shopping.

## Per story
- **Parking: baseline.** It is exact (48/48) in well under a second. Qwen and LFM+rules are slightly worse and take seconds.
- **Shopping: LFM transcription + rules parser** (as used in lfm-router). It gets 25/26 against 20/26 for the baseline and 26/26 for Qwen, at about 10 s per label call at 4 threads on this CPU, versus about 23.5 s for Qwen. If shopping must answer in under a second, use the baseline and accept the lower accuracy.
- **Objects: baseline** (YOLOv8n + MobileNetV3), at tens of milliseconds. Qwen is more accurate (89.5%, false accepts 7.3%) but takes about 31 s per query. The composed "baseline + Qwen confirms a match" cascade cuts false accepts to 1/82, but only by adding a Qwen call (about 31 s) on the 74/162 queries where the baseline reports a match. LFM cannot select objects (91.5% false accepts).

## Overall hackathon pick: **lfm-router**
- Accuracy: it ties baseline on parking (48/48) and objects, and reaches 25/26 on shopping, close to Qwen's 26/26. Its transitions pass 38/39, the same as baseline.
- Latency: parking and objects stay at baseline speed. Shopping pays one LFM call of about 10 s at 4 threads, roughly half of Qwen's per-case shopping latency.
- Size and memory: the LFM files are about 1.48 GB, against about 3.33 GB for Qwen. The llama-server peak RSS was about 2.8-3.1 GB, against 6.6 GB for Qwen.
- Caveat: these are CPU measurements on a Xeon. Nothing here was measured on AR1 or glasses hardware. Qualcomm's published LFM3-VL-2B figures (Q4_0 token rates on phone and Dragonwing chipsets) are in docs/published and are not local measurements.
- If the demo needs every answer in under a second, **baseline** is the fallback. It is weaker only on shopping labels.

## Live test on the user's photos
- Baseline and lfm-router behaved the same way.
- The bottle and the phone were remembered and recalled across sessions, and the negatives were rejected.
- "what did I ask you to remember?" and "have you seen this?" were not understood. The intent parser needs these phrases.
- The van's plate and colour cannot be stored. OCR read HP 66B 0716, but there is no vehicle memory. This is a design gap: a vehicle record (plate, colour, location, time) would close it.

## Earlier decisions (unchanged)
- YOLOv8n stays the default detector. D-FINE-N's gain was measured on synthetic data.
- TinyCLIP is not adopted. FunctionGemma alone is not usable. The rules-first parser hybrid is optional.
- The default mode stays baseline. lfm, lfm-hybrid, lfm-router and the rules parser are opt-in.

## Not done
- lfm_rules512 (512 px labels) and lfm_parkv2 (parking prompt v2) never ran.
- lfm and lfm-hybrid workflow timing is missing. The demo.py crash is fixed in b9e180e but the jobs were not rerun.
- lfm-router workflow at 1 thread is partial (11/15 replays).
