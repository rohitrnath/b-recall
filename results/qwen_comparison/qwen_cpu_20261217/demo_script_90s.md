# 90-second demo script: baseline vs Qwen3-VL vs hybrid (run qwen_cpu_20261217, FINAL-PARTIAL)

All numbers are measured on the desktop x86 CPU at 4 threads in this run. Use `--offline`.

| time | action | say / show |
|---|---|---|
| 0-10 s | Show the three modes | `perception.mode`: baseline (OCR + YOLOv8n + MobileNetV3), qwen (Qwen3-VL-4B on llama.cpp CPU), hybrid (Qwen for labels, baseline for objects). |
| 10-30 s | Parking, baseline then qwen | "remember where I parked" on p01 (B2, zone C, bay 047), then "yes". Baseline 48/48 exact, median 625 ms; Qwen 46/48, median 39.4 s. |
| 30-50 s | Shopping label, baseline then qwen | "remember the price of this product" on pr01, then "yes"; "is this cheaper than last time" on pr02: save 50 rupees (10.02%). Baseline full success 20/26; Qwen 26/26; Qwen about 23.5 s per label. |
| 50-70 s | Personal object, baseline then qwen | "is this my work bottle". Baseline overall 120/162, 35 ms; Qwen 145/162, 31.2 s. Restart: Qwen asks to show the object again (reference views are kept in memory only). |
| 70-85 s | Safety | Show a transition table: 0 unintended writes in all modes; "no", "cancel", a new command and the 10 s expiry never write. |
| 85-90 s | Verdict | One VLM does not replace all three components on this CPU: more accurate on labels and objects, slightly worse on parking, 62x-872x slower. Keep the baseline; hybrid is an optional accuracy mode. |
