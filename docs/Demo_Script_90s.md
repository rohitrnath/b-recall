# B Recall — 90-second hackathon demo script

Preparation: run the three headless demos and open their videos / annotated frames:
venv/bin/python -m b_recall demo --all --headless --offline
Outputs: reports/demo_outputs/<scenario>/ (video, annotated frames, answer WAVs, execution log).
All quoted answers below are the actual demo outputs (outputs/demo/*/result.json). Demo timestamps use a simulated clock.

| Time | Scene | Command (audio) | System answer | Point to make |
|---|---|---|---|---|
| 0–8 s | Title | – | – | "B Recall: offline visual memory for smart glasses. No cloud, CPU only." |
| 8–18 s | Parking garage sign | "Remember where I parked" | "You parked on basement level two, zone C, near bay 047. Should I remember this?" | OCR reads floor, zone, bay; asks before saving |
| 18–23 s | – | "Yes" | "Okay, I saved your parking location." | Confirmation commits |
| 23–30 s | (restart the app) | "Where did I park my car?" | "You parked on basement level two, zone C, near bay 047, at 2:35 PM." | Memory survives restart; no camera, no model |
| 30–38 s | Different bay sign | "Is this where I parked?" | "This is C-042. Your saved parking location is C-047." | Verification |
| 38–45 s | New sign, then 12 s pause | "Remember where I parked" … "Yes" (late) | "… This will replace your previous parking location. Should I remember this?" / "That request timed out, so I didn't change anything." | Timeout protects memory |
| 45–53 s | Study desk with bottle | "Remember my work bottle on my study desk" / "Yes" | "I found the object in front of you (the detector labels it 'cell phone'). Should I remember this as your work bottle on your study desk?" | Personal names, not detector labels |
| 53–60 s | Kitchen shelf | "Scan the kitchen shelf" / "Yes" | "This looks like your work bottle. Should I update its location to the kitchen shelf?" | Recognition by embedding |
| 60–66 s | (restart) | "Where did I leave my work bottle?" | "You last confirmed your work bottle on the kitchen shelf at 6:30 PM." | Recall |
| 66–70 s | Similar bottle | "Is this my bottle?" | "I don't think this is your work bottle." | Rejects look-alikes (not always — see limitations) |
| 70–78 s | Coffee label | "Remember the price of this product" / "Yes" | "Example Coffee, 500 g, 499 rupees. Should I remember this price?" | Price OCR |
| 78–85 s | Cheaper label | "Is this cheaper than last time?" | "The previous price was 499 rupees. The current price is 449 rupees. You can save 50 rupees, approximately 10.02 percent." | Decimal comparison |
| 85–90 s | Closing slide | – | – | 4-thread medians: recall 166–188 ms, vision commands 324–854 ms (desktop x86); 48/48 tests pass; AR1 plan next |

Optional live segment (with webcam): venv/bin/python -m b_recall live --camera 0 --push-to-talk
