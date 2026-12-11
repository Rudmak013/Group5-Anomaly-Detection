# Sample outputs

Real outputs of the Phase II system (`phase2/system.py`) on a MacBook Air (Apple M5 CPU), 10 Dec 2026. Heat map overlaid on the input; the verdict is in the file name.

| File | Verdict | Correct? |
|---|---|---|
| overlay_metal_nut_good_000_PASS.jpg | PASS | yes |
| overlay_metal_nut_scratch_000_FAIL.jpg | FAIL | yes, heat map on the scratch |
| overlay_cable_bent_wire_000_FAIL.jpg | FAIL | yes |
| failure_leather_false_alarm_good_75_FAIL.jpg | FAIL | no: good part flagged (threshold drift, see report §4) |
| failure_screw_missed_defect_manipulated_front_55_PASS.jpg | PASS | no: defect missed (subtle shape change) |

Full numbers: `results/phase2/`. Base images © MVTec Software GmbH, MVTec AD, CC BY-NC-SA 4.0.
