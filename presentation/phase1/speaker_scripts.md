---
title: "Group 5 Final Presentation: Speaker Scripts"
subtitle: "COMP-8790 Topics in Applied AI, Phase I final presentation (10 minutes)"
---

# Who presents what

Each person presents a part they know well, and the technical slides go to the people who built them, so they can answer questions on them.


| Speaker | Slides | Topic | Time |
|---|---|---|---|
| Rudra | 1, 2, 3 | Title, motivation, literature and research gap | 2:00 |
| Man | 4, 5 | Method pipeline, dataset, splits and threshold rule | 2:00 |
| Logesh | 6, 7 | Reproduction results and the comparison under shift (explains why FastFlow is not on slide 7) | 2:20 |
| Mukesh | 8 | Extension experiment and hypotheses | 1:45 |
| Jesus | 9, 11, 12 | Conclusion, Phase II system, references, thank you | 1:15 |
| | | **Total** | **about 9:20** |

Slide 10 (Backup: feedback changes) is **not presented**; Jesus clicks past it and it is opened only if the professor asks. Slide 11 (References) stays on screen for a few seconds before Thank you.

**Why this split:** the middle of the talk (slides 4 to 8) is the technical core, so it goes to the people who built those parts: Man the data and splits, Logesh the reproduction runs (including FastFlow), and Mukesh the extension. Jesus closes the talk with the conclusion, which has the shortest script and no tables to explain. Jesus did the PatchCore and PaDiM reproduction, so Jesus can still answer a simple question about it, with Logesh as backup.

**Tips:** the scripts are written to be spoken at a normal pace (about 130 words a minute). Do not read numbers off the slide one by one; say the one or two that matter, which the scripts already pick. Practise the handoff lines so the changes between speakers are smooth.

---

# Rudra: slides 1, 2 and 3 (2:00)

## Slide 1: Title (0:20)

Good morning everyone. We are Group 5: I'm Rudra, and with me are Man, Jesus, Mukesh and Logesh. Our project is AI-based visual defect detection in automotive manufacturing using anomaly detection. Our research focus is few-shot calibration of one-class defect detectors. In one line: we train detectors only on defect-free parts, and we test whether a handful of confirmed defects can make them better without retraining them. We use four MVTec AD categories as stand-ins for automotive part types. They are proxies, not real automotive parts.

## Slide 2: Motivation (0:50)

Why does this matter? Missed defects are expensive. Global passenger-car makers paid 57.9 billion dollars in warranty claims in 2024, and 27.7 million vehicles were recalled in the U.S. that year. Those totals cover all failure types, not only surface defects, but they show the scale of quality cost. Human inspection also varies from inspector to inspector.

The problem is that defect examples are rare. One-class detectors such as PatchCore, PaDiM and FastFlow solve this by learning only from good parts. But when a new defect type appears on a line, engineers can usually confirm just a few examples.

So our system is not fully unsupervised. The detector is one-class, and a small calibrator on top is supervised with a few labels. Our research question: can 5, 10 or 20 labeled defects, used only to calibrate a frozen detector, raise recall at a fixed 10 percent false-positive rate, and does that gain hold under lighting and viewpoint shift?

## Slide 3: Literature and gap (0:50)

Each of us reviewed two papers and picked one core paper, so we have five. MVTec AD gives us the benchmark and the one-class protocol. PatchCore and FastFlow are two of the detectors we reproduced, and both reach about 99 percent image AUROC. NCAT12-DET is real car surfaces, but it is supervised and needs over 23,000 labeled boxes. AeBAD shows that PatchCore falls from 75 to 60 percent under viewpoint shift.

Note that PatchCore's own few-shot results use a few normal images, not labeled defects. So the gap is the middle ground: one-class methods use zero labels, supervised ones need thousands, and no paper we reviewed tests 5 to 20 confirmed defects on a frozen detector at a fixed false-positive rate under shift.

**Handoff:** Man will now explain how we built the method and the data splits.

---

# Man: slides 4 and 5 (2:00)

## Slide 4: Method pipeline (1:00)

Thanks, Rudra. This is our pipeline. Steps 1 to 4 are the reproduced methods, unchanged. An image is resized to 224 pixels and passed through a frozen Wide-ResNet-50. The detector, PatchCore, PaDiM or FastFlow, is fitted on normal images only and produces an anomaly map.

Steps 5 to 7 are our extension. From the anomaly map we take three numbers: the maximum, the mean of the top 1 percent, and the mean of the top 10 percent. A small logistic calibrator with just four parameters combines them, trained on held-out normals and k labeled defects.

The key correction from the proposal feedback: we do not add defects to the detector. It stays frozen. Only the calibrator sees labels. We also compare against a no-label fusion of the same three statistics, so we can tell whether a gain comes from the labels or just from the extra statistics.

## Slide 5: Data, splits and threshold (1:00)

Our primary dataset is MVTec AD, four of its fifteen categories, as proxies: metal nut for fasteners, screw for threaded fasteners, cable for wire harnesses, and leather for interior trim. NCAT12-DET is used only as a qualitative check in Phase II, and NEU steel was dropped because every image in it is defective.

The training normals are split 70, 15 and 15: one part to fit the detector, one to fit the calibrator, and one only for the threshold. The 25 defects per category used for calibration are removed from the test set before any run, and the code checks on every load that no test image leaks into fitting or calibration.

The threshold rule was fixed in advance: for a 10 percent target false-positive rate, we take a conformal quantile of the held-out normal scores. With 33 normals, that is the 31st smallest score. Why k equals 5, 10 and 20? That is about one, two and four examples per defect type, enough for a four-parameter model, and the pool of 25 still leaves most defects for testing.

**Handoff:** Logesh will now show what happened when we reproduced the three methods.

---

# Logesh: slides 6 and 7 (2:20)

## Slide 6: Reproduction (0:50 + 0:30)

Thanks, Man. This table is image AUROC on the official MVTec split, on a Colab T4 GPU, compared with the papers.

PatchCore reproduced well. On all four categories we are within 1.4 points of the paper, for example screw 98.4 against 97.0. That meets the 2-point criterion we set in the proposal. It also took only 38 seconds per category to fit.

PaDiM reached 92.7 percent on average. The paper only reports a mean over all 15 categories, 95.3, so we cannot compare per class. It was weakest on screw and cable, where parts are rotated or have several components.

FastFlow fell 4.7 to 21.7 points short of the paper. Leather matched at 100 percent, but screw reached only 76.1 against 97.8. We think there are four reasons: we used Wide-ResNet-50 instead of the CaiT backbone behind the paper's best numbers, 200 training epochs instead of 500, training was unstable at the start, and we wrote our own flow implementation. It also took about 47 minutes per category to train, against 38 seconds for PatchCore.

## Slide 7: Comparison under shift (1:00)

Now the two training-free detectors on our own split, with the same threshold rule. You may notice FastFlow is not on this slide. As I just said, it was the weakest and by far the slowest method, and its shift and few-shot runs did not finish within our compute budget, so slides 7 and 8 compare PatchCore and PaDiM.

PatchCore is best on every metric: 99.0 versus 90.2 image AUROC, and better localisation too.

Under shift, viewpoint hurts much more than lighting. PatchCore drops to 74.6 under viewpoint, but stays at 94.8 under lighting. That matches what AeBAD found.

The most important finding is the threshold. We set it for a 10 percent false-positive rate on held-out training normals. On the test normals, PatchCore's real false-positive rate was 29.8 percent, and on leather it was 81 percent, even though leather is perfectly separable, at 100 percent AUROC. A threshold learned on training images does not carry over to test images, and under viewpoint shift almost every good part is flagged.

**Handoff:** So can a few labels help? Mukesh will show the extension results.

---

# Mukesh: slide 8 (1:45)

Thanks, Logesh. This is our extension: what happens when the calibrator gets k labeled defects. Each point is the average over five random draws of defects, at the same 10 percent threshold rule.

We set three hypotheses before running.

H1, a few labels raise recall: partly supported. For PaDiM, recall rose from 55.7 to 67.2 percent with just five labeled defects, while the false-positive rate stayed about the same, 11.4 versus 10.6 percent. More labels did not help further: 64.2 at k equals 10 and 63.1 at 20. The no-label fusion only reached 56.3, so the gain really comes from the labels. Most of it is on screw, where PaDiM went from 26.6 to 41.9 percent. PatchCore was already at about 98 percent recall and did not improve.

H2, viewpoint hurts more than lighting: supported, as Logesh showed.

H3, the gain carries over to defect types the calibrator never saw: partly supported. On held-out defect types PaDiM still gained 9.6 points, compared with 11.5 on seen types, and that difference is within the spread across draws.

Leather is left out of the recall numbers because its threshold failed, as shown on slide 7.

So what is new beyond the papers: a few labels fix a weak detector, not a strong one, and a threshold tuned on training normals is the bigger risk in deployment.

**Handoff:** Jesus will wrap up and show how this shapes our Phase II system.

---

# Jesus: slides 9, 11 and 12 (1:15)

Short, simple sentences. Point at each box on the slide as you go; the slide carries the details.

## Slide 9: Conclusion and Phase II (1:00)

Thank you, Mukesh. I will sum up.

We have three findings. First, PatchCore was the best detector, and we reproduced it within 1.4 points of the paper. Second, five labeled defects raised PaDiM's recall by about 11 points, but they did not help PatchCore. Third, a threshold set on training images did not hold on test images.

We also have limits. The MVTec parts are only stand-ins for car parts, we tested two detectors under shift, and the shift was simulated.

These results shape our Phase II system. We use PatchCore, because it is the best and fast. We update the threshold from recent good parts on the line. The few-shot update is optional. And we fix the camera angle, because viewpoint changes hurt most. The system shows pass, review or fail, with a heat map.

*(Click past slide 10, the backup. On slide 11 say: "Our sources are listed here." Then go to slide 12.)*

## Slide 12: Thank you (0:15)

That is our presentation. Thank you. We are happy to take your questions.

---

# Q&A: who answers what

| Question area | Answers |
|---|---|
| Motivation, sources, literature, the research gap | Rudra |
| Dataset choice, MVTec as proxies, splits, data leakage, threshold rule, why k = 5 to 20, what changed after feedback (slide 10) | Man |
| Reproduction results, FastFlow, why FastFlow is missing from slides 7 and 8, comparison under shift, threshold not transferring | Logesh |
| Calibrator, ablation, hypotheses H1 to H3, why PatchCore did not improve | Mukesh |
| Phase II system and demo; simple questions on how PatchCore works (Logesh backs up) | Jesus |

## Prepared answers to likely questions

**"Why is FastFlow on slide 6 but not on slides 7 and 8?"** (Logesh)
FastFlow was the weakest method in reproduction, 89.2 percent mean AUROC against 99.4 for PatchCore, and by far the most expensive, about 47 minutes of training per category against 38 seconds. Its shift and few-shot runs did not finish within our compute budget, so slides 7 and 8 compare the two training-free detectors. Its results on the official split are on slide 6.

**"Is your system unsupervised?"** (Man)
No. The detector is one-class, trained only on good parts. The calibrator on top is supervised with 5 to 20 labeled defects. We call it few-shot calibration of a one-class detector.

**"Are MVTec categories automotive parts?"** (Man)
No, they are proxies. Metal nut and screw stand in for fasteners, cable for wire harnesses, leather for interior trim. We say this on slides 1 and 5.

**"Did any test images leak into calibration?"** (Man)
No. The 25 defects per category used for calibration are removed from the test set before any run, the threshold uses only held-out training normals, and the code checks this on every load.

**"Why did you not use a real automotive dataset as the main dataset?"** (Rudra or Man)
NCAT12-DET has only bounding boxes and no defect-free split, so it cannot train a one-class detector or give pixel-level evaluation. NEU contains only defective images. MVTec AD is the standard benchmark with defect-free training images and pixel masks, so it is the only one where we could reproduce the papers and run the extension. NCAT12-DET is used as a qualitative check in Phase II.

**"Why did PatchCore not improve with labels?"** (Mukesh)
It already reached about 98 percent recall at the target false-positive rate, so there was little left to fix. The labels help when the detector's map statistics are informative but badly weighted, which was the case for PaDiM on screw.

**"Why does more data (k = 10, 20) not help?"** (Mukesh)
The calibrator has only four parameters, so five defects are already enough to fit it. Extra labels mostly add more of the same defect types.

**"Why was leather's false-positive rate so high?"** (Logesh)
Leather's test normals score higher than its training normals, so the threshold learned on training normals sits too low. Detection itself is perfect (100 percent AUROC); the problem is the threshold, which is why Phase II re-estimates it from recent good parts on the line.
