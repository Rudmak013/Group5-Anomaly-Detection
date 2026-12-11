# Group 5 – Phase II speaker scripts

**Friday 11 Dec 2026, 11:30 AM, 300 Ouellette.** About 13 minutes plus questions.

| Order | Speaker | Slides | Topic | Time |
|---|---|---|---|---|
| 1 | Rudra | 1–3 | Title, Phase I → Phase II, the AI solution | 2:30 |
| 2 | Man | 4–6 | Architecture, data flow, implementation | 3:15 |
| 3 | Logesh | 7–9 | Live demo, evaluation, successes and failures | 5:30 |
| 4 | Jesus | 10 | Limitations and responsible AI (short) | 1:00 |
| 5 | Mukesh | 11–12 | Compute, conclusion, opens Q&A | 1:30 |

## Slide 1: AI-Based Visual Defect Detection in Automotive Manufacturing Using Anomaly Detection

RUDRA (0:20). Good morning. We are Group 5. In Phase I we studied whether a few labeled defects can calibrate a defect detector that was trained only on good parts. In Phase II we turned what we learned into a working inspection system. You give it a photo of a part, and it answers PASS, REVIEW or FAIL, shows where the defect is, and logs the decision. We follow the four points you asked for: the link to Phase I, the solution, the architecture, and a live demo.

## Slide 2: Phase I findings decided every main Phase II design choice

RUDRA (1:10). Phase II follows directly from our Phase I findings. First, PatchCore was the best and fastest detector, so it is the detector in the system. Second, a few labels helped the weaker PaDiM but not PatchCore. So few-shot calibration stays in the system as a tool an engineer uses when a new defect type appears. Third, and most important, a threshold set for 10 percent false alarms gave about 30 percent on new good parts, and 81 percent on leather. So the system does not make one hard yes-or-no decision. It has a REVIEW band that sends uncertain parts to a person, and it logs every decision so the real false-alarm rate can be watched. Fourth, viewpoint and lighting shift broke the scores, so the system warns when the image looks different from the calibration images.

## Slide 3: The solution: a one-class visual inspector that learns from good parts

RUDRA (1:00). This is what the system does. An engineer uploads a part photo. In about 60 milliseconds on a laptop it gives PASS, REVIEW or FAIL, a heat map showing where the problem is, a warning if the lighting looks wrong, and a log entry. The AI part is real, not a rule. A pretrained deep network turns the image into 784 patch features. PatchCore compares each patch with a memory bank of good-part patches, which gives an anomaly map. A small learned calibrator turns the map into one score, and a statistical threshold rule turns the score into the verdict. Handoff: Man will walk you through the architecture.

## Slide 4: Architecture: build once, inspect every image, update in seconds

MAN (1:15). The system has three paths. A, the build path, runs once per part type. Good training images go through the frozen network, PatchCore builds its memory bank, the calibrator is fitted on held-out good parts plus ten labeled defects from the sealed pool, and the two thresholds are set on a separate set of good parts. The result is saved as two files, the detector and a calibration file. B, the inspect path, runs for every image: preprocess, features, nearest-neighbour distances, anomaly map, calibrated score, decision, and four outputs. C, the update path: when a new defect type appears, the engineer adds a few confirmed examples, and only the calibrator and thresholds are refitted. The old version is kept for rollback. Green boxes come from the Phase I reproduction, orange boxes from our Phase I extension.

## Slide 5: Data flow: what moves between the components for one image

MAN (1:00). Here is the data flow for one image. The uploaded image becomes a 224 by 224 tensor. The frozen network gives 784 patch vectors. PatchCore gives each patch a distance to the nearest good patch, which becomes the 224 by 224 anomaly map. From the map we take three numbers, the calibrator turns them into one score, and the score is compared with the two thresholds. Under each box is the file that does it, so you can find it in the repository. The table shows the four outputs and who uses each one.

## Slide 6: Implementation: our own models in PyTorch, a Streamlit front end

MAN (1:00). We wrote the models ourselves in PyTorch on a pretrained Wide-ResNet-50. The calibrator is a scikit-learn logistic regression, and the front end is a Streamlit web app plus a command-line tool. Every setting is in one YAML file. Our main design decisions: the detector is frozen, so a wrong label can never damage it. Thresholds come only from held-out good parts, never from test images. The three-way verdict sends uncertain parts to a person. The lighting warning only flags and never changes the decision. Each update is versioned so it can be rolled back. Handoff: Logesh will now show the system live.

## Slide 7: Live demonstration: input, AI processing, output

LOGESH (2:30, live). Switch to the browser at localhost:8501. Pick metal_nut in the sidebar. Upload good_000 from sample_inputs: PASS, no red on the heat map. Upload scratch_000: FAIL, the red area and the box are on the scratch. Point at the score and the two thresholds. If time allows: upload a darker image to show the capture warning, then show the Audit log tab. Switch back to the slides and continue with the results on the next slide.

**What to say during the demo (Logesh):** "This is our system running live on this laptop, with no internet and no API. I pick metal_nut. First a good part. ... It says PASS, the score is below both thresholds, and the heat map has no hot spot. Now a scratched part. ... FAIL. The red area and the box are exactly on the scratch, and you can see the score and the two thresholds, so the decision is explainable. Every decision is written to this audit log with the score, the model version and the time it took. Now let us look at how well it works on the full test set."

## Slide 8: Evaluation: the AI system far outperforms a rule-based check

LOGESH (1:30). We evaluated on the untouched test split of all four part types, with the same threshold rule for every system. The simple pixel-difference rule finds only 25 percent of defects. PatchCore finds 99 percent, with an AUROC of 99. So the AI model is the real gain. The few-shot calibrator with ten labels does not improve PatchCore, which is what Phase I predicted; we keep it because it lets an engineer add a new defect type in seconds. The weak point is the threshold: false alarms are 35 percent instead of 10, mostly because of leather, and much worse under shift. The chart shows the verdicts: metal_nut and cable are almost perfect, screw sends a third of defects to REVIEW, and leather fails every good part. One image takes about 62 milliseconds on the laptop.

## Slide 9: Representative successes and failures, and why they happen

LOGESH (1:30). Left, successes: a good nut passes with no hot spots, a scratched nut and a bent cable wire fail, and the heat map sits on the defect. Right, failures. Leather: every good leather image fails, although the ranking is perfect. The scores of new good leather are simply higher than those of the training leather, so the threshold is in the wrong place. The fix is to set thresholds from recent good parts on the line. Screw: some small shape defects pass, because screws lie at random angles and small changes look like normal variation; a third of screw defects go to REVIEW, so a person still sees them. Viewpoint shift breaks the threshold, so the camera must be fixed. Handoff: Jesus will cover the limitations.

## Slide 10: Limitations and responsible AI

JESUS (1:00). Our limitations. MVTec parts are stand-ins for automotive parts, and we have not tested on a real line. False alarms on new good parts are higher than the target, worst on leather. Viewpoint changes break the scores, so the camera must be fixed. For responsible AI, the biggest risk is safety: a missed defect can reach a car. So a person makes the final call on REVIEW parts, and every image shows a heat map and the score, so the decision can be explained. Every decision is logged. There is no generative model, so it cannot hallucinate text, and it runs offline with no personal data. Handoff: Mukesh will finish with resources and the conclusion.

## Slide 11: Compute and resources: free hardware, no API costs

MUKESH (0:45). Everything ran on free hardware with no API costs. The experiments took about 30 minutes on a free Colab GPU. Building the system for one part type takes about 20 seconds on the GPU or one minute on the laptop, and one image takes about 60 milliseconds on the laptop. The main scaling limit is the memory bank, which grows with the number of good images, and we need one model per part type.

## Slide 12: Conclusion

MUKESH (0:45). To conclude: Phase II is a working system that reuses the Phase I methods. Each Phase I limitation became a safeguard in the system. What is still open is threshold drift, viewpoint robustness, and testing on real car parts. Thank you, we are happy to take questions. Q&A owners: Phase I link and solution, Rudra; architecture, data flow and implementation, Man; live demo, evaluation and failure cases, Logesh; limitations and responsible AI, Jesus; compute, few-shot calibration and conclusion, Mukesh.
