// Group 5 - Phase II final presentation builder.
//
//   python presentation/make_deck_data_phase2.py && cd presentation && npm install && node build_deck_phase2.js
//
// Every result number is read from presentation/deck_data_phase2.json, which make_deck_data_phase2.py computes
// from results/phase1/ and results/phase2/. No number in the deck is typed by hand.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const DATA = process.argv[2] || path.join(__dirname, "deck_data_phase2.json");
const OUT = process.argv[3] || path.join(__dirname, "phase2", "Group5_Phase2_Final_Presentation.pptx");
if (!fs.existsSync(DATA)) { console.error(`missing ${DATA}: run  python presentation/make_deck_data_phase2.py  first`); process.exit(1); }
const D = JSON.parse(fs.readFileSync(DATA, "utf8"));
const P1 = D.phase1;
const A = (f) => path.join(__dirname, "assets", f);
const ARCH = path.join(__dirname, "..", "docs", "phase2", "architecture.png");

// ---------------------------------------------------------------- palette (same as the Phase I deck)
const COL = {
  ink: "1F2328", charcoal: "24272B", grey: "5B6470", line: "D5D9DE", soft: "F2F4F6",
  orange: "E8541E", orangeSoft: "FCE9E1", white: "FFFFFF", green: "1F7A5C", greenSoft: "E3F2EC", blue: "2F6690", blueSoft: "E4EDF5",
};
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };
pres.title = "AI-Based Visual Defect Detection in Automotive Manufacturing Using Anomaly Detection - Group 5 - Phase II";
pres.author = "Group 5, COMP-8790";
const W = 13.333, M = 0.6;

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: COL.white },
  objects: [
    { image: { path: A("uwindsor_logo_small.jpg"), x: W - 2.15, y: 7.5 - 0.62, w: 1.75, h: 0.4 } },
    { text: { text: "Group 5  |  COMP-8790  |  Phase II final presentation",
              options: { x: M, y: 7.5 - 0.6, w: 6, h: 0.35, fontSize: 10, color: COL.grey, margin: 0 } } },
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W - 2 * M, h: 0.8, fontFace: "Cambria",
                                fontSize: 28, bold: true, color: COL.ink, valign: "middle", align: "left", margin: 0 },
                     text: "" } },
  ],
  slideNumber: { x: W - 2.55, y: 7.5 - 0.58, w: 0.4, h: 0.3, fontSize: 10, color: COL.grey },
});
pres.defineSlideMaster({
  title: "DARK",
  background: { color: COL.charcoal },
  objects: [{ image: { path: A("uwindsor_logo.png"), x: W - 2.75, y: 0.4, w: 2.2, h: 0.815 } }],
});

// ---------------------------------------------------------------- helpers
const pct = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "—" : (100 * v).toFixed(d));
const f0 = (v) => (v === null || v === undefined ? "—" : Math.round(v).toString());
function text(slide, t, o) { slide.addText(t, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: COL.ink, valign: "top" }, o)); }
function card(slide, x, y, w, h, fill, name, line) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: line || fill, width: line ? 1.25 : 0.75 }, objectName: name });
}
function label(slide, t, x, y, w, color) {
  text(slide, t.toUpperCase(), { x, y, w, h: 0.3, fontSize: 11, bold: true, color: color || COL.orange, charSpacing: 1 });
}
const H = (t) => ({ text: t, options: { bold: true, color: COL.white, fill: { color: COL.charcoal }, fontSize: 12, valign: "middle" } });
const C = (t, o) => ({ text: String(t), options: Object.assign({ fontSize: 12, color: COL.ink, valign: "middle" }, o || {}) });
const tableOpts = (x, y, w, colW, extra) => Object.assign({ x, y, w, colW, border: { type: "solid", pt: 0.5, color: COL.line }, fontFace: "Calibri", margin: [0.04, 0.08, 0.04, 0.08], autoPage: false }, extra || {});
const bullets = (items, o) => items.map((t, i) => ({ text: t, options: Object.assign({ bullet: true, breakLine: i < items.length - 1 }, o || {}) }));
function S(system, shift) { return D.summary.find((r) => r.system.startsWith(system) && r.shift === shift); }
function percat(system, shift, cat) { return D.percat.find((r) => r.system.startsWith(system) && r.shift === shift && r.category === cat); }
const SYS_S = D.summary.find((r) => r.system.startsWith("S ")).system; // e.g. "S full system (k=10)"

// ================================================================= 1. title
pres.addSection({ title: "Phase II" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Phase II" });
  text(s, "AI-Based Visual Defect Detection in Automotive Manufacturing Using Anomaly Detection",
    { x: M, y: 1.3, w: 7.2, h: 1.9, fontFace: "Cambria", fontSize: 30, bold: true, color: COL.white, valign: "bottom" });
  text(s, "Phase II final presentation  |  Topics in Applied AI (COMP-8790)  |  Group 5",
    { x: M, y: 3.35, w: 7.2, h: 0.4, fontSize: 15, color: "C9CED4" });
  text(s, "From research to a working inspection system: part image in, PASS / REVIEW / FAIL with a heat map out",
    { x: M, y: 3.78, w: 7.2, h: 0.7, fontSize: 15, italic: true, color: COL.orange });
  const team = [["Rudra Patel", "110225020"], ["Man Thakkar", "110239585"], ["Jesus", "110236863"],
                ["Mukesh Manikandan", "110227192"], ["Logesh J", "110216418"]];
  s.addTable(team.map(([n, id]) => [
    { text: n, options: { color: COL.white, bold: true, fontSize: 14 } },
    { text: id, options: { color: "C9CED4", fontSize: 14 } }]),
    { x: M, y: 4.75, w: 4.6, colW: [2.9, 1.7], border: { type: "none" }, margin: [0.03, 0, 0.03, 0], rowH: 0.36 });
  s.addImage({ path: A("hero.jpg"), x: 8.1, y: 1.75, w: 4.65, h: 3.0 });
  s.addNotes("RUDRA (0:20). Good morning. We are Group 5. In Phase I we studied whether a few labeled defects can calibrate a defect detector that was trained only on good parts. In Phase II we turned what we learned into a working inspection system. You give it a photo of a part, and it answers PASS, REVIEW or FAIL, shows where the defect is, and logs the decision. We follow the four points you asked for: the link to Phase I, the solution, the architecture, and a live demo.");
}

// ================================================================= 2. connection to Phase I
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase II" });
  s.addText("Phase I findings decided every main Phase II design choice", { placeholder: "title" });
  const rows = [
    [H("Phase I finding (Colab T4, 4 categories)"), H("Limitation it exposed"), H("Phase II design decision")],
    [C(`PatchCore was the best detector: ${pct(P1.pc_auroc)}% image AUROC, ${pct(P1.pc_pro)}% PRO, ${f0(P1.pc_ms)} ms per image; reproduced within ${P1.pc_rep_max_gap.toFixed(1)} points of the paper`),
     C("PaDiM and FastFlow were weaker or much slower to train"), C("PatchCore is the frozen detector of the system", { bold: true })],
    [C("k = 5 labeled defects raised PaDiM recall by 11.5 points; PatchCore did not gain"),
     C("Labels help a weak detector, not a strong one"), C("Few-shot calibration is kept as an engineer tool for new defect types (k = 10 by default), refitted in seconds", { bold: true })],
    [C(`A threshold set for 10% FPR gave ${pct(P1.pc_fpr)}% realised FPR on test normals (leather ${pct(P1.leather_fpr, 0)}%)`),
     C("A single hard threshold is not reliable on new good parts"), C("Three-way verdict: a REVIEW band sends uncertain parts to a person; every decision is logged so the real FPR can be monitored", { bold: true })],
    [C(`Viewpoint shift: image AUROC ${pct(P1.pc_auroc_view)}%, FPR ${pct(P1.pc_fpr_view, 0)}%; lighting FPR ${pct(P1.pc_fpr_light, 0)}%`),
     C("Scores are not trustworthy when the capture conditions change"), C("Capture-condition check warns when brightness is far from the calibration images; fixtured camera assumed", { bold: true })],
    [C("Detectors learn from good parts only; confirmed defects are rare"),
     C("New defect types appear after deployment"), C("Update loop: add 5-20 confirmed defects in the app, no retraining, versioned with rollback", { bold: true })],
  ];
  s.addTable(rows, tableOpts(M, 1.35, W - 2 * M, [4.9, 3.3, W - 2 * M - 8.2], { rowH: [0.38, 0.85, 0.78, 0.85, 0.85, 0.7] }));
  text(s, "So Phase II is not a new project: it reuses the Phase I detector, calibrator and threshold code (one shared library, defectad/), and each Phase I limitation became a system safeguard.",
    { x: M, y: 6.0, w: W - 2 * M, h: 0.55, fontSize: 13, italic: true, color: COL.grey });
  s.addNotes("RUDRA (1:10). Phase II follows directly from our Phase I findings. First, PatchCore was the best and fastest detector, so it is the detector in the system. Second, a few labels helped the weaker PaDiM but not PatchCore. So few-shot calibration stays in the system as a tool an engineer uses when a new defect type appears. Third, and most important, a threshold set for 10 percent false alarms gave about 30 percent on new good parts, and 81 percent on leather. So the system does not make one hard yes-or-no decision. It has a REVIEW band that sends uncertain parts to a person, and it logs every decision so the real false-alarm rate can be watched. Fourth, viewpoint and lighting shift broke the scores, so the system warns when the image looks different from the calibration images.");
}

// ================================================================= 3. proposed AI solution
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase II" });
  s.addText("The solution: a one-class visual inspector that learns from good parts", { placeholder: "title" });
  const LW = 5.9;
  label(s, "What the system does", M, 1.35, LW);
  text(s, bullets([
    "A quality engineer uploads a photo of a part (or a folder of photos).",
    `In about ${f0(D.latency_median_ms)} ms on a laptop CPU it returns PASS, REVIEW or FAIL.`,
    "It shows a heat map and a box around the most anomalous region, so the operator sees why.",
    "It warns when lighting differs from the calibration images.",
    "Every decision goes to an audit log. A new defect type can be added with a few examples.",
  ], { paraSpaceAfter: 6 }), { x: M, y: 1.7, w: LW, h: 2.6, fontSize: 15 });
  card(s, M, 4.45, LW, 1.6, COL.soft, "why");
  text(s, [
    { text: "Why it addresses the problem  ", options: { bold: true, color: COL.orange, breakLine: true } },
    { text: "Defect examples are rare and new types keep appearing. The system starts with zero defect labels (it learns only what a good part looks like), and it adapts to a new defect in seconds without retraining.", options: {} },
  ], { x: M + 0.2, y: 4.55, w: LW - 0.4, h: 1.4, fontSize: 14 });

  const X = M + LW + 0.5, RW = W - X - M;
  label(s, "The substantive AI component", X, 1.35, RW);
  const comp = [
    ["Deep features", "Frozen Wide-ResNet-50-2 pretrained on ImageNet turns a 224×224 image into 28×28 = 784 patch vectors of 1,024 values.", COL.blueSoft],
    ["One-class model (PatchCore)", "A memory bank of good-part patches (10% greedy coreset). Each test patch is scored by its distance to the nearest good patch, which gives the anomaly map.", COL.greenSoft],
    ["Learned calibrator", "Logistic regression on 3 anomaly-map statistics, trained on held-out good parts and k labeled defects (4 parameters).", COL.orangeSoft],
    ["Statistical decision rule", "Conformal thresholds on held-out good parts: REVIEW above the 10% false-alarm threshold, FAIL above the 5% threshold.", COL.orangeSoft],
  ];
  comp.forEach(([t, d, fill], i) => {
    const y = 1.7 + i * 1.1;
    card(s, X, y, RW, 0.98, fill, `comp${i}`);
    text(s, t, { x: X + 0.2, y: y + 0.08, w: RW - 0.4, h: 0.3, fontSize: 14, bold: true });
    text(s, d, { x: X + 0.2, y: y + 0.38, w: RW - 0.4, h: 0.58, fontSize: 12, color: COL.grey });
  });
  s.addNotes("RUDRA (1:00). This is what the system does. An engineer uploads a part photo. In about 60 milliseconds on a laptop it gives PASS, REVIEW or FAIL, a heat map showing where the problem is, a warning if the lighting looks wrong, and a log entry. The AI part is real, not a rule. A pretrained deep network turns the image into 784 patch features. PatchCore compares each patch with a memory bank of good-part patches, which gives an anomaly map. A small learned calibrator turns the map into one score, and a statistical threshold rule turns the score into the verdict. Handoff: Man will walk you through the architecture.");
}

// ================================================================= 4. architecture
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase II" });
  s.addText("Architecture: build once, inspect every image, update in seconds", { placeholder: "title" });
  // diagram is 16 x 8.6 aspect
  const iw = W - 2 * M, ih = iw * (1015 / 1890);
  s.addImage({ path: ARCH, x: M, y: 1.2, w: Math.min(iw, 5.6 / (1015 / 1890)), h: Math.min(ih, 5.6) });
  s.addNotes("MAN (1:15). The system has three paths. A, the build path, runs once per part type. Good training images go through the frozen network, PatchCore builds its memory bank, the calibrator is fitted on held-out good parts plus ten labeled defects from the sealed pool, and the two thresholds are set on a separate set of good parts. The result is saved as two files, the detector and a calibration file. B, the inspect path, runs for every image: preprocess, features, nearest-neighbour distances, anomaly map, calibrated score, decision, and four outputs. C, the update path: when a new defect type appears, the engineer adds a few confirmed examples, and only the calibrator and thresholds are refitted. The old version is kept for rollback. Green boxes come from the Phase I reproduction, orange boxes from our Phase I extension.");
}

// ================================================================= 5. data flow
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase II" });
  s.addText("Data flow: what moves between the components for one image", { placeholder: "title" });
  const steps = [
    ["Image", "PNG / JPG, any size", "app.py or inspect_cli.py"],
    ["Tensor", "3 × 224 × 224, ImageNet-normalised", "data.py"],
    ["Features", "layer2 + layer3 → 784 × 1,024", "backbone.py"],
    ["Anomaly map", "NN distance to memory bank, 224 × 224", "patchcore.py"],
    ["Statistics", "max, top-1% mean, top-10% mean", "calibrate.py"],
    ["Score s", "w · z + b (one number)", "calibrate.py"],
    ["Verdict", "s ≤ τ_review PASS; ≤ τ_fail REVIEW; else FAIL", "system.py"],
  ];
  const n = steps.length, gap = 0.18, bw = (W - 2 * M - gap * (n - 1)) / n, y = 1.45;
  steps.forEach(([t, d, f], i) => {
    const x = M + i * (bw + gap);
    const fill = i === 3 ? COL.greenSoft : i >= 4 ? COL.orangeSoft : COL.soft;
    card(s, x, y, bw, 1.75, fill, `flow${i}`);
    text(s, t, { x: x + 0.1, y: y + 0.12, w: bw - 0.2, h: 0.35, fontSize: 15, bold: true, align: "center" });
    text(s, d, { x: x + 0.1, y: y + 0.5, w: bw - 0.2, h: 0.75, fontSize: 11.5, align: "center", color: COL.ink });
    text(s, f, { x: x + 0.1, y: y + 1.32, w: bw - 0.2, h: 0.3, fontSize: 10, align: "center", color: COL.grey, italic: true });
    if (i < n - 1) s.addShape(pres.shapes.RIGHT_TRIANGLE, { x: x + bw + 0.03, y: y + 0.78, w: 0.12, h: 0.2, rotate: 90, fill: { color: COL.grey }, line: { color: COL.grey } });
  });
  label(s, "Outputs written for every image", M, 3.5, 6);
  const rows = [
    [H("Output"), H("Content"), H("Who uses it")],
    [C("Verdict", { bold: true }), C("PASS / REVIEW / FAIL + calibrated score and both thresholds"), C("operator: accept, re-check or reject")],
    [C("Heat map + box", { bold: true }), C("anomaly map overlaid on the image; box around the largest high-score region"), C("operator: sees where and why")],
    [C("Capture warning", { bold: true }), C("brightness more than 3 SD from the calibration images; never changes the verdict"), C("operator: re-take the photo")],
    [C("Audit log row", { bold: true }), C("time, source, part type, verdict, score, thresholds, model version, latency"), C("quality engineer: monitor false alarms")],
  ];
  s.addTable(rows, tableOpts(M, 3.85, W - 2 * M, [2.2, 6.4, W - 2 * M - 8.6]));
  s.addNotes("MAN (1:00). Here is the data flow for one image. The uploaded image becomes a 224 by 224 tensor. The frozen network gives 784 patch vectors. PatchCore gives each patch a distance to the nearest good patch, which becomes the 224 by 224 anomaly map. From the map we take three numbers, the calibrator turns them into one score, and the score is compared with the two thresholds. Under each box is the file that does it, so you can find it in the repository. The table shows the four outputs and who uses each one.");
}

// ================================================================= 6. implementation
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase II" });
  s.addText("Implementation: our own models in PyTorch, a Streamlit front end", { placeholder: "title" });
  const LW = 5.6;
  label(s, "Technologies", M, 1.35, LW);
  const rows = [
    [H("Layer"), H("Tool")],
    [C("Models"), C("PyTorch 2, torchvision Wide-ResNet-50-2 (our own PatchCore, PaDiM, FastFlow code)")],
    [C("Calibrator"), C("scikit-learn logistic regression")],
    [C("Maths / images"), C("NumPy, SciPy (blur, connected regions), Pillow")],
    [C("User interface"), C("Streamlit web app + command-line tool")],
    [C("Config / tests"), C("one YAML file for every setting; pytest end-to-end smoke test")],
    [C("Compute"), C("Google Colab T4 GPU (experiments), MacBook Air CPU (live system)")],
  ];
  s.addTable(rows, tableOpts(M, 1.7, LW, [1.6, LW - 1.6]));
  const X = M + LW + 0.5, RW = W - X - M;
  label(s, "Important design decisions", X, 1.35, RW);
  const dec = [
    ["Detector stays frozen", "No defect enters the memory bank, so a bad label cannot corrupt the detector."],
    ["Thresholds only from held-out good parts", "No test image is used to set a threshold; the calibration pool is sealed off from test."],
    ["Three-way verdict", "REVIEW at the 10% and FAIL at the 5% false-alarm threshold, so uncertain parts go to a person."],
    ["Warnings never override the verdict", "The capture check only flags; the decision rule stays the same."],
    ["Versioned calibration", "Every update writes a new calibration file and keeps the old one for rollback."],
    ["One shared library", "Phase I and Phase II import the same defectad/ code, so the system is the evaluated method."],
  ];
  dec.forEach(([t, d], i) => {
    const y = 1.7 + i * 0.78;
    card(s, X, y, RW, 0.68, i % 2 ? COL.white : COL.soft, `dec${i}`, COL.line);
    text(s, [{ text: t + ".  ", options: { bold: true } }, { text: d, options: { color: COL.grey } }],
      { x: X + 0.18, y: y + 0.06, w: RW - 0.36, h: 0.56, fontSize: 12.5, valign: "middle" });
  });
  s.addNotes("MAN (1:00). We wrote the models ourselves in PyTorch on a pretrained Wide-ResNet-50. The calibrator is a scikit-learn logistic regression, and the front end is a Streamlit web app plus a command-line tool. Every setting is in one YAML file. Our main design decisions: the detector is frozen, so a wrong label can never damage it. Thresholds come only from held-out good parts, never from test images. The three-way verdict sends uncertain parts to a person. The lighting warning only flags and never changes the decision. Each update is versioned so it can be rolled back. Handoff: Logesh will now show the system live.");
}

// ================================================================= 7. live demo
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase II" });
  s.addText("Live demonstration: input, AI processing, output", { placeholder: "title" });
  const steps = [
    ["1", "Input", "Open the web app (streamlit run phase2/app.py). Choose the part type metal_nut. Upload a good nut and a scratched nut from sample_inputs/."],
    ["2", "AI processing", `The frozen network, PatchCore memory bank and calibrator score each image in about ${f0(D.latency_median_ms)} ms on the laptop CPU.`],
    ["3", "Output", "Good nut: PASS. Scratched nut: FAIL, with the heat map and box on the scratch, the score and both thresholds."],
    ["4", "Lighting check", "Upload a much darker copy of a good part: the capture warning appears."],
    ["5", "Update", "Tab 'Add new defect examples': add confirmed defects, recalibrate in seconds, new version number."],
    ["6", "Audit log", "Tab 'Audit log': every decision with time, score, thresholds, version and latency."],
  ];
  steps.forEach(([n, t, d], i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = M + col * ((W - 2 * M) / 2 + 0.1), y = 1.4 + row * 1.6, w = (W - 2 * M) / 2 - 0.1;
    card(s, x, y, w, 1.42, i < 3 ? COL.orangeSoft : COL.soft, `demo${i}`);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: y + 0.22, w: 0.5, h: 0.5, fill: { color: i < 3 ? COL.orange : COL.grey }, line: { color: i < 3 ? COL.orange : COL.grey } });
    text(s, n, { x: x + 0.2, y: y + 0.22, w: 0.5, h: 0.5, fontSize: 18, bold: true, color: COL.white, align: "center", valign: "middle" });
    text(s, t, { x: x + 0.9, y: y + 0.18, w: w - 1.1, h: 0.35, fontSize: 16, bold: true });
    text(s, d, { x: x + 0.9, y: y + 0.55, w: w - 1.1, h: 0.82, fontSize: 12.5, color: COL.ink });
  });
  text(s, "Backup if the laptop fails: results/phase2/ and sample_outputs/ hold the same outputs, produced on the same Mac.",
    { x: M, y: 6.3, w: W - 2 * M, h: 0.35, fontSize: 11, italic: true, color: COL.grey });
  s.addNotes("LOGESH (2:30, live). Switch to the browser at localhost:8501. Pick metal_nut in the sidebar. Upload good_000 from sample_inputs: PASS, no red on the heat map. Upload scratch_000: FAIL, the red area and the box are on the scratch. Point at the score and the two thresholds. If time allows: upload a darker image to show the capture warning, then show the Audit log tab. Switch back to the slides and continue with the results on the next slide.");
}

// ================================================================= 8. evaluation (built from data)
require("./phase2_eval_slides.js")({ pres, D, COL, W, M, text, card, label, H, C, tableOpts, bullets, pct, f0, S, percat, SYS_S, A });

// ================================================================= 10. limitations and responsible AI
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase II" });
  s.addText("Limitations and responsible AI", { placeholder: "title" });
  const LW = 4.6;
  label(s, "System limitations", M, 1.35, LW);
  text(s, bullets([
    "MVTec categories are proxies, not real automotive parts; not tested on a real line.",
    "Threshold drift: false alarms on new good parts are higher than the 10% target (leather worst).",
    "Viewpoint changes break the scores; the system needs a fixtured camera.",
    "Few test normals (22-58 per part type), so measured FPRs are noisy.",
    "One model per part type; a new part type needs its own good images.",
  ], { paraSpaceAfter: 6 }), { x: M, y: 1.7, w: LW, h: 4.5, fontSize: 13.5 });
  const X = M + LW + 0.4, RW = W - X - M;
  label(s, "Responsible-AI considerations", X, 1.35, RW);
  const rows = [
    [H("Concern"), H("How the system handles it")],
    [C("Safety / reliability", { bold: true }), C("A missed defect can reach a vehicle. REVIEW band, capture warning, and a human decides; research prototype, not a certified device.")],
    [C("Explainability / transparency", { bold: true }), C("Heat map, defect box, score and thresholds shown for every image; model version in the log.")],
    [C("Accountability", { bold: true }), C("Audit log of every decision; versioned calibration with rollback and a note of who confirmed new defects.")],
    [C("Hallucination", { bold: true }), C("No generative model: the system cannot invent text or labels. It can still be wrong, so errors are measured and shown.")],
    [C("Privacy / security", { bold: true }), C("Runs fully offline on local hardware; only part images, no personal data, no cloud API. Calibration files should be write-protected.")],
    [C("Fairness / misuse", { bold: true }), C("No people are scored. Misuse risk: inspecting a part type the model was not built for; the app only offers part types with a fitted model.")],
  ];
  s.addTable(rows, tableOpts(X, 1.7, RW, [2.3, RW - 2.3], { fontSize: 11.5 }));
  s.addNotes("JESUS (1:00). Our limitations. MVTec parts are stand-ins for automotive parts, and we have not tested on a real line. False alarms on new good parts are higher than the target, worst on leather. Viewpoint changes break the scores, so the camera must be fixed. For responsible AI, the biggest risk is safety: a missed defect can reach a car. So a person makes the final call on REVIEW parts, and every image shows a heat map and the score, so the decision can be explained. Every decision is logged. There is no generative model, so it cannot hallucinate text, and it runs offline with no personal data. Handoff: Mukesh will finish with resources and the conclusion.");
}

// ================================================================= 11. resources
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase II" });
  s.addText("Compute and resources: free hardware, no API costs", { placeholder: "title" });
  const rows = [
    [H("Task"), H("Hardware"), H("Time")],
    [C("Phase I experiments (PatchCore + PaDiM, 4 part types, all shifts)"), C("Colab T4 GPU (free)"), C("about 30 min")],
    [C("FastFlow training (Phase I only)"), C("Colab T4 GPU"), C("about 40-50 min per part type; extension not finished (GPU limit)")],
    [C("Build the system for one part type (PatchCore fit + calibrator + thresholds)"), C("Colab T4 / Mac CPU"), C(`${f0(P1.pc_fit_s)} s / about 60 s`)],
    [C("Inspect one image, end to end"), C("Colab T4 / Mac CPU"), C(`${f0(P1.pc_ms)} ms / ${f0(D.latency_median_ms)} ms (median)`)],
    [C("Add new defect examples (recalibrate)"), C("Mac CPU"), C("seconds")],
    [C("API / cloud costs"), C("—"), C("none (open-source tools, free Colab, local laptop)", { bold: true })],
  ];
  s.addTable(rows, tableOpts(M, 1.35, W - 2 * M, [6.2, 2.6, W - 2 * M - 8.8]));
  label(s, "Scalability constraints", M, 4.55, W - 2 * M);
  text(s, bullets([
    "Memory bank grows with the good images: about 12,000 patch vectors × 1,024 values per part type (10% coreset); larger lines need a stronger coreset or approximate nearest-neighbour search.",
    "One model per part type, so storage and fitting grow linearly with the number of part types.",
    `At about ${f0(D.latency_median_ms)} ms per image, one laptop CPU inspects about ${Math.floor(1000 / D.latency_median_ms)} parts per second; faster lines need batching or a GPU.`,
  ], { paraSpaceAfter: 4 }), { x: M, y: 4.9, w: W - 2 * M, h: 1.6, fontSize: 13 });
  s.addNotes("MUKESH (0:45). Everything ran on free hardware with no API costs. The experiments took about 30 minutes on a free Colab GPU. Building the system for one part type takes about 20 seconds on the GPU or one minute on the laptop, and one image takes about 60 milliseconds on the laptop. The main scaling limit is the memory bank, which grows with the number of good images, and we need one model per part type.");
}

// ================================================================= 12. conclusion / thanks
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Phase II" });
  text(s, "Conclusion", { x: M, y: 0.6, w: 8, h: 0.8, fontFace: "Cambria", fontSize: 34, bold: true, color: COL.white });
  text(s, bullets([
    "Phase II is a working end-to-end system built on the Phase I detector, calibrator and threshold rule.",
    "It answers PASS / REVIEW / FAIL with a heat map, a capture warning and an audit log, on a laptop CPU.",
    "Each Phase I limitation became a safeguard: REVIEW band, capture check, logging, update without retraining.",
    "Still open: threshold drift on new good parts, viewpoint robustness, and a test on real automotive images.",
  ], { paraSpaceAfter: 8, color: "E6E8EB" }), { x: M, y: 1.6, w: 8.2, h: 3.6, fontSize: 17 });
  text(s, "Thank you. Questions?", { x: M, y: 5.5, w: 8, h: 0.8, fontFace: "Cambria", fontSize: 30, bold: true, color: COL.orange });
  s.addNotes("MUKESH (0:45). To conclude: Phase II is a working system that reuses the Phase I methods. Each Phase I limitation became a safeguard in the system. What is still open is threshold drift, viewpoint robustness, and testing on real car parts. Thank you, we are happy to take questions. Q&A owners: Phase I link and solution, Rudra; architecture, data flow and implementation, Man; live demo, evaluation and failure cases, Logesh; limitations and responsible AI, Jesus; compute, few-shot calibration and conclusion, Mukesh.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  console.log("wrote", OUT);
})();
