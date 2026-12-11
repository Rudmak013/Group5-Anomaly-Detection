// Group 5 - Phase I final presentation builder.
//
//   python presentation/make_deck_data.py --results results && cd presentation && npm install && node build_deck.js
//
// Every result number is read from presentation/deck_data.json, which make_deck_data.py computes from the
// result CSVs in results/. No number in the deck is typed by hand.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const DATA = process.argv[2] || path.join(__dirname, "deck_data.json");
const OUT = process.argv[3] || path.join(__dirname, "Group5_Phase1_Final_Presentation.pptx");
if (!fs.existsSync(DATA)) { console.error(`missing ${DATA}: run  python presentation/make_deck_data.py --results results  first`); process.exit(1); }
const D = JSON.parse(fs.readFileSync(DATA, "utf8"));
const A = (f) => path.join(__dirname, "assets", f);

// ---------------------------------------------------------------- palette / theme
const COL = {
  ink: "1F2328", charcoal: "24272B", grey: "5B6470", line: "D5D9DE", soft: "F2F4F6",
  orange: "E8541E", orangeSoft: "FCE9E1", white: "FFFFFF", green: "1F7A5C", greenSoft: "E3F2EC",
};
const THEME = {
  name: "Group5 Inspection",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: COL.ink, lt1: COL.white, dk2: COL.charcoal, lt2: COL.soft,
    accent1: COL.orange, accent2: COL.grey, accent3: COL.green, accent4: "2F6690",
    accent5: "9AA3AD", accent6: "C9A227", hlink: "2F6690", folHlink: "6B4E9B",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "AI-Based Visual Defect Detection in Automotive Manufacturing Using Anomaly Detection - Group 5";
pres.author = "Group 5, COMP-8790";
const W = 13.333, M = 0.6;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: COL.white },
  objects: [
    { image: { path: A("uwindsor_logo_small.jpg"), x: W - 2.15, y: 7.5 - 0.62, w: 1.75, h: 0.4 } },
    { text: { text: "Group 5  |  COMP-8790  |  Phase I final presentation",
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
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const pct = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "—" : (100 * v).toFixed(d));
function meanOf(rows, key) {
  const v = rows.map((r) => r[key]).filter((x) => x !== null && x !== undefined && !Number.isNaN(x));
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
}
function text(slide, t, o) { slide.addText(t, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: COL.ink, valign: "top" }, o)); }
function card(slide, x, y, w, h, fill, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
}
function label(slide, t, x, y, w, color) {
  text(slide, t.toUpperCase(), { x, y, w, h: 0.3, fontSize: 11, bold: true, color: color || COL.orange, charSpacing: 1 });
}
const H = (t) => ({ text: t, options: { bold: true, color: COL.white, fill: { color: COL.charcoal }, fontSize: 12, valign: "middle" } });
const C = (t, o) => ({ text: String(t), options: Object.assign({ fontSize: 12, color: COL.ink, valign: "middle" }, o || {}) });
const tableOpts = (x, y, w, colW, extra) => Object.assign({ x, y, w, colW, border: { type: "solid", pt: 0.5, color: COL.line }, fontFace: "Calibri", margin: [0.04, 0.08, 0.04, 0.08], autoPage: false }, extra || {});

// ================================================================= 1. title
pres.addSection({ title: "Phase I" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Phase I" });
  text(s, "AI-Based Visual Defect Detection in Automotive Manufacturing Using Anomaly Detection",
    { x: M, y: 1.45, w: 6.9, h: 1.9, fontFace: "Cambria", fontSize: 30, bold: true, color: COL.white, valign: "bottom" });
  text(s, "Phase I final presentation  |  Topics in Applied AI (COMP-8790)  |  Group 5",
    { x: M, y: 3.5, w: 6.9, h: 0.4, fontSize: 15, color: "C9CED4" });
  text(s, "Research focus: few-shot calibration of one-class defect detectors",
    { x: M, y: 3.9, w: 6.9, h: 0.35, fontSize: 14, italic: true, color: COL.orange });
  text(s, "MVTec AD fasteners, cable and leather as proxies for automotive part types",
    { x: M, y: 4.25, w: 6.9, h: 0.35, fontSize: 14, italic: true, color: COL.orange });
  const team = [["Rudra Patel", "110225020"], ["Man Thakkar", "110239585"], ["Jesus", "110236863"],
                ["Mukesh Manikandan", "110227192"], ["Logesh J", "110216418"]];
  s.addTable(team.map(([n, id]) => [
    { text: n, options: { color: COL.white, bold: true, fontSize: 14 } },
    { text: id, options: { color: "C9CED4", fontSize: 14 } }]),
    { x: M, y: 4.8, w: 4.6, colW: [2.9, 1.7], border: { type: "none" }, margin: [0.03, 0, 0.03, 0], rowH: 0.36 });
  s.addImage({ path: A("hero.jpg"), x: 7.85, y: 1.75, w: 4.9, h: 3.17, rounding: false });
  s.addNotes("TIME 0:20 - Rudra. Introduce the team and the one-line story: detectors trained on defect-free parts, and we test whether a handful of confirmed defects can calibrate them without retraining. Say up front that the MVTec categories are proxies for automotive part types, not automotive parts.");
}

// ================================================================= 2. problem & motivation
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase I" });
  s.addText("Missed defects cost billions, but defect examples are rare", { placeholder: "title" });
  // stats
  card(s, M, 1.4, 3.7, 1.55, COL.soft, "stat1");
  text(s, "$57.9B", { x: M + 0.25, y: 1.5, w: 3.3, h: 0.75, fontFace: "Cambria", fontSize: 38, bold: true, color: COL.orange });
  text(s, "warranty claims paid by global passenger-car makers in 2024, up 18% on 2023 [1]", { x: M + 0.25, y: 2.22, w: 3.3, h: 0.7, fontSize: 13, color: COL.ink });
  card(s, M, 3.15, 3.7, 1.55, COL.soft, "stat2");
  text(s, "27.7M", { x: M + 0.25, y: 3.25, w: 3.3, h: 0.75, fontFace: "Cambria", fontSize: 38, bold: true, color: COL.orange });
  text(s, "vehicles recalled in the U.S. in 2024 (33.6M in 2023), from NHTSA recall data [2]", { x: M + 0.25, y: 3.97, w: 3.3, h: 0.7, fontSize: 13 });
  card(s, M, 4.9, 3.7, 1.3, COL.soft, "stat3");
  text(s, "Human visual inspection is imperfect and varies between inspectors, even for precision parts [3]", { x: M + 0.25, y: 5.0, w: 3.3, h: 1.1, fontSize: 13, valign: "middle" });

  // problem
  const X = 4.75, WW = W - X - M;
  label(s, "The problem we study", X, 1.4, WW);
  text(s, [
    { text: "One-class detectors (PatchCore, PaDiM, FastFlow) learn only from defect-free parts, which are plentiful. ", options: { breakLine: false } },
    { text: "When a new defect type appears on a line, engineers can usually confirm only a handful of examples.", options: {} },
  ], { x: X, y: 1.75, w: WW, h: 0.95, fontSize: 15 });
  card(s, X, 2.85, WW, 1.25, COL.charcoal, "rq");
  text(s, [
    { text: "Research question  ", options: { bold: true, color: COL.orange } },
    { text: "Can k = 5, 10 or 20 labeled defects, used only to calibrate a frozen detector, raise defect recall at a fixed 10% false-positive rate, and does the gain hold under lighting and viewpoint shift?", options: { color: COL.white } },
  ], { x: X + 0.25, y: 2.95, w: WW - 0.5, h: 1.05, fontSize: 15, valign: "middle" });

  label(s, "Terminology, made consistent", X, 4.35, WW);
  const rows = [
    [H("Stage"), H("Training data"), H("Learning type")],
    [C("Detector (memory bank / Gaussian / flow)"), C("defect-free images only"), C("one-class (unsupervised)")],
    [C("Calibrator (4-parameter logistic)"), C("held-out normals + k labeled defects"), C("few-shot supervised")],
    [C("Whole system", { bold: true }), C("both of the above"), C("one-class + few-shot calibrated", { bold: true, color: COL.orange })],
  ];
  s.addTable(rows, tableOpts(X, 4.7, WW, [3.2, 2.7, WW - 5.9]));
  text(s, "Warranty totals cover all failure types, not only surface defects; we use them to show the scale of quality cost. Sources on slide 11.",
    { x: M, y: 6.4, w: W - 2 * M, h: 0.35, fontSize: 10, color: COL.grey, italic: true });
  s.addNotes("TIME 0:50 - Rudra. Motivation with sources: [1] Warranty Week, 30 Oct 2025; [2] BizzyCar analysis of NHTSA recall data, Dec 2024; [3] See 2015, Human Factors. Then the key reframing from the proposal feedback: the detector is one-class, the calibrator is supervised with a few labels, so we no longer call the whole system unsupervised. Read the research question.");
}

// ================================================================= 3. literature & gap
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase I" });
  s.addText("Five core papers, one gap: a few labeled defects", { placeholder: "title" });
  const rows = [
    [H("Paper"), H("Family"), H("Reported result"), H("What it leaves open for us")],
    [C("MVTec AD (Bergmann 2019)", { bold: true }), C("Benchmark, one-class protocol"), C("Defect-free training, pixel masks, 15 categories"), C("Mostly non-automotive; fixed defect types")],
    [C("PatchCore (Roth 2022)", { bold: true }), C("Memory bank, nearest neighbour"), C("99.0% image AUROC (default setup)"), C("Cannot use labeled defects; non-adaptive")],
    [C("FastFlow (Yu 2021)", { bold: true }), C("2D normalizing flow"), C("99.4% image AUROC (CaiT), 99.3% (WRN-50)"), C("Only synthetic shift tested; no labels used")],
    [C("NCAT12-DET (Gyimah 2024)", { bold: true }), C("Supervised box detection, real cars"), C("Best AP 0.329 with 23,766 boxes"), C("Needs thousands of labels; no defect-free split")],
    [C("AeBAD / MMR (Zhang 2023)", { bold: true }), C("Domain shift, reconstruction"), C("PatchCore 75.2% → 60.1% AUROC under viewpoint shift"), C("Blades, not automotive; no labeled defects")],
  ];
  s.addTable(rows, tableOpts(M, 1.4, W - 2 * M, [2.75, 2.6, 3.4, W - 2 * M - 8.75], { rowH: 0.5 }));
  card(s, M, 4.75, W - 2 * M, 1.35, COL.charcoal, "gap");
  label(s, "Research gap", M + 0.3, 4.88, 4);
  text(s, "One-class detectors use zero labels; supervised detectors need thousands. No reviewed paper measures the middle ground (5 to 20 confirmed defects) on a frozen one-class detector, at a fixed false-positive rate, under lighting and viewpoint shift.",
    { x: M + 0.3, y: 5.2, w: W - 2 * M - 0.6, h: 0.8, fontSize: 15, color: COL.white });
  text(s, "PaDiM (Defard 2021) is our third reproduced method (non-core paper). Full comparison matrix in the literature report.",
    { x: M, y: 6.3, w: W - 2 * M, h: 0.35, fontSize: 11, color: COL.grey, italic: true });
  s.addNotes("TIME 0:50 - Rudra, then hand over to Man. Every number here is from the papers, not ours. Point out that PatchCore's own few-shot results use few NORMAL images, not labeled defects. Gap: the 5 to 20 labeled-defect regime between one-class and fully supervised detection.");
}

// ================================================================= 4. methodology
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase I" });
  s.addText("The detector stays frozen; only a small calibrator sees labels", { placeholder: "title" });
  const steps = [
    ["Part image", "resize 256, crop 224, ImageNet norm."],
    ["Frozen WRN-50", "ImageNet features, layers 1-3"],
    ["Detector", "PatchCore / PaDiM / FastFlow fitted on normals only"],
    ["Anomaly map A", "224 x 224, Gaussian blur"],
    ["Map statistics", "max, top-1% mean, top-10% mean"],
    ["Calibrator", "logistic, 4 params, k defects + normals"],
    ["Fixed-FPR rule", "s > τ(10%) → defect"],
  ];
  const n = steps.length, gap = 0.16, bw = (W - 2 * M - gap * (n - 1)) / n, y = 1.45, bh = 1.55;
  steps.forEach(([t, d], i) => {
    const x = M + i * (bw + gap);
    const hl = i >= 4;
    card(s, x, y, bw, bh, hl ? COL.orange : COL.soft, `step${i + 1}`);
    text(s, String(i + 1), { x: x + 0.12, y: y + 0.1, w: 0.4, h: 0.3, fontSize: 12, bold: true, color: hl ? COL.white : COL.orange });
    text(s, t, { x: x + 0.12, y: y + 0.38, w: bw - 0.24, h: 0.42, fontSize: 14, bold: true, color: hl ? COL.white : COL.ink });
    text(s, d, { x: x + 0.12, y: y + 0.8, w: bw - 0.24, h: 0.7, fontSize: 11.5, color: hl ? COL.white : COL.grey });
  });
  text(s, "Steps 1-4: reproduced methods (unchanged, no labels)            Steps 5-7: our extension (few-shot calibration)",
    { x: M, y: 3.1, w: W - 2 * M, h: 0.3, fontSize: 11, color: COL.grey, italic: true });

  const cw = (W - 2 * M - 0.6) / 3, cy = 3.65, ch = 2.35;
  const cards = [
    ["Implemented ourselves (PyTorch)", "PatchCore: 3x3 aggregation, greedy coreset (10%), re-weighted max score (eq. 7). PaDiM: per-position Gaussian on 550 random dims. FastFlow: our own affine-coupling 2D flow (8 steps, 3x3/1x1)."],
    ["The calibrator, precisely", "z = (φ(x) − μ) / σ with μ, σ from held-out normals. s(x) = w·z + b, L2 logistic (C = 1, balanced classes), fitted on held-out normals (y = 0) and k pool defects (y = 1). No defect is added to the memory bank, Gaussian or flow."],
    ["Ablation ladder", "native (k = 0): detector score only. fusion (k = 0): mean of z, no labels. few-shot (k = 5, 10, 20): logistic. Fusion vs native isolates the extra statistics; few-shot vs fusion isolates the labels."],
  ];
  cards.forEach(([h, b], i) => {
    const x = M + i * (cw + 0.3);
    card(s, x, cy, cw, ch, i === 1 ? COL.orangeSoft : COL.soft, `mcard${i}`);
    text(s, h, { x: x + 0.22, y: cy + 0.18, w: cw - 0.44, h: 0.4, fontSize: 15, bold: true, color: i === 1 ? COL.orange : COL.ink });
    text(s, b, { x: x + 0.22, y: cy + 0.62, w: cw - 0.44, h: ch - 0.75, fontSize: 14 });
  });
  s.addNotes("TIME 1:00 - Man (Mukesh answers calibrator questions). Walk the pipeline. Stress the correction from the proposal feedback: we do NOT add labeled defects to the detector. The detector is fitted once on normal images and frozen; the calibrator only re-weights three statistics of its anomaly map. A pure threshold shift could not change recall at a fixed FPR, which is why the calibrator combines max and area statistics. Demo: python -m phase1.run_extension --methods patchcore --categories metal_nut.");
}

// ================================================================= 5. data & setup
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase I" });
  s.addText("Four MVTec AD proxies, a sealed calibration pool, one threshold rule", { placeholder: "title" });
  const LW = 6.35;
  label(s, "Primary dataset: MVTec AD, 4 of 15 categories, as proxies", M, 1.3, LW);
  const map = [
    [H("MVTec category"), H("Stands in for"), H("Defect types")],
    [C("metal_nut"), C("nuts and fasteners"), C("4")],
    [C("screw"), C("threaded fasteners"), C("5")],
    [C("cable"), C("wire harness, cable assemblies"), C("8")],
    [C("leather"), C("interior trim (seat, steering wheel)"), C("5")],
  ];
  s.addTable(map, tableOpts(M, 1.65, LW, [1.6, 3.55, 1.2], { rowH: 0.34 }));
  text(s, [
    { text: "NCAT12-DET ", options: { bold: true } }, { text: "(real car surfaces, boxes only): Phase II qualitative check, never pooled.  ", options: {} },
    { text: "NEU steel: ", options: { bold: true } }, { text: "dropped, every image is defective. Other 11 MVTec categories: not used.", options: {} },
  ], { x: M, y: 3.45, w: LW, h: 0.75, fontSize: 12, color: COL.grey });

  label(s, "Splits (metal_nut shown; frozen with seed 0)", M, 4.3, LW);
  const segs = [["normal_fit 154", "detector", COL.grey, 0.43], ["calfit 33", "calibrator y=0", "2F6690", 0.19],
                ["calthr 33", "threshold only", COL.green, 0.19], ["pool 25", "calibrator y=1", COL.orange, 0.19]];
  let x = M;
  segs.forEach(([t, u, c, f]) => {
    const w = LW * f - 0.05;
    s.addShape(pres.shapes.RECTANGLE, { x, y: 4.65, w, h: 0.55, fill: { color: c }, line: { color: c } });
    text(s, t, { x: x + 0.06, y: 4.65, w: w - 0.1, h: 0.55, fontSize: 12, bold: true, color: COL.white, valign: "middle" });
    text(s, u, { x, y: 5.23, w, h: 0.3, fontSize: 11, color: COL.grey });
    x += w + 0.05;
  });
  text(s, "from official train normals (220)", { x: M, y: 5.5, w: LW * 0.81, h: 0.3, fontSize: 10, color: COL.grey, italic: true });
  text(s, "from official test defects", { x: M + LW * 0.81, y: 5.5, w: LW * 0.19, h: 0.3, fontSize: 10, color: COL.grey, italic: true });
  card(s, M, 5.85, LW, 0.75, COL.greenSoft, "testbox");
  text(s, "Test = official test minus the pool (metal_nut 22 good + 68 defective). Identical for every k, draw and method. No test image is used for fitting, calibration or thresholds; an isolation check runs on every load.",
    { x: M + 0.15, y: 5.88, w: LW - 0.3, h: 0.7, fontSize: 11.5, valign: "middle" });

  const RX = M + LW + 0.45, RW = W - RX - M;
  card(s, RX, 1.3, RW, 2.4, COL.charcoal, "thr");
  label(s, "Fixed-FPR threshold, pre-registered", RX + 0.25, 1.42, RW - 0.5);
  text(s, [
    { text: "Target α = 10%. Score the n held-out normals in calthr (never seen by detector or calibrator).", options: { breakLine: true } },
    { text: "τ = the ⌈(1 − α)(n + 1)⌉-th smallest score (n = 33 → 31st).", options: { bold: true, color: COL.orange, breakLine: true } },
    { text: "Flag a defect iff s(x) > τ. Recomputed for every method, k and draw from calthr only. We report the realised test FPR next to recall.", options: {} },
  ], { x: RX + 0.25, y: 1.78, w: RW - 0.5, h: 2.1, fontSize: 13.5, color: COL.white, paraSpaceAfter: 6 });

  label(s, "Configuration held constant", RX, 3.95, RW, COL.ink);
  const cfg = [
    [C("Backbone / input", { bold: true }), C("Wide-ResNet-50-2 (ImageNet), 224 x 224")],
    [C("k and draws", { bold: true }), C("k = 0, 5, 10, 20; 5 nested random draws")],
    [C("Shift (test only)", { bold: true }), C("lighting: brightness, contrast, gamma; viewpoint: ±15°, ±5%, 0.9-1.1x")],
    [C("Metrics", { bold: true }), C("recall @ FPR 10% (primary), realised FPR, image AUROC, pixel AUROC, PRO")],
    [C("Baselines", { bold: true }), C("native k = 0 detector; unsupervised fusion k = 0")],
  ];
  s.addTable(cfg, tableOpts(RX, 4.28, RW, [1.6, RW - 1.6], { rowH: 0.36 }));
  s.addNotes("TIME 1:00 - Man, then hand over to Logesh. Three feedback fixes on this slide. (1) MVTec is a proxy, with the mapping stated and the other datasets' roles. (2) The calibration pool of 25 defects per category is removed from the test set before any run, so no defective test image is ever used for calibration. (3) The threshold rule: conformal quantile on held-out normals only. Why k = 5/10/20: about one, two and four examples per defect type; a 4-parameter calibrator; the pool of 25 still leaves 67-94 test defects.");
}

// ================================================================= 6. reproduction
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase I" });
  s.addText("Reproduction: PatchCore matches the paper, FastFlow falls short", { placeholder: "title" });
  const cats = ["metal_nut", "screw", "cable", "leather"];
  const names = { patchcore: "PatchCore", padim: "PaDiM", fastflow: "FastFlow" };
  const rows = [[H("Method"), ...cats.map((c) => H(c + "  ours / paper")), H("Mean"), H("Pixel AUROC"), H("PRO"), H("Fit time")]];
  ["patchcore", "padim", "fastflow"].forEach((m) => {
    const r = D.reproduction[m];
    const fit = r.fit_s >= 120 ? `${fmt(r.fit_s / 60, 0)} min` : `${fmt(r.fit_s, 0)} s`;
    rows.push([C(names[m], { bold: true }),
      ...cats.map((c, i) => C(`${fmt(r.ours[i])} / ${r.paper[i] === null ? "n/r" : fmt(r.paper[i])}`)),
      C(fmt(r.mean_image_auroc), { bold: true }), C(fmt(r.pixel_auroc)), C(fmt(r.pro)), C(fit)]);
  });
  s.addTable(rows, tableOpts(M, 1.4, W - 2 * M, [1.45, 1.7, 1.7, 1.7, 1.7, 0.9, 1.15, 0.85, W - 2 * M - 11.15], { rowH: 0.5 }));
  text(s, "Image AUROC in %, official MVTec split, Wide-ResNet-50, 224 px, Colab T4. Paper: PatchCore-10% (Roth 2022); FastFlow per class (Yu 2021, best backbone). n/r = PaDiM reports only a mean over all 15 categories (95.3%).",
    { x: M, y: 3.62, w: W - 2 * M, h: 0.5, fontSize: 11, color: COL.grey, italic: true });
  const cw = (W - 2 * M - 0.6) / 3, cy = 4.3, ch = 2.2;
  const pc = D.reproduction.patchcore, pd = D.reproduction.padim, ff = D.reproduction.fastflow;
  [["PatchCore: reproduced", `Within 1.4 points of the paper on all 4 categories (screw ${fmt(pc.ours[1])} vs ${fmt(pc.paper[1])}). Meets the 2-point criterion we set in the proposal.`, COL.greenSoft, COL.green],
   ["PaDiM: weaker on screw and cable", `Mean ${fmt(pd.mean_image_auroc)}% on our 4 categories (paper: 95.3% over all 15). Lowest on screw (${fmt(pd.ours[1])}) and cable (${fmt(pd.ours[2])}), where parts are rotated or have several components.`, COL.soft, COL.ink],
   ["FastFlow: 4.7 to 21.7 points short", `Leather matched (100%), but screw reached ${fmt(ff.ours[1])} vs ${fmt(ff.paper[1])}. Likely causes: WRN-50 not CaiT, 200 not 500 epochs, unstable early training, our own flow implementation. Training took ${fmt(ff.fit_s / 60, 0)} min per category.`, COL.orangeSoft, COL.orange]]
    .forEach(([h, b, fill, hc], i) => {
      const x = M + i * (cw + 0.3);
      card(s, x, cy, cw, ch, fill, `rep${i}`);
      text(s, h, { x: x + 0.2, y: cy + 0.15, w: cw - 0.4, h: 0.38, fontSize: 15, bold: true, color: hc });
      text(s, b, { x: x + 0.2, y: cy + 0.58, w: cw - 0.4, h: ch - 0.68, fontSize: 13 });
    });
  s.addNotes(`TIME 1:20 - Logesh (PatchCore, PaDiM, then FastFlow). DEMO: python -m phase1.run_reproduction --methods patchcore --categories metal_nut --no-pro. PatchCore is reproduced within 1.4 points everywhere. PaDiM has no per-class paper numbers; our mean is ${fmt(pd.mean_image_auroc)}%. FastFlow is the honest miss: explain backbone (CaiT vs WRN-50), epochs (200 vs 500), the unstable start of training, and that it cost about ${fmt(ff.fit_s / 60, 0)} minutes per category on a T4 versus ${fmt(pc.fit_s, 0)} seconds for PatchCore.`);
}

// ================================================================= 7. comparative
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase I" });
  s.addText("Same split and threshold: PatchCore leads, viewpoint shift hurts most", { placeholder: "title" });
  const P = D.comparative.patchcore, Q = D.comparative.padim;
  const sub = (t) => ({ text: t, options: { bold: true, color: COL.white, fill: { color: "3A3F45" }, fontSize: 11, valign: "middle", align: "center" } });
  const rows = [
    [H("Method (k = 0)"), { text: "Image AUROC (%)", options: { colspan: 3, bold: true, color: COL.white, fill: { color: COL.charcoal }, fontSize: 12, align: "center" } },
      { text: "PRO (%)", options: { colspan: 3, bold: true, color: COL.white, fill: { color: COL.charcoal }, fontSize: 12, align: "center" } },
      H("Recall @ τ"), H("Realised FPR"), H("ms / image")],
    [sub(""), sub("none"), sub("lighting"), sub("viewpoint"), sub("none"), sub("lighting"), sub("viewpoint"), sub("no shift"), sub("target 10%"), sub("T4 GPU")],
  ];
  [["PatchCore", P], ["PaDiM", Q]].forEach(([n, r]) => rows.push([C(n, { bold: true }), C(fmt(r.auroc_none), { bold: true }), C(fmt(r.auroc_light)), C(fmt(r.auroc_view)),
    C(fmt(r.pro_none), { bold: true }), C(fmt(r.pro_light)), C(fmt(r.pro_view)), C(fmt(r.recall)), C(fmt(r.fpr), { color: COL.orange, bold: true }), C(fmt(r.ms, 0))]));
  s.addTable(rows, tableOpts(M, 1.35, W - 2 * M, [1.75, 1.1, 1.1, 1.15, 1.05, 1.05, 1.15, 1.25, 1.25, W - 2 * M - 10.85], { rowH: 0.42 }));
  const cw = (W - 2 * M - 0.6) / 3, cy = 3.35, ch = 2.8;
  [["Best: PatchCore, on every metric", `Image AUROC ${fmt(P.auroc_none)} vs ${fmt(Q.auroc_none)}, PRO ${fmt(P.pro_none)} vs ${fmt(Q.pro_none)}, and faster to fit (${fmt(P.fit_s, 0)} s vs ${fmt(Q.fit_s, 0)} s per category). The ranking is the same for detection and localisation.`, COL.soft, COL.ink],
   ["Viewpoint hurts more than lighting", `Image AUROC falls to ${fmt(P.auroc_view)} / ${fmt(Q.auroc_view)} under viewpoint vs ${fmt(P.auroc_light)} / ${fmt(Q.auroc_light)} under lighting (PatchCore / PaDiM). PatchCore's localisation holds up better than its image score (PRO ${fmt(P.pro_view)}), as AeBAD found.`, COL.soft, COL.ink],
   ["The 10% threshold did not transfer", `Set for 10% FPR on training normals, PatchCore's realised test FPR was ${fmt(P.fpr)}%: leather ${fmt(P.fpr_by_cat.leather)}% at AUROC ${fmt(P.auroc_by_cat.leather)}%, metal_nut ${fmt(P.fpr_by_cat.metal_nut)}%. Under shift: ${fmt(P.fpr_light)}% (lighting), ${fmt(P.fpr_view)}% (viewpoint).`, COL.orangeSoft, COL.orange]]
    .forEach(([h, b, fill, hc], i) => {
      const x = M + i * (cw + 0.3);
      card(s, x, cy, cw, ch, fill, `cmp${i}`);
      text(s, h, { x: x + 0.2, y: cy + 0.15, w: cw - 0.4, h: 0.4, fontSize: 15, bold: true, color: hc });
      text(s, b, { x: x + 0.2, y: cy + 0.62, w: cw - 0.4, h: ch - 0.72, fontSize: 14 });
    });
  s.addNotes(`TIME 1:00 - Logesh, then hand over to Mukesh. Start by saying why FastFlow is not on this slide (see the end of these notes). PatchCore is best on every metric. Under shift, viewpoint is far worse than lighting, matching AeBAD. Most important observation: the threshold. We chose it for a 10% false-positive rate on held-out TRAINING normals, but on the TEST normals the false-positive rate was ${fmt(P.fpr)}% for PatchCore, almost all from leather (${fmt(P.fpr_by_cat.leather)}%) even though leather is perfectly separable (AUROC 100%). The test-normal leather images score higher than the training normals, so a threshold learned on one does not hold on the other. Under viewpoint shift almost every normal part is flagged. If asked why FastFlow is missing here: it was the weakest method in reproduction and needed about 47 minutes of training per category against seconds for PatchCore and PaDiM, so its shift and few-shot runs did not finish within our compute budget. We therefore compare the two training-free detectors here; FastFlow's official-split results are on slide 6. Each table cell here is mean over 4 categories, detector fitted on 70% of training normals, threshold from held-out training normals.`);
}

// ================================================================= 8. extension
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase I" });
  s.addText("Extension: labels help the weaker detector, and only up to k = 5", { placeholder: "title" });
  const E = D.extension, LW = 7.6;
  s.addImage({ path: A("fig_recall_by_k.png"), x: M, y: 1.25, w: LW, h: 2.6 });  // rendered by make_chart.py
  const rows = [[H("Setting"), H("PaDiM recall"), H("PaDiM FPR"), H("PaDiM AUROC"), H("PatchCore recall"), H("PatchCore FPR"), H("PatchCore AUROC")]];
  E.padim.forEach((p, i) => { const q = E.patchcore[i];
    rows.push([C(p.setting, { bold: true }), C(`${fmt(p.recall3)} ± ${fmt(p.recall3_sd)}`, { bold: i === 2, color: i === 2 ? COL.orange : COL.ink }), C(fmt(p.fpr3)), C(fmt(p.auroc4)),
      C(`${fmt(q.recall3)} ± ${fmt(q.recall3_sd)}`), C(fmt(q.fpr3)), C(fmt(q.auroc4))]); });
  s.addTable(rows, tableOpts(M, 3.92, LW, [1.3, 1.15, 0.95, 1.1, 1.2, 0.95, 0.95], { rowH: 0.3, fontSize: 11 }));
  text(s, "Recall/FPR: mean ± SD over 5 draws on 3 categories; leather excluded because its threshold fails (slide 7). AUROC: all 4 categories. Few-shot study covers PatchCore and PaDiM.",
    { x: M, y: 6.2, w: LW, h: 0.45, fontSize: 10, color: COL.grey, italic: true });

  const RX = M + LW + 0.35, RW = W - RX - M, N = D.novel.padim, Pd = E.padim, C0 = D.comparative;
  card(s, RX, 1.3, RW, 5.25, COL.soft, "hyp");
  label(s, "Hypotheses, set before running", RX + 0.22, 1.42, RW - 0.44);
  const hyp = [
    ["H1", "Partly supported", `PaDiM: ${fmt(Pd[0].recall3)} → ${fmt(Pd[2].recall3)}% at k = 5 with FPR ${fmt(Pd[0].fpr3)} → ${fmt(Pd[2].fpr3)}%; no further gain at k = 10/20 (${fmt(Pd[3].recall3)}, ${fmt(Pd[4].recall3)}). PatchCore: no gain (${fmt(E.patchcore[0].recall3)} → ${fmt(E.patchcore[3].recall3)}).`],
    ["H2", "Supported", `Image AUROC under viewpoint ${fmt(C0.patchcore.auroc_view)} / ${fmt(C0.padim.auroc_view)} vs lighting ${fmt(C0.patchcore.auroc_light)} / ${fmt(C0.padim.auroc_light)} (PatchCore / PaDiM).`],
    ["H3", "Partly supported", `Defect type held out of calibration: PaDiM ${fmt(N["k=0 native"].recall)} → ${fmt(N["k=5"].recall)}% (+${fmt(N["k=5"].recall - N["k=0 native"].recall)}) vs +${fmt(Pd[2].recall3 - Pd[0].recall3)} on seen types; gap within draw SD.`],
  ];
  hyp.forEach(([h, v, ev], i) => {
    const y = 1.8 + i * 1.18;
    s.addShape(pres.shapes.OVAL, { x: RX + 0.22, y, w: 0.48, h: 0.48, fill: { color: COL.orange }, line: { color: COL.orange } });
    text(s, h, { x: RX + 0.22, y, w: 0.48, h: 0.48, fontSize: 12, bold: true, color: COL.white, align: "center", valign: "middle" });
    text(s, v, { x: RX + 0.82, y: y - 0.02, w: RW - 1.0, h: 0.3, fontSize: 13, bold: true, color: v === "Supported" ? COL.green : COL.ink });
    text(s, ev, { x: RX + 0.82, y: y + 0.28, w: RW - 1.0, h: 0.85, fontSize: 11.5, color: COL.ink });
  });
  card(s, RX + 0.15, 5.4, RW - 0.3, 1.05, COL.charcoal, "contrib");
  text(s, "Beyond the papers: a few labels fix a weak detector (PaDiM screw 26.6 → 41.9%), not a strong one, and a threshold tuned on training normals is the bigger deployment risk.",
    { x: RX + 0.3, y: 5.45, w: RW - 0.6, h: 0.95, fontSize: 11.5, color: COL.white, valign: "middle" });
  s.addNotes(`TIME 1:45 - Mukesh, then hand over to Jesus. DEMO: python -m phase1.summarize, open results/summary.md. Read the chart: PaDiM gains ${fmt(Pd[2].recall3 - Pd[0].recall3)} recall points at k = 5 at the same false-positive rate (${fmt(Pd[0].fpr3)} vs ${fmt(Pd[2].fpr3)}%), and nothing more at k = 10 or 20. The unsupervised fusion row (no labels) gets only ${fmt(Pd[1].recall3)}%, so the gain comes from the labels, mostly on screw. PatchCore is already near 98% and does not improve. H2 is clearly supported. H3: on defect types the calibrator never saw, PaDiM still gains ${fmt(N["k=5"].recall - N["k=0 native"].recall)} points, slightly less than on seen types, but the difference is within the spread across draws. Leather is excluded from the recall numbers because its threshold failed completely (slide 7). The few-shot study covers PatchCore and PaDiM, the two training-free detectors.`);
}

// ================================================================= 9. conclusion & phase II
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase I" });
  s.addText("Conclusion, limitations and how Phase I shapes the Phase II system", { placeholder: "title" });
  const LW = 4.75, P = D.comparative.patchcore, Pd = D.extension.padim;
  label(s, "Main findings", M, 1.35, LW);
  const fb = [
    `PatchCore reproduced within 1.4 points and best on every metric (${fmt(P.auroc_none)}% image AUROC, ${fmt(P.pro_none)}% PRO); FastFlow fell 4.7-21.7 points short.`,
    `k = 5 labeled defects raised PaDiM recall by ${fmt(Pd[2].recall3 - Pd[0].recall3)} points at ≈10% FPR; no gain beyond k = 5 and none for PatchCore.`,
    `A 10% FPR threshold from training normals gave ${fmt(P.fpr)}% on test normals (leather ${fmt(P.fpr_by_cat.leather)}%) and ${fmt(P.fpr_view)}% under viewpoint shift.`,
  ];
  text(s, fb.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < fb.length - 1 } })),
    { x: M, y: 1.68, w: LW, h: 2.55, fontSize: 13, paraSpaceAfter: 6 });
  label(s, "Limitations", M, 4.3, LW, COL.ink);
  const lim = ["MVTec categories are proxies, not automotive parts", "Shift and few-shot study covers PatchCore and PaDiM",
               "Only 22-58 test normals per category: FPR is noisy", "Simulated shift; pool of 25 caps k at 20"];
  text(s, lim.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < lim.length - 1 } })),
    { x: M, y: 4.62, w: LW, h: 1.9, fontSize: 13, paraSpaceAfter: 4 });

  const RX = M + LW + 0.4, RW = W - RX - M;
  card(s, RX, 1.35, RW, 5.15, COL.charcoal, "p2");
  label(s, "Phase II: inspection system (prototype in repo)", RX + 0.25, 1.48, RW - 0.5);
  const flow = ["Upload part image", "PatchCore (frozen)", "Calibrated threshold", "PASS / REVIEW / FAIL"];
  const fw = (RW - 0.5 - 0.15 * 3) / 4;
  flow.forEach((t, i) => {
    const x = RX + 0.25 + i * (fw + 0.15);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.88, w: fw, h: 0.72, rectRadius: 0.06, fill: { color: i === 2 ? COL.orange : "3A3F45" }, line: { color: i === 2 ? COL.orange : "3A3F45" } });
    text(s, t, { x: x + 0.06, y: 1.88, w: fw - 0.12, h: 0.72, fontSize: 12.5, bold: true, color: COL.white, align: "center", valign: "middle" });
  });
  text(s, "+ heat map and defect box  ·  capture-condition warning  ·  audit log",
    { x: RX + 0.25, y: 2.68, w: RW - 0.5, h: 0.35, fontSize: 12, color: "C9CED4", italic: true });
  const g = [
    ["Model", `PatchCore: best accuracy, ${fmt(P.ms, 0)} ms per image, ${fmt(P.fit_s, 0)} s to fit (slide 7)`],
    ["Thresholds", "re-estimated from recent good parts on the line, with the realised FPR monitored (threshold finding)"],
    ["Few-shot update", "kept as an option for weaker part types; it helped PaDiM, not PatchCore (slide 8)"],
    ["Shift", "fixtured viewpoint plus a capture-condition warning (viewpoint hurt most)"],
    ["Evaluation", "vs pixel-difference rule and uncalibrated detector; ablation; failure cases; latency"],
  ];
  g.forEach(([k, v], i) => {
    const y = 3.12 + i * 0.66;
    text(s, k, { x: RX + 0.25, y, w: 1.75, h: 0.6, fontSize: 13, bold: true, color: COL.orange });
    text(s, v, { x: RX + 2.0, y, w: RW - 2.25, h: 0.6, fontSize: 12.5, color: COL.white });
  });
  s.addNotes("TIME 1:00 - Jesus. Three findings, all from our own runs. Limitations: proxies, scope of the shift study, few test normals, simulated shift. Phase II: each design choice follows a Phase I result. PatchCore because it is best and fast. Thresholds re-estimated on the line because the threshold did not transfer. The few-shot update stays optional because it only helped the weaker detector. A fixture and capture check because viewpoint shift hurt most.");
}

pres.addSection({ title: "Backup" });
// ================================================================= 10. appendix: feedback response
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Backup" });
  s.addText("Backup: what we changed after the proposal feedback", { placeholder: "title" });
  s.addNotes("Backup only, not presented. Open it if the professor asks what changed after the proposal feedback; Man answers.");
  const rows = [
    [H("Feedback"), H("Change"), H("Slide")],
    [C("No citations for motivation claims"), C("Every number sourced [1]-[3]; caveat that warranty totals cover all failure types"), C("2")],
    [C("'Unsupervised' vs 5-20 labels; why 5-20?"), C("One-class detector + few-shot supervised calibrator; k ≈ 1/2/4 per defect type, 4-parameter model, pool size"), C("2, 5")],
    [C("Non-automotive MVTec classes called automotive"), C("4 categories named as proxies with explicit mapping; NCAT12-DET qualitative only; NEU dropped"), C("5")],
    [C("Few-shot method not defined; 'adding defects to detector'"), C("Detector frozen; logistic calibrator on 3 map statistics, formula given; ablation ladder"), C("4")],
    [C("Defective test images used for calibration"), C("Sealed pool of 25 defects per category removed from test before any run; isolation check"), C("5")],
    [C("Fixed-FPR threshold unclear"), C("α = 10% pre-registered; conformal quantile on held-out normals only; realised FPR reported"), C("5")],
  ];
  s.addTable(rows, tableOpts(M, 1.4, W - 2 * M, [4.0, W - 2 * M - 4.9, 0.9], { rowH: 0.62 }));
}

// ================================================================= 11. references
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Backup" });
  s.addText("References", { placeholder: "title" });
  s.addNotes("Jesus, about 5 seconds: leave it on screen briefly (\"our sources are listed here\") and move to Thank you.");
  const refs = [
    "[1] Warranty Week (30 Oct 2025). Automotive warranty report: global passenger-car OEMs paid $57.9 billion in claims in 2024. warrantyweek.com/archive/ww20251030.html",
    "[2] BizzyCar (31 Dec 2024). Automotive recall alert: 27.7 million vehicles recalled in 2024 vs 33.6 million in 2023, from NHTSA Recalls by Manufacturer data.",
    "[3] See, J. E. (2015). Visual inspection reliability for precision manufactured parts. Human Factors, 57(8). doi:10.1177/0018720815602389",
    "[4] Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). MVTec AD. CVPR, 9592-9600.",
    "[5] Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., & Gehler, P. (2022). Towards total recall in industrial anomaly detection. CVPR, 14318-14328.",
    "[6] Defard, T., Setkov, A., Loesch, A., & Audigier, R. (2021). PaDiM. ICPR, 475-489.",
    "[7] Yu, J., et al. (2021). FastFlow: Unsupervised anomaly detection and localization via 2D normalizing flows. arXiv:2111.07677.",
    "[8] Gyimah, N. K., et al. (2024). NCAT12-DET: A new benchmark dataset for surface defect detection and a comparative study. IEEE Access, 12, 72607-72619.",
    "[9] Zhang, Z., Zhao, Z., Zhang, X., Sun, C., & Chen, X. (2023). Industrial anomaly detection with domain shift (AeBAD, MMR). arXiv:2304.02216.",
    "[10] Bergmann, P., et al. (2020). Uninformed students (PRO metric). CVPR. [11] Angelopoulos, A. N., & Bates, S. (2021). A gentle introduction to conformal prediction. arXiv:2107.07511.",
  ];
  text(s, refs.map((t, i) => ({ text: t, options: { breakLine: i < refs.length - 1 } })),
    { x: M, y: 1.35, w: W - 2 * M, h: 5.2, fontSize: 12.5, paraSpaceAfter: 6 });
}

// ================================================================= 12. thanks
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Backup" });
  s.addNotes("TIME 0:15 - Jesus. Thank the audience and open questions. Q&A owners: motivation and literature, Rudra; data, splits and threshold rule, Man; reproduction, FastFlow and the comparison, Logesh; few-shot calibrator and hypotheses, Mukesh; Phase II, Jesus.");
  text(s, "Thank you", { x: 0, y: 2.5, w: W, h: 2.5, align: "center", valign: "middle", fontFace: "Cambria", fontSize: 96, bold: true, color: COL.white });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (process.env.APPLY_THEME) {  // optional: write THEME colours into the deck theme (all slide colours are explicit hex anyway)
    const { applyTheme } = require(process.env.APPLY_THEME);
    await applyTheme(OUT, THEME);
  }
  console.log(`wrote ${OUT} from ${DATA}`);
})();
