// Phase II deck: evaluation slides (8 and 9). Numbers come from deck_data_phase2.json (results/phase2/).
const fs = require("fs");
const path = require("path");

module.exports = function ({ pres, D, COL, W, M, text, card, label, H, C, tableOpts, bullets, pct, f0, S, percat, SYS_S }) {
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const noLeather = (sys, key) => mean(D.categories.filter((c) => c !== "leather").map((c) => percat(sys, "none", c)[key]));
  const B0 = S("B0", "none"), B1 = S("B1", "none"), A1 = S("A1", "none"), SS = S("S ", "none");

  // ================================================================= 8. evaluation results
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase II" });
    s.addText("Evaluation: the AI system far outperforms a rule-based check", { placeholder: "title" });
    text(s, `Untouched test split of ${D.categories.length} part types (22-58 good and 67-94 defective images each), same fixed-FPR threshold rule for every system, run on the MacBook CPU. Mean over part types.`,
      { x: M, y: 1.22, w: W - 2 * M, h: 0.5, fontSize: 12.5, color: COL.grey });
    const LW = 7.3;
    const rows = [
      [H("System"), H("Recall"), H("FPR"), H("F1"), H("AUROC"), H("FPR light"), H("FPR view")],
    ];
    [["B0", "B0 pixel-difference rule (no learning)"], ["B1", "B1 PatchCore, uncalibrated (k = 0)"], ["A1", "A1 + score fusion, no labels"], ["S ", "S full system (k = 10)"]].forEach(([k, name]) => {
      const n = S(k, "none"), l = S(k, "lighting"), v = S(k, "viewpoint");
      const bold = k === "S ";
      rows.push([C(name, { bold }), C(pct(n.recall), { bold }), C(pct(n.fpr), { bold }), C(n.f1.toFixed(3), { bold }), C(pct(n.image_auroc), { bold }),
        C(l ? pct(l.fpr) : "n/a", { color: COL.grey }), C(v ? pct(v.fpr) : "n/a", { color: COL.grey })]);
    });
    s.addTable(rows, tableOpts(M, 1.8, LW, [3.0, 0.75, 0.7, 0.7, 0.75, 0.7, 0.7], { fontSize: 12 }));
    text(s, "Recall, FPR and AUROC in %. FPR light / view: same test images under simulated lighting / viewpoint shift. The pixel rule is evaluated without shift.",
      { x: M, y: 3.95, w: LW, h: 0.45, fontSize: 10, italic: true, color: COL.grey });

    // key findings
    const kf = [
      ["AI vs rule", `Recall ${pct(B1.recall)}% vs ${pct(B0.recall)}%, AUROC ${pct(B1.image_auroc)}% vs ${pct(B0.image_auroc)}%: the deep one-class model is the substantive gain.`],
      ["Calibration (k = 10)", `F1 ${SS.f1.toFixed(3)} vs ${B1.f1.toFixed(3)} uncalibrated: no gain for PatchCore, as Phase I predicted. Its value is the fast update path for new defect types.`],
      ["Threshold drift", `Realised FPR ${pct(SS.fpr)}% vs the 10% target; ${pct(noLeather("S ", "fpr"))}% without leather. Shift makes it worse (${pct(S("S ", "lighting").fpr, 0)}% lighting, ${pct(S("S ", "viewpoint").fpr, 0)}% viewpoint).`],
    ];
    kf.forEach(([t, d], i) => {
      const y = 4.45 + i * 0.68;
      card(s, M, y, LW, 0.6, i === 0 ? COL.greenSoft : COL.orangeSoft, `kf${i}`);
      text(s, [{ text: t + ".  ", options: { bold: true } }, { text: d }], { x: M + 0.15, y: y + 0.04, w: LW - 0.3, h: 0.52, fontSize: 12, valign: "middle" });
    });

    // verdict chart
    const X = M + LW + 0.35, RW = W - X - M;
    const labels = [], pass = [], review = [], fail = [];
    D.categories.forEach((c) => ["normal", "defective"].forEach((t) => {
      const v = D.verdicts.find((r) => r.category === c && r.truth === t);
      labels.push(`${c} ${t === "normal" ? "good" : "defect"}`); pass.push(100 * v.PASS); review.push(100 * v.REVIEW); fail.push(100 * v.FAIL);
    }));
    s.addChart(pres.charts.BAR, [
      { name: "PASS", labels, values: pass }, { name: "REVIEW", labels, values: review }, { name: "FAIL", labels, values: fail }],
      { x: X, y: 1.75, w: RW, h: 4.75, barDir: "bar", barGrouping: "percentStacked", chartColors: [COL.green, "C9A227", COL.orange],
        showTitle: true, title: "Verdicts of the full system on test images (%)", titleFontSize: 12, titleColor: COL.ink, titleFontFace: "+mn-lt",
        showLegend: true, legendPos: "b", legendFontSize: 10, legendFontFace: "+mn-lt",
        catAxisLabelFontSize: 10, catAxisLabelColor: COL.ink, catAxisLabelFontFace: "+mn-lt", catAxisOrientation: "maxMin",
        valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
        showValue: false });
    const lat = D.latency_median_ms;
    s.addNotes(`LOGESH (1:30). We evaluated on the untouched test split of all four part types, with the same threshold rule for every system. The simple pixel-difference rule finds only ${pct(B0.recall, 0)} percent of defects. PatchCore finds ${pct(B1.recall, 0)} percent, with an AUROC of ${pct(B1.image_auroc, 0)}. So the AI model is the real gain. The few-shot calibrator with ten labels does not improve PatchCore, which is what Phase I predicted; we keep it because it lets an engineer add a new defect type in seconds. The weak point is the threshold: false alarms are ${pct(SS.fpr, 0)} percent instead of 10, mostly because of leather, and much worse under shift. The chart shows the verdicts: metal_nut and cable are almost perfect, screw sends a third of defects to REVIEW, and leather fails every good part. One image takes about ${f0(lat)} milliseconds on the laptop.`);
  }

  // ================================================================= 9. success and failure cases
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Phase II" });
    s.addText("Representative successes and failures, and why they happen", { placeholder: "title" });
    const IMG = (f) => path.join(__dirname, "assets", "phase2", f);
    const imgs = [
      ["overlay_metal_nut_good_000_PASS.jpg", "metal_nut good: PASS", COL.green],
      ["overlay_metal_nut_scratch_000_FAIL.jpg", "metal_nut scratch: FAIL", COL.green],
      ["overlay_cable_bent_wire_000_FAIL.jpg", "cable bent wire: FAIL", COL.green],
      ["failure_leather_false_alarm_good_75_FAIL.jpg", "leather GOOD part: FAIL (false alarm)", COL.orange],
      ["failure_screw_missed_defect_manipulated_front_55_PASS.jpg", "screw defect: PASS (missed)", COL.orange],
    ].filter(([f]) => fs.existsSync(IMG(f)));
    const sq = 1.55;
    let x = M;
    imgs.forEach(([f, cap, col], i) => {
      const wide = f.startsWith("failure_");
      const w = wide ? sq * 2 : sq;
      s.addImage({ path: IMG(f), x, y: 1.3, w, h: sq });
      text(s, cap, { x, y: 1.3 + sq + 0.05, w, h: 0.45, fontSize: 10.5, bold: true, color: col });
      x += w + 0.2;
    });
    const metal = D.verdicts.find((r) => r.category === "metal_nut" && r.truth === "defective");
    const cable = percat("S ", "none", "cable");
    const rows = [
      [H("Case"), H("What happened"), H("Cause"), H("What the system does / next step")],
      [C("Success: metal_nut, cable", { bold: true, color: COL.green }), C(`metal_nut: ${pct(metal.FAIL)}% of test defects FAIL; 10/10 demo parts correct. cable: recall ${pct(cable.recall, 0)}%, all 8 defect types caught`),
       C("Defects change local texture or shape, far from every good patch in the memory bank"), C("Heat map and box point at the defect (Phase I pixel AUROC 99.0%)")],
      [C("Failure: leather false alarms", { bold: true, color: COL.orange }), C("every good leather test image FAILs, although AUROC is 100% (ranking is perfect)"),
       C("thresholds come from training good parts; the test good parts score higher (calibration-set shift)"), C("re-estimate thresholds from recent good parts on the line; monitor FPR from the audit log")],
      [C("Failure: subtle screw defects", { bold: true, color: COL.orange }), C("6% of screw defects PASS (e.g. manipulated_front); 33% go to REVIEW"),
       C("screws lie at random angles, so small shape changes look like normal variation"), C("REVIEW band catches many; align parts or add more good orientations")],
      [C("Failure: viewpoint shift", { bold: true, color: COL.orange }), C(`FPR ${pct(S("S ", "viewpoint").fpr, 0)}% when parts are rotated or moved`),
       C("rotated patches are not in the memory bank of upright good parts"), C("fixtured camera; capture check; augment good images in future work")],
    ];
    s.addTable(rows, tableOpts(M, 3.45, W - 2 * M, [2.4, 3.5, 3.3, W - 2 * M - 9.2], { fontSize: 11 }));
    s.addNotes("LOGESH (1:30). Left, successes: a good nut passes with no hot spots, a scratched nut and a bent cable wire fail, and the heat map sits on the defect. Right, failures. Leather: every good leather image fails, although the ranking is perfect. The scores of new good leather are simply higher than those of the training leather, so the threshold is in the wrong place. The fix is to set thresholds from recent good parts on the line. Screw: some small shape defects pass, because screws lie at random angles and small changes look like normal variation; a third of screw defects go to REVIEW, so a person still sees them. Viewpoint shift breaks the threshold, so the camera must be fixed. Handoff: Jesus will cover the limitations.");
  }
};
