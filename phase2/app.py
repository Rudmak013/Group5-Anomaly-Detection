"""Phase II - Streamlit inspection app.

    streamlit run phase2/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from defectad.config import load_config, resolve
from phase2.system import InspectionSystem

st.set_page_config(page_title="Group 5 - Surface Defect Inspection", layout="wide")


@st.cache_resource
def get_system():
    return InspectionSystem(load_config())


system = get_system()
cats = system.categories()
st.title("Surface defect inspection")
st.caption("PatchCore one-class detector + few-shot calibrator (Group 5, COMP-8790). "
           "MVTec AD categories are used as proxies for automotive part types; this is a research prototype, "
           "not a certified inspection device.")
if not cats:
    st.error("No system artifacts found. Run `python -m phase2.fit_system` first (see README).")
    st.stop()

PROXY = {"metal_nut": "fastener (nut) proxy", "screw": "threaded fastener proxy",
         "cable": "wire-harness / cable proxy", "leather": "interior trim (leather) proxy"}
category = st.sidebar.selectbox("Part type", cats, format_func=lambda c: f"{c} - {PROXY.get(c, '')}")
tab_inspect, tab_update, tab_log = st.tabs(["Inspect", "Add new defect examples", "Audit log"])

with tab_inspect:
    files = st.file_uploader("Upload part image(s)", type=["png", "jpg", "jpeg", "bmp"], accept_multiple_files=True)
    for f in files or []:
        r = system.inspect(Image.open(f), category, source=f.name)
        color = {"PASS": "green", "REVIEW": "orange", "FAIL": "red"}[r["verdict"]]
        st.markdown(f"### {f.name}: :{color}[{r['verdict']}]")
        c1, c2, c3 = st.columns([1, 1, 1])
        c1.image(r["image"], caption="input (224 x 224 crop)")
        ov = Image.fromarray(r["overlay"])
        if r["box"]:
            ImageDraw.Draw(ov).rectangle(r["box"], outline=(0, 255, 255), width=2)
        c2.image(ov, caption="anomaly heat map (box = largest high-score region)")
        c3.metric("calibrated score", f"{r['score']:.2f}")
        c3.write(f"REVIEW above **{r['tau_review']:.2f}** (≈{100*system.cfg['system']['review_fpr']:.0f}% false-alarm rate "
                 f"on held-out good parts), FAIL above **{r['tau_fail']:.2f}** (≈{100*system.cfg['system']['fail_fpr']:.0f}%).")
        c3.write(f"model: {r['method']} · calibrated with k = {r['k']} labeled defects · version {r['version']} · "
                 f"{r['latency_ms']:.0f} ms")
        if r["capture_warning"]:
            st.warning(r["capture_warning"])

with tab_update:
    st.write("When a **new defect type** appears on the line, upload a few confirmed examples (5 to 20). "
             "Only the calibrator and thresholds are refitted (seconds); the detector and its memory bank are not "
             "changed. The previous version is kept for rollback.")
    new = st.file_uploader("Confirmed defective images", type=["png", "jpg", "jpeg", "bmp"],
                           accept_multiple_files=True, key="new")
    note = st.text_input("Note (defect name, who confirmed it)")
    if st.button("Recalibrate", disabled=not new):
        meta = system.recalibrate(category, [Image.open(f) for f in new], note)
        st.success(f"Calibrated with k = {meta['k']} defects. New thresholds: REVIEW > {meta['tau_review']:.2f}, "
                   f"FAIL > {meta['tau_fail']:.2f} (version {meta['version']}).")

with tab_log:
    p = resolve(system.cfg["system"]["audit_log"])
    if p.exists():
        st.dataframe(pd.read_csv(p).iloc[::-1], use_container_width=True)
    else:
        st.info("No inspections logged yet.")
