"""Batch inspection from the command line.

    python -m phase2.inspect_cli --category metal_nut --input path/to/images --out runs/batch1
"""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from defectad.config import load_config
from phase2.system import InspectionSystem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--input", required=True, help="image file or folder")
    ap.add_argument("--out", default="runs/cli")
    a = ap.parse_args()
    sysm = InspectionSystem(load_config())
    src = Path(a.input)
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in files:
        r = sysm.inspect(Image.open(f), a.category, source=str(f))
        Image.fromarray(r["overlay"]).save(out / f"{f.stem}_{r['verdict']}.png")
        rows.append(dict(file=str(f), verdict=r["verdict"], score=round(r["score"], 4), box=r["box"],
                         capture_warning=bool(r["capture_warning"]), latency_ms=round(r["latency_ms"], 1)))
        print(f"{r['verdict']:6s} {r['score']:8.3f}  {f}")
    pd.DataFrame(rows).to_csv(out / "verdicts.csv", index=False)
    print(f"wrote {out}/verdicts.csv")


if __name__ == "__main__":
    main()
