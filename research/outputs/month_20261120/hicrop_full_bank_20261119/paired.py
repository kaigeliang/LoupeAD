"""Paired category bootstrap of HiCrop minus HiFusion in pixel AP points."""
import csv
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
visa = root.parent / "related_baselines_20261117/course_runtime"
paths = {"visa": visa / "hifusion_matched_pixel_results.json", "mvtec": root.parent / "mvtec_course_20261118/hifusion_pixel_results.json"}
rows=[]
oracle_rows=[]
for dataset, path in paths.items():
    fused = json.loads(path.read_text())["cells"]
    crop={}
    if dataset=="visa":
        for row in json.loads((visa/"hifusion_pixel_results.json").read_text())["cells"]:
            if row["arm"]=="HiCrop":
                crop[row["class"],row["seed"],row["k"]]=row["metrics"]["pixel_ap"]
    else:
        for saved in root.glob("mvtec_*.json"):
            record=json.loads(saved.read_text())
            for row in record["cells"]:
                crop[record["category"],row["seed"],row["k"]]=row["pixel_ap"]
    diffs = {(r["class"],r["seed"],r["k"]):100*(crop[r["class"],r["seed"],r["k"]]-r["metrics"]["pixel_ap"]) for r in fused}
    categories=sorted({c for c,s,k in diffs})
    indices=np.random.default_rng(20261119).integers(len(categories),size=(10000,len(categories)))
    for k in [1,2,4,8]:
        paired=np.array([np.mean([diffs[c,s,k] for s in [0,1,2]]) for c in categories])
        lo,hi=np.quantile(paired[indices].mean(axis=1),[.025,.975])
        rows.append([dataset,k,paired.mean(),lo,hi])
        wins=[name for name,delta in zip(categories,paired) if delta<0]
        gain=float(np.maximum(-paired,0).mean())
        base=np.mean([crop[c,s,k]*100 for c in categories for s in [0,1,2]])
        oracle_rows.append([dataset,k,base,base+gain,gain,len(wins)," ".join(wins)])
with (root/"paired_pixel_ap.csv").open("w") as f:
    w=csv.writer(f);w.writerow(["dataset","shots","hicrop_minus_hifusion_pp","ci95_low","ci95_high"]);w.writerows(rows)

with (root/"class_oracle.csv").open("w") as f:
    w=csv.writer(f);w.writerow(["dataset","shots","hicrop_ap","class_oracle_ap","gain_pp","fusion_categories","fusion_category_names"]);w.writerows(oracle_rows)
