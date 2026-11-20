"""Combine raw image readouts with the corresponding HiCrop pixel evaluations."""
from pathlib import Path
import hashlib
import json
import statistics as st

root=Path(__file__).resolve().parent
visa_source=root.parent/"related_baselines_20261117/course_runtime/hifusion_pixel_results.json"
pixels=json.loads(visa_source.read_text())
pixel_lookup={(r["class"],r["seed"],r["k"]):r["metrics"] for r in pixels["cells"] if r["arm"]=="HiCrop"}
course={"candle","capsules","cashew","chewinggum","fryum","pipe_fryum"}
report={}
for dataset,ncat in (("visa",12),("mvtec",15)):
    cells=[]
    for path in sorted(root.glob(f"{dataset}_*.json")):
        block=json.loads(path.read_text())
        assert block["code"]==hashlib.sha256((root/"replay.py").read_bytes()).hexdigest()
        cat=block["category"]
        for r in block["cells"]:
            if dataset=="visa":
                assert block["inputs"]["manifest"]==pixels["manifest_sha256"]
                r.update(pixel_lookup[cat,r["seed"],r["k"]])
            cells.append(dict(r,category=cat))
    assert len(set((r["category"],r["seed"],r["k"]) for r in cells))==len(cells)==12*ncat
    for group in ([dataset,"course6"] if dataset=="visa" else [dataset]):
        source=[r for r in cells if group!="course6" or r["category"] in course]
        report[group]={}
        for k in (1,2,4,8):
            report[group][k]={}
            for metric in ("pixel_ap","aupro_030","image_auroc","image_ap","pixel_auroc","fpr"):
                v=[100*st.mean(r[metric] for r in source if r["seed"]==s and r["k"]==k) for s in (0,1,2)]
                report[group][k][metric]=dict(mean=st.mean(v),sd=st.stdev(v),seeds=v)
(root/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
