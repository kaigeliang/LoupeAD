import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
O = HERE.parent
V = O / "related_baselines_20261117/course_runtime"
M = O / "mvtec_course_20261118"
S = O / "hicrop_full_bank_20261119"
paths = {}
def read(p):
    raw = p.read_bytes()
    paths[str(p.relative_to(O))] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)

out = {}
for mode, images, pixels in (("visa",V/"hifusion_matched_image_results.json",V/"hifusion_matched_pixel_results.json"),
                             ("mvtec",M/"hifusion_image_results.json",M/"hifusion_pixel_results.json")):
    records = {}
    def rec(c,s,k):
        return records.setdefault(c,{}).setdefault(str(k),{}).setdefault(str(s),{})
    for x in read(images)["cells"]:
        rec(x["class"],x["seed"],x["k"])["F_auc"] = x["image_auroc"]
    for x in read(pixels)["cells"]:
        rec(x["class"],x["seed"],x["k"])["F_ap"] = x["bins_131072"]["pixel_ap"]
    for p in sorted(S.glob(mode+"_*.json")):
        source = read(p)
        for x in source["cells"]:
            d = rec(source["category"],x["seed"],x["k"])
            d["C_auc"] = x["image_auroc"]
            if mode=="mvtec":
                d["C_ap"] = x["pixel_ap"]
    if mode=="visa":
        for x in read(V/"hifusion_pixel_results.json")["cells"]:
            if x["arm"]=="HiCrop":
                rec(x["class"],x["seed"],x["k"])["C_ap"] = x["bins_131072"]["pixel_ap"]
    assert len(records)==(12 if mode=="visa" else 15)
    assert all(len(v)==4 and all(len(s)==3 and all(len(a)==4 for a in s.values()) for s in v.values()) for v in records.values())
    out[mode] = records
(HERE/"anchors.json").write_text(json.dumps({"fingerprints":paths,"records":out},indent=2)+"\n")
