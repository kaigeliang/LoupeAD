"""Summarize paired original-model timings and verify design and result hashes."""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
SHARED=("HiCrop","HiFusion")


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,data):
    p.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def tab(p,data):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def stats(values):
    values=np.asarray(values,dtype=float)
    assert values.size and np.isfinite(values).all()
    return dict(mean=float(values.mean()),median=float(np.median(values)),p95=float(np.quantile(values,.95)),
                minimum=float(values.min()),maximum=float(values.max()))


def aggregate(by,indices):
    result={}
    for arm in SHARED:
        blocks=[by[i+(arm,)] for i in indices]
        result[arm]={"build_s":stats([r["build_s"] for r in blocks]),
                     "query_ms":stats([1000*q["seconds"] for r in blocks for q in r["queries"]]),
                     "n_builds":len(blocks),"n_queries":sum(len(r["queries"]) for r in blocks),
                     "bank_tokens":blocks[0]["bank_tokens"],"bank_bytes":blocks[0]["bank_bytes"]}
        for field in ("bank_tokens","bank_bytes"):
            assert all(x[field]==blocks[0][field] for x in blocks)
    controls=[r for i in indices for r in zip(by[i+("HiCrop",)]["queries"],by[i+("HiFusion",)]["queries"])]
    assert all(c["image"]==f["image"] for c,f in controls)
    result["paired_query_saving_ms"]=stats([1000*(f["seconds"]-c["seconds"]) for c,f in controls])
    result["paired_build_saving_s"]=stats([by[i+("HiFusion",)]["build_s"]-by[i+("HiCrop",)]["build_s"] for i in indices])
    result["saving"]=dict()
    for field in ("build_s","query_ms"):
        result["saving"][field]={}
        for key in ("mean","median","p95"):
            c,f=[result[arm][field][key] for arm in SHARED]
            result["saving"][field][key]={"absolute":f-c,"percent_of_HiFusion":100*(f-c)/f}
    return result


def gpu_load(path, raw, blocks=None):
    samples={}
    all_pids=set()
    if blocks is None:
        intervals=[(raw["records"][0]["started_epoch"],raw["records"][-1]["ended_epoch"])]
    else:
        intervals=[(r["started_epoch"],r["ended_epoch"]) for r in blocks]
    for line in path.read_text().splitlines():
        r=line.split()
        if not r or line.startswith("#") or len(r)<7 or r[4] not in ("C","C+G"):
            continue
        # TAI telemetry timestamps are China Standard Time.
        t=datetime.fromisoformat(r[0][:4]+"-"+r[0][4:6]+"-"+r[0][6:]+"T"+r[1]+"+08:00").timestamp()
        if not any(start<=t<=end for start,end in intervals):
            continue
        own=int(r[3])==raw["pid"]
        if not own:
            all_pids.add(int(r[3]))
        bucket=samples.setdefault(t,{"benchmark":0,"other":0})
        if r[5].isdigit():
            bucket["benchmark" if own else "other"]+=int(r[5])
    return {"sample_seconds":len(samples),"other_pids":sorted(all_pids),
            "other_sm_pct":stats([v["other"] for v in samples.values()]),
            "benchmark_sm_pct":stats([v["benchmark"] for v in samples.values()])}


def main():
    raw=read(HERE/"timing_raw.json")
    smoke=read(HERE/"smoke.json")
    assert raw["status"]=="COMPLETE_SHARED_DEVICE" and smoke["status"]=="PASS"
    assert smoke["inputs"]==raw["inputs"] and smoke["gpu_uuid"]==raw["gpu_uuid"]
    x=raw["inputs"]
    manifest=HERE.parent/"related_baselines_20261117/course_runtime/course_manifest.json"
    assert x["manifest_sha256"]==sha(manifest)
    assert x["benchmark_sha256"]==sha(HERE/"benchmark.py") and x["protocol_sha256"]==sha(HERE/"PROTOCOL.md")
    m=read(manifest)
    order=raw["class_order"]
    assert order==np.random.default_rng(20261119).permutation(list(m["classes"])).tolist()
    assert len(order)==12
    assert raw["n_rounds"]==2 and raw["cpu_affinity"]==[32,33]
    by={}
    table=[]
    pairs=[]
    parity={"map":0.,"crop_map":0.,"image_score":0.}
    for index,b in enumerate(raw["records"]):
        r,cls,arm=b["round"],b["class"],b["arm"]
        assert (r,cls,arm) not in by and b["class_position"]==order.index(cls)+1
        assert r in (1,2) and arm in SHARED
        i=order.index(cls)
        desired=SHARED if (i+r)%2 else SHARED[::-1]
        assert desired[b["arm_position"]-1]==arm
        assert index==(r-1)*24+i*2+b["arm_position"]-1
        assert len(b["warmup_s"])==2 and len(b["parity"])==2 and len(b["queries"])==20
        cohort=m["classes"][cls]["seeds"]["0"]["4"]
        assert b["query_ids"]==[q["image"] for q in b["queries"]]==cohort["calibration"]
        assert b["reference_ids"]==cohort["references"]
        assert b["bank_tokens"]==({"crop":131072} if arm=="HiCrop" else {"crop":131072,"whole":32768})
        for c in b["parity"]:
            for k,v in c["max_abs_delta"].items():
                parity[k]=max(parity[k],v)
        by[r,cls,arm]=b
        sm=stats([1000*q["seconds"] for q in b["queries"]])
        table.append({"round":r,"class":cls,"arm":arm,"position":b["arm_position"],"build_s":b["build_s"],
                      "query_median_ms":sm["median"],"query_mean_ms":sm["mean"],"query_p95_ms":sm["p95"],
                      "peak_build_allocated_bytes":b["peak_build_allocated_bytes"],"peak_query_allocated_bytes":b["peak_query_allocated_bytes"]})
    assert len(by)==48 and max(parity.values())<=2e-5
    for r in (1,2):
        for cls in order:
            a=aggregate(by,[(r,cls)])
            pairs.append(dict(round=r,class_name=cls,
                              HiCrop_build_s=a["HiCrop"]["build_s"]["mean"],HiFusion_build_s=a["HiFusion"]["build_s"]["mean"],
                              build_saving_s=a["saving"]["build_s"]["mean"]["absolute"],
                              HiCrop_query_median_ms=a["HiCrop"]["query_ms"]["median"],HiFusion_query_median_ms=a["HiFusion"]["query_ms"]["median"],
                              median_saving_ms=a["saving"]["query_ms"]["median"]["absolute"],
                              paired_median_saving_ms=a["paired_query_saving_ms"]["median"]))
    final=aggregate(by,[(r,c) for r in (1,2) for c in order])
    perround={str(r):aggregate(by,[(r,c) for c in order]) for r in (1,2)}
    perclass={c:aggregate(by,[(r,c) for r in (1,2)]) for c in order}
    track=gpu_load(HERE/"pmon.log",raw)
    track_by_round_and_arm={str(r):{arm:gpu_load(HERE/"pmon.log",raw,[
        x for x in raw["records"] if x["round"]==r and x["arm"]==arm]) for arm in SHARED} for r in (1,2)}
    payload={"status":"COMPLETE_SHARED_DEVICE","summary":final,"rounds":perround,"classes":perclass,
             "monitoring":track,"monitoring_by_round_and_arm":track_by_round_and_arm}
    tab(HERE/"class_round_arms.csv",table)
    tab(HERE/"paired_class_round.csv",pairs)
    write(HERE/"summary.json",payload)
    files=("timing_raw.json","smoke.json","pmon.log","preflight_pmon.log","gpu_before.csv","gpu_after.csv","timing.log","PROTOCOL.md","benchmark.py","run_tai.sh","summary.json")
    write(HERE/"receipt.json",{"status":"COMPLETE_SHARED_DEVICE","host":raw["host"],"gpu_name":raw["gpu_name"],
                               "gpu_uuid":raw["gpu_uuid"],"inputs":x,"measured_query_counts":{a:final[a]["n_queries"] for a in SHARED},
                               "measured_build_counts":{a:final[a]["n_builds"] for a in SHARED},"map_parity_max_abs":parity,
                               "monitoring":track,"monitoring_by_round_and_arm":track_by_round_and_arm,
                               "files_sha256":{f:sha(HERE/f) for f in files},
                               "summarizer_sha256":sha(Path(__file__))})
    print(json.dumps({"summary":final,"monitoring":track,"rounds":perround},indent=2))


if __name__=="__main__":
    main()
