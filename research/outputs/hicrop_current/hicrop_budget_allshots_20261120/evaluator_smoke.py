"""One sealed class validates the evaluation path; no publication of preliminary effects."""
import importlib.util
from pathlib import Path

import cv2

import evaluate as e

ROOT=Path(__file__).resolve().parent


def main():
    ds,cat="mvtec","bottle"
    cv2.setNumThreads(1)
    spec,rgb,_,man=e.dataset(ds)
    dst=ROOT/"scores"/ds
    source=e.source_ds(ds)
    idx=dst/cat/"complete.json"
    rows=e.core.read(e.MV/"ground_truth.json")
    loader=importlib.util.spec_from_file_location("course_metrics",e.EVALUATOR)
    ev=importlib.util.module_from_spec(loader)
    loader.loader.exec_module(ev)
    seal={"classes":{cat:e.core.sha(idx)},"identity":e.stamp(ds,man,source)}
    e.WORLD=(ds,dst,source,spec,rgb,rows,seal,ev)
    original_save=e.core.save
    e.core.save=lambda p,o: original_save(ROOT/"eval_preflight_class.json",o)
    values=e.one_class(cat)
    e.core.save=original_save
    assert len(values)==36 and {r["tiny_count"] for r in values}=={2}
    e.core.save(ROOT/"eval_preflight_receipt.json",{"status":"PASS","dataset":ds,"class":cat,"cells":len(values),"tiny_count":2,
                "producer_class_sha256":e.core.sha(idx),"evaluator_sha256":e.core.sha(e.__file__),
                "smoke_sha256":e.core.sha(__file__)})
    print("EVALUATOR_SMOKE_PASS",flush=True)


if __name__=="__main__":
    main()
