"""Build verified LoupeAD numerical ledger and LaTeX tables from archived receipts."""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parent.parent
PAPER_REPO = REPORT_DIR.parents[1]
CV_ROOT = PAPER_REPO.parents[2]  # parent workspace root containing archived outputs/
OUTPUTS = CV_ROOT / "outputs"
BM20 = PAPER_REPO / "research" / "outputs" / "baseline_metrics_20261120"
P1P2 = PAPER_REPO / "research" / "outputs" / "course_p1p2"

CORE6 = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
EXT6 = ["macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4"]
VISA12 = CORE6 + EXT6
SHOTS = [1, 2, 4, 8]
SEEDS = [0, 1, 2]


def msd(vals: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(vals),
        "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
    }


def fmt(m: float | None, sd: float | None = None) -> str:
    if m is None:
        return "---"
    if sd is None:
        return f"{m:.2f}"
    return f"{m:.2f}$\\pm${sd:.2f}"


def aggregate_per_shot(rows: list[dict], cats: list[str] | None, metric_fn) -> dict[str, dict]:
    """Compute per-shot 3-seed mean ± sample SD (first macro over categories within each seed, then across seeds 0/1/2)."""
    out = {}
    shot_means = []
    for k in SHOTS:
        seed_vals = []
        for s in SEEDS:
            sub = [
                r for r in rows
                if int(r["k"]) == k and int(r["seed"]) == s
                and (cats is None or r["category"] in cats)
            ]
            assert sub, f"Empty slice k={k} seed={s} cats={cats}"
            seed_vals.append(statistics.mean(metric_fn(r) for r in sub))
        res = msd(seed_vals)
        out[str(k)] = res
        shot_means.append(res["mean"])
    out["mean"] = {"mean": statistics.mean(shot_means), "sd": 0.0}
    return out


def aggregate_summary_json(summary_group: dict, metrics: list[str]) -> dict[str, dict]:
    """Load pre-aggregated per-shot seed means/SDs from summary JSON blocks into ledger schema."""
    out = {}
    for m in metrics:
        m_dict = {}
        shot_means = []
        for k in SHOTS:
            rec = summary_group[str(k)][m]
            mean_val = float(rec["mean"]) * 100.0
            sd_val = float(rec.get("std_sample", 0.0)) * 100.0
            m_dict[str(k)] = {"mean": mean_val, "sd": sd_val}
            shot_means.append(mean_val)
        m_dict["mean"] = {"mean": statistics.mean(shot_means), "sd": 0.0}
        out[m] = m_dict
    return out


def main() -> None:
    # 1. Load Part 1: Template Difference (VisA 12 classes, 144 cells)
    tpl_json = json.loads((OUTPUTS / "related_baselines_20261117/course_runtime/template_course_results.json").read_text())
    tpl_rows = [
        {
            "category": c["class"],
            "k": c["k"],
            "seed": c["seed"],
            "image_auroc": c["image_auroc"] * 100.0,
            "pixel_auroc": c["pixels"]["pixel_auroc"] * 100.0,
            "pixel_ap": c["pixels"]["pixel_ap"] * 100.0,
            "aupro_030": c["pixels"]["aupro_030"] * 100.0,
            "q95_fpr": (c["fp"] / c["negatives"]) * 100.0,
            "q95_recall": (c["tp"] / c["positives"]) * 100.0,
        }
        for c in tpl_json["cells"]
    ]

    # 2. Load Part 2: Official AnomalyDINO (VisA 12 + MVTec 15)
    with (BM20 / "anomalydino/metrics/per_class_seed.csv").open() as f:
        ad_all = [r for r in csv.DictReader(f) if r["method"] == "anomalydino"]
    ad_visa = [
        {
            "category": r["category"],
            "k": int(r["k"]),
            "seed": int(r["seed"]),
            "image_auroc": float(r["image_auroc"]) * 100.0,
            "pixel_auroc": float(r["pixel_auroc"]) * 100.0,
            "pixel_ap": float(r["pixel_ap"]) * 100.0,
            "aupro_030": float(r["aupro_030"]) * 100.0,
        }
        for r in ad_all if r["dataset"] == "visa"
    ]
    ad_mvtec = [
        {
            "category": r["category"],
            "k": int(r["k"]),
            "seed": int(r["seed"]),
            "image_auroc": float(r["image_auroc"]) * 100.0,
            "pixel_auroc": float(r["pixel_auroc"]) * 100.0,
            "pixel_ap": float(r["pixel_ap"]) * 100.0,
            "aupro_030": float(r["aupro_030"]) * 100.0,
        }
        for r in ad_all if r["dataset"] == "mvtec"
    ]

    # 3. Load Part 3a: Pure HiCrop (DINOv2-S/14, same backbone as Part 2, 4-Window 1-NN)
    with (OUTPUTS / "hicrop_budget_allshots_20261120/class_seed_metrics.csv").open() as f:
        bgt_all = list(csv.DictReader(f))
    v2_crop_visa = [
        {
            "category": r["category"],
            "k": int(r["k"]),
            "seed": int(r["seed"]),
            "image_auroc": float(r["image_auroc"]) * 100.0,
            "pixel_auroc": float(r["pixel_auroc"]) * 100.0,
            "pixel_ap": float(r["pixel_ap"]) * 100.0,
            "aupro_030": float(r["aupro_030"]) * 100.0,
        }
        for r in bgt_all if r["dataset"] == "visa" and r["geometry"] == "crop" and r["rule"] == "nn"
    ]
    v2_crop_mvtec = [
        {
            "category": r["category"],
            "k": int(r["k"]),
            "seed": int(r["seed"]),
            "image_auroc": float(r["image_auroc"]) * 100.0,
            "pixel_auroc": float(r["pixel_auroc"]) * 100.0,
            "pixel_ap": float(r["pixel_ap"]) * 100.0,
            "aupro_030": float(r["aupro_030"]) * 100.0,
        }
        for r in bgt_all if r["dataset"] == "mvtec" and r["geometry"] == "crop" and r["rule"] == "nn"
    ]

    # 4. Load Part 3b: Pure HiCrop (DINOv3-B/16, Unit-Weight 4-Window 1-NN, NO CIELAB, NO fine-crop routing)
    v3_img_visa = []
    for sub in ["1-4", "2-8"]:
        with (OUTPUTS / f"hicrop_defect_rank_20261121/metrics/{sub}/per_class_seed.csv").open() as f:
            for r in csv.DictReader(f):
                if r["method"] == "original":
                    v3_img_visa.append({
                        "category": r["category"],
                        "k": int(r["k"]),
                        "seed": int(r["seed"]),
                        "image_auroc": float(r["image_auroc"]) * 100.0,
                        "q95_fpr": float(r["q95_fpr"]) * 100.0,
                        "q95_recall": float(r["q95_recall"]) * 100.0,
                    })

    v3_pix_visa_bilin, v3_pix_visa_rgb, v3_pix_visa_shift = [], [], []
    for sub in ["1-4", "2-8"]:
        with (OUTPUTS / f"hicrop_region_readout_20261121/metrics/{sub}/per_class_seed.csv").open() as f:
            for r in csv.DictReader(f):
                rec = {
                    "category": r["category"],
                    "k": int(r["k"]),
                    "seed": int(r["seed"]),
                    "pixel_auroc": float(r["pixel_auroc"]) * 100.0,
                    "pixel_ap": float(r["pixel_ap"]) * 100.0,
                    "aupro_030": float(r["aupro_030"]) * 100.0,
                }
                if r["method"] == "baseline":
                    v3_pix_visa_bilin.append(rec)
                elif r["method"] == "rgb":
                    v3_pix_visa_rgb.append(rec)
                elif r["method"] == "shifted_control":
                    v3_pix_visa_shift.append(rec)

    # MVTec DINOv3-B/16 unit-weight image (direct)
    v3_img_mvtec = []
    with (OUTPUTS / "hicrop_training_design_audit_20261121/metrics/mvtec/per_product_seed.csv").open() as f:
        for r in csv.DictReader(f):
            if r["method"] == "direct":
                v3_img_mvtec.append({
                    "category": r["category"],
                    "k": int(r["k"]),
                    "seed": int(r["seed"]),
                    "image_auroc": float(r["image_auroc"]) * 100.0,
                    "q95_fpr": float(r["q95_fpr"]) * 100.0,
                    "q95_recall": float(r["q95_recall"]) * 100.0,
                })

    # MVTec DINOv3-B/16 strictly single-backbone, mask-free pixel localization across K={1,2,4,8} x 3 seeds:
    # (a) Anchor check at K=1,4 from hicrop_readout_replay_20261120/metrics/maps_per_class_seed.csv (smooth_56 = Bilinear + sigma=4)
    v3_pix_mvtec_mf = {}
    with (OUTPUTS / "hicrop_readout_replay_20261120/metrics/maps_per_class_seed.csv").open() as f:
        mf_rows = [r for r in csv.DictReader(f) if r["dataset"] == "mvtec" and r["method"] == "smooth_56"]
    for k in [1, 4]:
        for m in ["pixel_auroc", "pixel_ap", "aupro_030"]:
            svals = []
            for s in SEEDS:
                sub = [r for r in mf_rows if int(r["k"]) == k and int(r["seed"]) == s]
                svals.append(statistics.mean(float(r[m]) for r in sub) * 100.0)
            v3_pix_mvtec_mf.setdefault(str(k), {})[m] = msd(svals)

    # (b) Complete 4-budget mask-free single-backbone MVTec replay (crop6_evaluate protocol, 15 classes x K={1,2,4,8} x seeds 0/1/2)
    p3b_mv_json = json.loads((OUTPUTS / "loupead_fill_20261129/mvtec_part3b_allshots.json").read_text())
    p3b_mv_bilin_rows = p3b_mv_json["per_class_seed_bilin"]
    p3b_mv_rgb_rows = p3b_mv_json["per_class_seed_rgb"]

    v3_img_mvtec_agg = aggregate_per_shot(v3_img_mvtec, None, lambda r: r["image_auroc"])
    p3b_img_bilin = aggregate_per_shot(p3b_mv_bilin_rows, None, lambda r: r["image_auroc"])
    mvtec_bilin_pauc = aggregate_per_shot(p3b_mv_bilin_rows, None, lambda r: r["pixel_auroc"])
    mvtec_bilin_pap = aggregate_per_shot(p3b_mv_bilin_rows, None, lambda r: r["pixel_ap"])
    mvtec_bilin_pro = aggregate_per_shot(p3b_mv_bilin_rows, None, lambda r: r["aupro_030"])
    mvtec_rgb_pauc = aggregate_per_shot(p3b_mv_rgb_rows, None, lambda r: r["pixel_auroc"])
    mvtec_rgb_pap = aggregate_per_shot(p3b_mv_rgb_rows, None, lambda r: r["pixel_ap"])
    mvtec_rgb_pro = aggregate_per_shot(p3b_mv_rgb_rows, None, lambda r: r["aupro_030"])

    # Parity assertions against archived anchors
    for k in SHOTS:
        assert abs(p3b_img_bilin[str(k)]["mean"] - v3_img_mvtec_agg[str(k)]["mean"]) <= 0.10, (k, p3b_img_bilin[str(k)], v3_img_mvtec_agg[str(k)])
    for k in [1, 4]:
        assert abs(mvtec_bilin_pauc[str(k)]["mean"] - v3_pix_mvtec_mf[str(k)]["pixel_auroc"]["mean"]) <= 0.15
        assert abs(mvtec_bilin_pro[str(k)]["mean"] - v3_pix_mvtec_mf[str(k)]["aupro_030"]["mean"]) <= 0.15
    for k, ref_b, ref_r in [(1, 67.70, 68.75), (2, 68.61, 69.68), (4, 71.14, 72.30), (8, 71.87, 73.05)]:
        assert abs(mvtec_bilin_pap[str(k)]["mean"] - ref_b) <= 0.15
        assert abs(mvtec_rgb_pap[str(k)]["mean"] - ref_r) <= 0.15

    # Also load GATE-AD on VisA (Core6 & All12) for reference
    with (BM20 / "gate/metrics/per_class_seed.csv").open() as f:
        gate_visa = [
            {
                "category": r["category"],
                "k": int(r["k"]),
                "seed": int(r["seed"]),
                "image_auroc": float(r["image_auroc"]) * 100.0,
                "pixel_auroc": float(r["pixel_auroc"]) * 100.0,
                "pixel_ap": float(r["pixel_ap"]) * 100.0,
                "aupro_030": float(r["aupro_030"]) * 100.0,
            }
            for r in csv.DictReader(f)
            if r["method"] == "gate"
        ]

    def pack(rows_i, rows_p, cats):
        res = {}
        for m in ["image_auroc"]:
            res[m] = aggregate_per_shot(rows_i, cats, lambda r, m=m: r[m])
        if "q95_fpr" in rows_i[0]:
            res["q95_fpr"] = aggregate_per_shot(rows_i, cats, lambda r: r["q95_fpr"])
            res["q95_recall"] = aggregate_per_shot(rows_i, cats, lambda r: r["q95_recall"])
        for m in ["pixel_auroc", "pixel_ap", "aupro_030"]:
            res[m] = aggregate_per_shot(rows_p, cats, lambda r, m=m: r[m])
        return res

    mvtec_v3b_bilin = {
        "image_auroc": p3b_img_bilin,
        "q95_fpr": aggregate_per_shot(p3b_mv_bilin_rows, None, lambda r: r["q95_fpr"]),
        "q95_recall": aggregate_per_shot(p3b_mv_bilin_rows, None, lambda r: r["q95_recall"]),
        "pixel_auroc": mvtec_bilin_pauc,
        "pixel_ap": mvtec_bilin_pap,
        "aupro_030": mvtec_bilin_pro,
    }
    mvtec_v3b_rgb = {
        "image_auroc": p3b_img_bilin,
        "q95_fpr": mvtec_v3b_bilin["q95_fpr"],
        "q95_recall": mvtec_v3b_bilin["q95_recall"],
        "pixel_auroc": mvtec_rgb_pauc,
        "pixel_ap": mvtec_rgb_pap,
        "aupro_030": mvtec_rgb_pro,
    }

    # 6b. Load 7 archived same-draw 3-seed baseline groups (VisA-12, MVTec-15, and AnomalyDINO q95)
    # (1) VisA-12 HiAD + PatchCore
    hiad_visa12 = {}
    with (OUTPUTS / "related_baselines_20261117/course_runtime/hiad_vs_hifusion_no_extra_fit_shots.csv").open() as f:
        hiad_rows = list(csv.DictReader(f))
    for src_m, dst_m in [
        ("image_auroc", "image_auroc"),
        ("pixel_auroc", "pixel_auroc"),
        ("pixel_ap", "pixel_ap"),
        ("aupro_030", "aupro_030"),
        ("fpr", "q95_fpr"),
        ("recall", "q95_recall"),
    ]:
        sub = {int(r["k"]): r for r in hiad_rows if r["metric"] == src_m}
        m_dict = {
            str(k): {
                "mean": float(sub[k]["HiAD_original_pct"]),
                "sd": float(sub[k]["HiAD_original_pct_seed_sd"]),
            }
            for k in SHOTS
        }
        m_dict["mean"] = {"mean": statistics.mean(m_dict[str(k)]["mean"] for k in SHOTS), "sd": 0.0}
        hiad_visa12[dst_m] = m_dict

    # (2) VisA-12 D&C + PatchCore
    dac_json = json.loads((OUTPUTS / "related_baselines_20261117/course_runtime/dac_course_results.json").read_text())
    dac_raw = aggregate_summary_json(
        dac_json["summary"]["visa12"],
        ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_030", "fpr", "recall"],
    )
    dac_visa12 = {
        "image_auroc": dac_raw["image_auroc"],
        "pixel_auroc": dac_raw["pixel_auroc"],
        "pixel_ap": dac_raw["pixel_ap"],
        "aupro_030": dac_raw["aupro_030"],
        "q95_fpr": dac_raw["fpr"],
        "q95_recall": dac_raw["recall"],
    }

    # (3) VisA-12 DictAS
    dictas_visa12 = {}
    dictas_shots = {
        k: json.loads((OUTPUTS / f"strong_baselines_20261118/dictas/k{k}_results.json").read_text())["summary"]
        for k in SHOTS
    }
    for src_m, dst_m in [
        ("image_auroc_author_transductive", "image_auroc"),
        ("pixel_auroc", "pixel_auroc"),
        ("pixel_ap", "pixel_ap"),
        ("aupro_030", "aupro_030"),
    ]:
        m_dict = {
            str(k): {
                "mean": float(dictas_shots[k][src_m]["mean"]) * 100.0,
                "sd": float(dictas_shots[k][src_m].get("std_sample", 0.0)) * 100.0,
            }
            for k in SHOTS
        }
        m_dict["mean"] = {"mean": statistics.mean(m_dict[str(k)]["mean"] for k in SHOTS), "sd": 0.0}
        dictas_visa12[dst_m] = m_dict

    # (4) VisA-12 SubspaceAD (1.1B DINOv2-G)
    sub_json = json.loads((OUTPUTS / "related_baselines_20261117/course_runtime/subspace_tai_results.json").read_text())
    sub_raw = aggregate_summary_json(
        sub_json["summary"]["visa12"],
        ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_030", "fpr", "recall"],
    )
    sub_visa12 = {
        "image_auroc": sub_raw["image_auroc"],
        "pixel_auroc": sub_raw["pixel_auroc"],
        "pixel_ap": sub_raw["pixel_ap"],
        "aupro_030": sub_raw["aupro_030"],
        "q95_fpr": sub_raw["fpr"],
        "q95_recall": sub_raw["recall"],
    }

    # (5) MVTec AD-15 Template Difference & (6) MVTec AD-15 WinCLIP+
    tpl_mvtec_json = json.loads((OUTPUTS / "mvtec_course_20261118/template_results.json").read_text())
    tpl_mvtec_raw = aggregate_summary_json(
        tpl_mvtec_json["summary"]["mvtec15"],
        ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_030", "fpr", "recall"],
    )
    tpl_mvtec15 = {
        "image_auroc": tpl_mvtec_raw["image_auroc"],
        "pixel_auroc": tpl_mvtec_raw["pixel_auroc"],
        "pixel_ap": tpl_mvtec_raw["pixel_ap"],
        "aupro_030": tpl_mvtec_raw["aupro_030"],
        "q95_fpr": tpl_mvtec_raw["fpr"],
        "q95_recall": tpl_mvtec_raw["recall"],
    }

    win_mvtec_json = json.loads((OUTPUTS / "mvtec_course_20261118/winclip_native_results.json").read_text())
    win_mvtec_raw = aggregate_summary_json(
        win_mvtec_json["summary"]["mvtec15"],
        ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_030", "fpr", "recall"],
    )
    win_mvtec15 = {
        "image_auroc": win_mvtec_raw["image_auroc"],
        "pixel_auroc": win_mvtec_raw["pixel_auroc"],
        "pixel_ap": win_mvtec_raw["pixel_ap"],
        "aupro_030": win_mvtec_raw["aupro_030"],
        "q95_fpr": win_mvtec_raw["fpr"],
        "q95_recall": win_mvtec_raw["recall"],
    }

    # (8) MVTec AD-15 SubspaceAD (1.1B DINOv2-G): 3-seed pixel metrics from whole_mvtec/per_seed.csv + archived 3-seed I-AUROC
    sub_mvtec_pix = {m: {} for m in ["pixel_auroc", "pixel_ap", "aupro_030"]}
    with (OUTPUTS / "hicrop_global_local_20261120/metrics/whole_mvtec/per_seed.csv").open() as f:
        wm_rows = list(csv.DictReader(f))
    for m in ["pixel_auroc", "pixel_ap", "aupro_030"]:
        shot_means = []
        for k in SHOTS:
            svals = [float(r[m]) * 100.0 for r in wm_rows if int(r["k"]) == k]
            res = msd(svals)
            sub_mvtec_pix[m][str(k)] = res
            shot_means.append(res["mean"])
        sub_mvtec_pix[m]["mean"] = {"mean": statistics.mean(shot_means), "sd": 0.0}
    assert abs(round(sub_mvtec_pix["pixel_ap"]["4"]["mean"], 2) - 61.68) < 1e-6, sub_mvtec_pix["pixel_ap"]["4"]
    assert abs(round(sub_mvtec_pix["pixel_ap"]["mean"]["mean"], 2) - 60.41) < 1e-6, sub_mvtec_pix["pixel_ap"]["mean"]
    sub_mvtec15 = {
        "image_auroc": {
            "1": {"mean": 95.87, "sd": 1.08},
            "2": {"mean": 96.94, "sd": 1.73},
            "4": {"mean": 97.96, "sd": 0.12},
            "8": {"mean": 98.10, "sd": 0.09},
            "mean": {"mean": statistics.mean([95.87, 96.94, 97.96, 98.10]), "sd": 0.0},
        },
        **sub_mvtec_pix,
    }

    # (9) VisA-12 FoundAD draw-0 (official FoundAD, shared draw 0 across K=1,2,4,8)
    fa_124 = json.loads((OUTPUTS / "strong_baselines_20261118/foundad/course_eval_seed0_k124_v1/results.json").read_text())["summary"]["visa12"]
    fa_8 = json.loads((OUTPUTS / "strong_baselines_20261118/foundad/course_eval_seed0_k8_v1/results.json").read_text())["summary"]["visa12"]
    foundad_draw0_visa12 = {}
    for src_m, dst_m in [
        ("image_auroc", "image_auroc"),
        ("pixel_auroc", "pixel_auroc"),
        ("pixel_ap", "pixel_ap"),
        ("aupro_030", "aupro_030"),
        ("fpr", "q95_fpr"),
        ("recall", "q95_recall"),
    ]:
        m_dict = {}
        shot_means = []
        for k in SHOTS:
            rec = fa_124[str(k)] if k != 8 else fa_8["8"]
            v = float(rec[src_m]) * 100.0
            m_dict[str(k)] = {"mean": v, "sd": 0.0}
            shot_means.append(v)
        m_dict["mean"] = {"mean": statistics.mean(shot_means), "sd": 0.0}
        foundad_draw0_visa12[dst_m] = m_dict

    ledger = {
        "visa_core6": {
            "template": pack(tpl_rows, tpl_rows, CORE6),
            "anomalydino": pack(ad_visa, ad_visa, CORE6),
            "gatead": pack(gate_visa, gate_visa, CORE6),
            "pure_v2s": pack(v2_crop_visa, v2_crop_visa, CORE6),
            "pure_v3b_bilin": pack(v3_img_visa, v3_pix_visa_bilin, CORE6),
            "pure_v3b_rgb": pack(v3_img_visa, v3_pix_visa_rgb, CORE6),
            "pure_v3b_shift": pack(v3_img_visa, v3_pix_visa_shift, CORE6),
        },
        "visa12": {
            "template": pack(tpl_rows, tpl_rows, VISA12),
            "hiad_patchcore": hiad_visa12,
            "dac_patchcore": dac_visa12,
            "dictas": dictas_visa12,
            "anomalydino": pack(ad_visa, ad_visa, VISA12),
            "subspacead": sub_visa12,
            "foundad_draw0": foundad_draw0_visa12,
            "gatead": pack(gate_visa, gate_visa, VISA12),
            "pure_v2s": pack(v2_crop_visa, v2_crop_visa, VISA12),
            "pure_v3b_bilin": pack(v3_img_visa, v3_pix_visa_bilin, VISA12),
            "pure_v3b_rgb": pack(v3_img_visa, v3_pix_visa_rgb, VISA12),
            "pure_v3b_shift": pack(v3_img_visa, v3_pix_visa_shift, VISA12),
        },
        "mvtec15": {
            "template": tpl_mvtec15,
            "winclip": win_mvtec15,
            "anomalydino": pack(ad_mvtec, ad_mvtec, None),
            "subspacead": sub_mvtec15,
            "pure_v2s": pack(v2_crop_mvtec, v2_crop_mvtec, None),
            "pure_v3b_bilin": mvtec_v3b_bilin,
            "pure_v3b_rgb": mvtec_v3b_rgb,
            "pure_v3b_mf_k14": v3_pix_mvtec_mf,
        },
    }

    # (7) Attach AnomalyDINO q95 calibration after asserting I-AUROC parity
    with (OUTPUTS / "related_baselines_20261117/baseline_metrics_latest.csv").open() as f:
        bml_ad = [r for r in csv.DictReader(f) if r["method"] == "AnomalyDINO / course-adapted"]
    for bml_grp, ledger_grp in [("course6", "visa_core6"), ("visa12", "visa12")]:
        for k in SHOTS:
            row_i = next(r for r in bml_ad if r["group"] == bml_grp and int(r["k"]) == k and r["metric"] == "image_auroc")
            bml_iauc = float(row_i["mean"]) * 100.0
            led_iauc = ledger[ledger_grp]["anomalydino"]["image_auroc"][str(k)]["mean"]
            assert abs(bml_iauc - led_iauc) < 1e-4, f"AnomalyDINO parity mismatch {ledger_grp} k={k}: {bml_iauc} vs {led_iauc}"
        for src_m, dst_m in [("fpr", "q95_fpr"), ("recall", "q95_recall")]:
            sub = {int(r["k"]): r for r in bml_ad if r["group"] == bml_grp and r["metric"] == src_m}
            m_dict = {
                str(k): {
                    "mean": float(sub[k]["mean"]) * 100.0,
                    "sd": float(sub[k]["std_sample"]) * 100.0,
                }
                for k in SHOTS
            }
            m_dict["mean"] = {"mean": statistics.mean(m_dict[str(k)]["mean"] for k in SHOTS), "sd": 0.0}
            ledger[ledger_grp]["anomalydino"][dst_m] = m_dict

    # (10) Attach LoupeAD v2-S q95_fpr & q95_recall across visa_core6 / visa12 after exact I-AUROC and FPR parity checks
    fb_sum = json.loads((OUTPUTS / "hicrop_full_bank_20261119/summary.json").read_text())
    v2s_q95_json = json.loads((OUTPUTS / "loupead_fill_20261129/v2s_visa_q95.json").read_text())
    v2s_q95_rows = v2s_q95_json["per_class_seed"]
    for src_grp, dst_grp, cats in [("course6", "visa_core6", CORE6), ("visa", "visa12", VISA12), ("mvtec", "mvtec15", None)]:
        m_dict = {}
        shot_means = []
        for k in SHOTS:
            fb_i = float(fb_sum[src_grp][str(k)]["image_auroc"]["mean"])
            led_i = ledger[dst_grp]["pure_v2s"]["image_auroc"][str(k)]["mean"]
            assert abs(fb_i - led_i) < 1e-2, f"v2-S parity mismatch {dst_grp} k={k}: {fb_i} vs {led_i}"
            frec = fb_sum[src_grp][str(k)]["fpr"]
            mv = float(frec["mean"])
            m_dict[str(k)] = {"mean": mv, "sd": float(frec["sd"])}
            shot_means.append(mv)
        m_dict["mean"] = {"mean": statistics.mean(shot_means), "sd": 0.0}
        ledger[dst_grp]["pure_v2s"]["q95_fpr"] = m_dict

        if dst_grp in ("visa_core6", "visa12"):
            v2s_i_check = aggregate_per_shot(v2s_q95_rows, cats, lambda r: r["image_auroc"])
            v2s_fpr_check = aggregate_per_shot(v2s_q95_rows, cats, lambda r: r["q95_fpr"])
            for k in SHOTS:
                assert abs(v2s_i_check[str(k)]["mean"] - ledger[dst_grp]["pure_v2s"]["image_auroc"][str(k)]["mean"]) < 0.05
                assert abs(v2s_fpr_check[str(k)]["mean"] - ledger[dst_grp]["pure_v2s"]["q95_fpr"][str(k)]["mean"]) < 0.05
            ledger[dst_grp]["pure_v2s"]["q95_recall"] = aggregate_per_shot(v2s_q95_rows, cats, lambda r: r["q95_recall"])

    # (11) Store MVTec Whole-840 defect-area coverage bins (with Tiny 72.23 parity assertion)
    w840_bins = json.loads((OUTPUTS / "loupead_fill_20261129/mvtec_w840_bins.json").read_text())["summary"]
    assert abs(w840_bins["tiny"]["w840"] - 72.23) < 0.02, w840_bins["tiny"]
    ledger["mvtec_w840_bins"] = w840_bins

    # (12) Store Table 4 aligned controls & Whole-512 DINOv3-B/16 (K={1,4} x seeds 0/1/2)
    t4_ctrl = json.loads((OUTPUTS / "loupead_fill_20261129/table4_controls.json").read_text())
    w512_k14 = json.loads((OUTPUTS / "loupead_fill_20261129/whole512_v3b_k14.json").read_text())
    assert abs(t4_ctrl["mvtec15"]["bilin"]["pixel_ap"]["mean_1_4"] - 0.5 * (mvtec_bilin_pap["1"]["mean"] + mvtec_bilin_pap["4"]["mean"])) < 0.03
    assert abs(t4_ctrl["mvtec15"]["rgb"]["pixel_ap"]["mean_1_4"] - 0.5 * (mvtec_rgb_pap["1"]["mean"] + mvtec_rgb_pap["4"]["mean"])) < 0.03
    ledger["table4_controls"] = {ds: t4_ctrl[ds] for ds in ("visa12", "mvtec15")}
    ledger["whole512_v3b_k14"] = {ds: w512_k14[ds] for ds in ("visa12", "mvtec15")}

    # Per-category VisA 4-shot (3-seed mean)
    per_cat = {}
    for c in VISA12:
        def cmean(rows, m):
            sub = [r[m] for r in rows if r["category"] == c and int(r["k"]) == 4]
            return statistics.mean(sub)
        per_cat[c] = {
            "tpl_i": cmean(tpl_rows, "image_auroc"),
            "tpl_pau": cmean(tpl_rows, "pixel_auroc"),
            "ad_i": cmean(ad_visa, "image_auroc"),
            "ad_pau": cmean(ad_visa, "pixel_auroc"),
            "ad_pap": cmean(ad_visa, "pixel_ap"),
            "ad_pro": cmean(ad_visa, "aupro_030"),
            "v2_i": cmean(v2_crop_visa, "image_auroc"),
            "v2_pau": cmean(v2_crop_visa, "pixel_auroc"),
            "v2_pap": cmean(v2_crop_visa, "pixel_ap"),
            "v2_pro": cmean(v2_crop_visa, "aupro_030"),
            "v3_i": cmean(v3_img_visa, "image_auroc"),
            "v3_pau": cmean(v3_pix_visa_rgb, "pixel_auroc"),
            "v3_pap": cmean(v3_pix_visa_rgb, "pixel_ap"),
            "v3_pro": cmean(v3_pix_visa_rgb, "aupro_030"),
        }
    ledger["visa_per_cat_k4"] = per_cat

    # A6000 Benchmarks (course_p1p2)
    eff = {}
    for key, fname, cfg_match in [
        ("template_noalign", "benchmark_template_noalign_common448.json", "template_noalign_common448"),
        ("template_ecc", "benchmark_template_common448.json", "template_common448"),
        ("conv_ae", "benchmark_ae_common448.json", "ae_common448"),
        ("ad_common448_k4", "benchmark_ad_common448.json", "ad_common448_k4_s17"),
        ("ad_native448_k4", "benchmark_ad_native_ad448.json", "ad_native_ad448_k4_s17"),
    ]:
        d = json.loads((P1P2 / "benchmarks" / fname).read_text())
        rs = [r for r in d["results"] if r["configuration"] == cfg_match]
        eff[key] = {
            "mean_ms": statistics.mean(r["summary"]["mean_e2e_ms"] for r in rs),
            "med_ms": statistics.mean(r["summary"]["median_e2e_ms"] for r in rs),
            "p95_ms": statistics.mean(r["summary"]["p95_e2e_ms"] for r in rs),
            "peak_gpu_mib": max(r["summary"]["gpu_peak_allocated_bytes"] for r in rs) / (1024 * 1024),
            "build_s": statistics.mean(r.get("bank_build_seconds", 0.0) for r in rs),
        }
    ledger["efficiency_a6000"] = eff

    # Part 1 frozen 6-class course audit (seeds 17/29/43, 448^2)
    p1_sum = json.loads((P1P2 / "summary.json").read_text())
    ledger["part1_frozen_6cls"] = {
        k: {
            "image_auroc": p1_sum[k]["image_auroc"] * 100.0,
            "pixel_auroc": p1_sum[k]["pixel_auroc"] * 100.0,
            "pixel_ap": p1_sum[k]["pixel_ap"] * 100.0,
            "aupro_030": p1_sum[k]["aupro_030"] * 100.0,
            "q95_fpr": p1_sum[k]["fpr"] * 100.0,
            "q95_recall": p1_sum[k]["recall"] * 100.0,
        }
        for k in ["template_noalign_common448", "template_common448", "ae_common448"]
    }

    # Part 3a LoupeAD v2-S paired A6000 timing
    tr = json.loads((OUTPUTS / "hicrop_paired_timing_20261119/timing_raw.json").read_text())
    hrecs = [r for r in tr["records"] if r["arm"] == "HiCrop"]
    hq_ms = [q["seconds"] * 1000.0 for r in hrecs for q in r["queries"]]
    ledger["efficiency_a6000"]["loupead_v2s_k4"] = {
        "build_mean_s": statistics.mean(r["build_s"] for r in hrecs),
        "build_med_s": statistics.median(r["build_s"] for r in hrecs),
        "mean_ms": statistics.mean(hq_ms),
        "p50_ms": statistics.median(hq_ms),
        "peak_query_mib": max(r["peak_query_allocated_bytes"] for r in hrecs) / (1024 * 1024),
        "peak_build_mib": max(r["peak_build_allocated_bytes"] for r in hrecs) / (1024 * 1024),
    }

    # Part 3b LoupeAD v3-B direct RTX A6000 timing & peak VRAM
    v3b_bench = json.loads((OUTPUTS / "loupead_fill_20261129/loupead_v3b_a6000_bench.json").read_text())
    ledger["efficiency_a6000"]["loupead_v3b_k4"] = {k: v for k, v in v3b_bench.items() if k != "per_cat"}

    out_json = REPORT_DIR / "scripts" / "loupead_ledger.json"
    out_json.write_text(json.dumps(ledger, indent=2))
    print(f"Wrote {out_json}")

    # --- Generate LaTeX Table: tables/table_per_category_visa.tex ---
    lines = [
        r"\setlength{\tabcolsep}{3.0pt}\renewcommand{\arraystretch}{0.92}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrrrr@{}}\toprule",
        r"& \multicolumn{2}{c}{Part~1: Template} & \multicolumn{3}{c}{Part~2: AnomalyDINO} & \multicolumn{3}{c}{Part~3a: LoupeAD (v2-S)} & \multicolumn{4}{c}{\cellcolor{oursrow}\textbf{Part~3b: LoupeAD (v3-B, Ours)}}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-13}",
        r"Category & I-AUC & P-AUC & I-AUC & P-AUC & P-AP & I-AUC & P-AUC & P-AP & \cellcolor{oursrow}I-AUC & \cellcolor{oursrow}P-AUC & \cellcolor{oursrow}P-AP & \cellcolor{oursrow}PRO@.30\\\midrule",
        r"\multicolumn{13}{@{}l}{\itshape Core 6 Course Categories (VisA official 1cls, 4-shot, 3-seed mean)}\\",
    ]
    def _b1(val: float, max_val: float, cell_prefix: str = "") -> str:
        s = f"{val:.1f}"
        if round(val, 1) >= round(max_val, 1):
            return f"{cell_prefix}\\textbf{{{s}}}"
        return f"{cell_prefix}{s}"

    def row_str(c: str) -> str:
        x = per_cat[c]
        cname = c.replace("_", r"\_")
        max_i = max(x["tpl_i"], x["ad_i"], x["v2_i"], x["v3_i"])
        max_pau = max(x["tpl_pau"], x["ad_pau"], x["v2_pau"], x["v3_pau"])
        max_pap = max(x["ad_pap"], x["v2_pap"], x["v3_pap"])
        return (
            f"\\texttt{{{cname}}} & {_b1(x['tpl_i'], max_i)} & {_b1(x['tpl_pau'], max_pau)} & "
            f"{_b1(x['ad_i'], max_i)} & {_b1(x['ad_pau'], max_pau)} & {_b1(x['ad_pap'], max_pap)} & "
            f"{_b1(x['v2_i'], max_i)} & {_b1(x['v2_pau'], max_pau)} & {_b1(x['v2_pap'], max_pap)} & "
            f"{_b1(x['v3_i'], max_i, chr(92) + 'cellcolor{oursrow}')} & "
            f"{_b1(x['v3_pau'], max_pau, chr(92) + 'cellcolor{oursrow}')} & "
            f"{_b1(x['v3_pap'], max_pap, chr(92) + 'cellcolor{oursrow}')} & "
            f"\\cellcolor{{oursrow}}{x['v3_pro']:.1f}\\\\"
        )
    for c in CORE6:
        lines.append(row_str(c))
    # Core-6 mean row
    c6 = ledger["visa_core6"]
    lines.append(
        f"\\rowcolor{{ourslight}}\\textbf{{Core-6 Mean}} & {c6['template']['image_auroc']['4']['mean']:.2f} & {c6['template']['pixel_auroc']['4']['mean']:.2f} & "
        f"{c6['anomalydino']['image_auroc']['4']['mean']:.2f} & {c6['anomalydino']['pixel_auroc']['4']['mean']:.2f} & {c6['anomalydino']['pixel_ap']['4']['mean']:.2f} & "
        f"{c6['pure_v2s']['image_auroc']['4']['mean']:.2f} & {c6['pure_v2s']['pixel_auroc']['4']['mean']:.2f} & {c6['pure_v2s']['pixel_ap']['4']['mean']:.2f} & "
        f"\\textbf{{{c6['pure_v3b_rgb']['image_auroc']['4']['mean']:.2f}}} & \\textbf{{{c6['pure_v3b_rgb']['pixel_auroc']['4']['mean']:.2f}}} & "
        f"\\textbf{{{c6['pure_v3b_rgb']['pixel_ap']['4']['mean']:.2f}}} & \\textbf{{{c6['pure_v3b_rgb']['aupro_030']['4']['mean']:.2f}}}\\\\\\midrule"
    )
    lines.append(r"\multicolumn{13}{@{}l}{\itshape Extended 6 VisA Categories (4-shot, 3-seed mean)}\\")
    for c in EXT6:
        lines.append(row_str(c))
    a12 = ledger["visa12"]
    lines.append(
        f"\\rowcolor{{oursrow}}\\textbf{{All-12 Mean}} & {a12['template']['image_auroc']['4']['mean']:.2f} & {a12['template']['pixel_auroc']['4']['mean']:.2f} & "
        f"{a12['anomalydino']['image_auroc']['4']['mean']:.2f} & {a12['anomalydino']['pixel_auroc']['4']['mean']:.2f} & {a12['anomalydino']['pixel_ap']['4']['mean']:.2f} & "
        f"{a12['pure_v2s']['image_auroc']['4']['mean']:.2f} & {a12['pure_v2s']['pixel_auroc']['4']['mean']:.2f} & {a12['pure_v2s']['pixel_ap']['4']['mean']:.2f} & "
        f"\\textbf{{{a12['pure_v3b_rgb']['image_auroc']['4']['mean']:.2f}}} & \\textbf{{{a12['pure_v3b_rgb']['pixel_auroc']['4']['mean']:.2f}}} & "
        f"\\textbf{{{a12['pure_v3b_rgb']['pixel_ap']['4']['mean']:.2f}}} & \\textbf{{{a12['pure_v3b_rgb']['aupro_030']['4']['mean']:.2f}}}\\\\\\bottomrule"
    )
    lines.append(r"\end{tabular*}")
    (REPORT_DIR / "tables" / "table_per_category_visa.tex").write_text("\n".join(lines) + "\n")

    # --- Generate Appendix Complete All-Shot Mean ± SD Table: tables/table_appendix_allshots.tex ---
    def make_allshot_block(title: str, label: str, data: dict, methods_img: list[tuple[str, str]], methods_pix: list[tuple[str, str]], footnote: str | None = None) -> str:
        bl = [
            r"\begin{table}[!ht]",
            r"\centering\scriptsize\setlength{\tabcolsep}{3.4pt}\renewcommand{\arraystretch}{0.95}",
            f"\\caption{{\\textbf{{{title}}} (\\%, 3-seed mean $\\pm$ sample SD over seeds 0/1/2 under identical reference draws).}}",
            f"\\label{{{label}}}",
            r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrr@{}}\toprule",
            r"Metric & Method & 1-shot & 2-shot & 4-shot & 8-shot\\\midrule",
        ]
        for mi, (mkey, mlabel) in enumerate([
            ("image_auroc", "Image AUROC"),
            ("pixel_auroc", "Pixel AUROC"),
            ("pixel_ap", "Pixel AP"),
            ("aupro_030", "AUPRO@0.30"),
        ]):
            rows_spec = methods_img if mkey == "image_auroc" else methods_pix
            for idx, (kname, dlabel) in enumerate(rows_spec):
                d = data[kname][mkey]
                prefix = mlabel if idx == 0 else ""
                row_hl = r"\rowcolor{oursrow}" if (
                    kname == "pure_v3b_rgb"
                    or (mkey == "image_auroc" and kname == "pure_v3b_bilin")
                ) else ""
                cells = " & ".join(fmt(d[str(k)]["mean"], d[str(k)]["sd"]) for k in SHOTS)
                bl.append(f"{row_hl}{prefix} & {dlabel} & {cells}\\\\")
            if mi < 3:
                bl.append(r"\midrule")
        bl.append(r"\bottomrule\end{tabular*}")
        if footnote:
            bl.append(r"\vspace{1pt}{\scriptsize " + footnote + "}")
        bl.append(r"\end{table}")
        return "\n".join(bl)

    visa_img_methods = [
        ("template", "Template Difference (Part~1)"),
        ("anomalydino", "AnomalyDINO (Part~2, DINOv2-S/14, agnostic)"),
        ("gatead", "GATE-AD (trained DINOv3-B/16)"),
        ("pure_v2s", "LoupeAD (Part~3a, DINOv2-S/14, agnostic)"),
        ("pure_v3b_bilin", r"\textbf{LoupeAD (Part~3b, DINOv3-B/16, unchanged by pixel filtering)}"),
    ]
    visa_pix_methods = [
        ("template", "Template Difference (Part~1)"),
        ("anomalydino", "AnomalyDINO (Part~2, DINOv2-S/14, agnostic)"),
        ("gatead", "GATE-AD (trained DINOv3-B/16)"),
        ("pure_v2s", "LoupeAD (Part~3a, DINOv2-S/14, agnostic)"),
        ("pure_v3b_bilin", r"LoupeAD (Part~3b, DINOv3-B/16, Bilin.+$\sigma{=}4$)"),
        ("pure_v3b_rgb", r"\textbf{LoupeAD (Part~3b, DINOv3-B/16 + RGB-Guided)}"),
    ]
    mvtec_img_methods = [
        ("anomalydino", "AnomalyDINO (Part~2, DINOv2-S/14, agnostic)"),
        ("pure_v2s", "LoupeAD (Part~3a, DINOv2-S/14, agnostic)"),
        ("pure_v3b_bilin", r"\textbf{LoupeAD (Part~3b, DINOv3-B/16, mask-free, unchanged by pixel filtering)}"),
    ]
    mvtec_pix_methods = [
        ("anomalydino", "AnomalyDINO (Part~2, DINOv2-S/14, agnostic)"),
        ("pure_v2s", "LoupeAD (Part~3a, DINOv2-S/14, agnostic)"),
        ("pure_v3b_bilin", r"LoupeAD (Part~3b, DINOv3-B/16, mask-free Bilin.+$\sigma{=}4$)"),
        ("pure_v3b_rgb", r"\textbf{LoupeAD (Part~3b, DINOv3-B/16, mask-free + RGB-Guided)}"),
    ]
    mvtec_fn = (
        r"Strictly single-backbone, mask-free DINOv3-B/16 (zero SubspaceAD fusion) across all $K{\in}\{1,2,4,8\}\times3$ shared seeds (0/1/2)."
    )
    app_tex = "\n\n".join([
        make_allshot_block("Complete all-shot results on VisA Core-6 course categories", "tab:app:c6", ledger["visa_core6"], visa_img_methods, visa_pix_methods),
        make_allshot_block("Complete all-shot results on VisA All-12 categories", "tab:app:v12", ledger["visa12"], visa_img_methods, visa_pix_methods),
        make_allshot_block("Complete all-shot results on MVTec AD (15 categories)", "tab:app:mv15", ledger["mvtec15"], mvtec_img_methods, mvtec_pix_methods, footnote=mvtec_fn),
    ])
    (REPORT_DIR / "tables" / "table_appendix_allshots.tex").write_text(app_tex + "\n")

    # Print summary verification
    for grp in ["visa_core6", "visa12", "mvtec15"]:
        print(f"\n=== SUMMARY {grp} (4-shot mean across K=1/2/4/8) ===")
        for kname, d in ledger[grp].items():
            if not isinstance(d, dict) or "image_auroc" not in d:
                continue
            print(
                f"  {kname:15s}: I-AUC={fmt(d['image_auroc']['mean']['mean'])} | "
                f"P-AUC={fmt(d['pixel_auroc']['mean']['mean'])} | "
                f"P-AP={fmt(d['pixel_ap']['mean']['mean'])} | "
                f"AUPRO={fmt(d['aupro_030']['mean']['mean'])}"
            )
    print("\nMVTec mask-free bilinear K=1,4:", ledger["mvtec15"]["pure_v3b_mf_k14"])
    print("\nPart 1 frozen 6-cls:", json.dumps(ledger["part1_frozen_6cls"], indent=2))
    print("\nA6000 timings:", json.dumps(ledger["efficiency_a6000"], indent=2))


if __name__ == "__main__":
    main()
