import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_walkthrough_command_reproduces_course_examples(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "demo/run_loupead_demo.py",
            "--sample-bundle",
            "demo/sample_visa_cases.npz",
            "--output-dir",
            str(tmp_path),
        ],
        cwd=ROOT,
        check=True,
    )

    records = json.loads((tmp_path / "demo_predictions.json").read_text())["cases"]
    # Published predictions in the course demo (Figure S2).
    expected = {
        "cashew_000": (0.233347, 0.184019, 1.2681, "NG"),
        "pcb2_032": (0.216462, 0.190648, 1.1354, "NG"),
        "macaroni2_0208": (0.225869, 0.242530, 0.9313, "OK"),
        "macaroni2_051": (0.208756, 0.242530, 0.8607, "OK"),
    }
    actual = {
        r["case_id"]: (r["s_I"], r["q95_threshold"], r["threshold_ratio"], r["verdict"])
        for r in records
    }
    assert len(records) == len(expected)
    assert actual == expected
    assert [r["card_png"] for r in records] == [
        "00_cashew_000_NG.png",
        "01_pcb2_032_NG.png",
        "02_macaroni2_0208_OK.png",
        "03_macaroni2_051_OK_missed.png",
    ]
    for record in records:
        assert (tmp_path / record["card_png"]).is_file()
        with np.load(tmp_path / record["map_npz"], allow_pickle=False) as maps:
            assert maps["anomaly_map"].shape == (448, 448)
            assert np.isfinite(maps["anomaly_map"]).all()
