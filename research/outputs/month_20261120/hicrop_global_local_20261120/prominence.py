"""Read the guided spatial anomaly evidence against the query's background level."""
import numpy as np

from readout import core


def image_score(branch_score, guided_heat):
    rms = np.sqrt(np.mean(np.square(guided_heat, dtype=np.float64)))
    ratio = core.top(guided_heat) / rms if rms > 0 else 1.
    return float(branch_score * np.sqrt(ratio))
