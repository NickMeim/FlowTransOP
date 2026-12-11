"""Expose package metrics to directly executed research scripts."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flowtransop.metrics import (axis_correlations, correlation, evaluate_predictions,
                                 finite_mean, matrix, score_predictions)
