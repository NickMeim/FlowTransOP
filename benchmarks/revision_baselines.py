"""Compatibility imports for the package's training-reference predictors."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flowtransop.baselines import (FrozenReferenceAlignment, center, geodesic, kpca,
                                   ks_statistic, mean_predictor, predict_weighted,
                                   project_center, rbf, validate_holdout, validate_ids,
                                   weighted_average)
