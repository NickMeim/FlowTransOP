"""Shared expression metrics. Every reference mean is fitted on training targets."""
import numpy as np


def matrix(value, name):
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or min(result.shape) < 1 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite 2-D matrix")
    return result


def axis_correlations(a, b, axis):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ac = a - a.mean(axis=axis, keepdims=True)
    bc = b - b.mean(axis=axis, keepdims=True)
    denominator = np.sqrt(np.sum(ac**2, axis=axis) * np.sum(bc**2, axis=axis))
    # Repeated non-binary floats can leave tiny centering residuals after
    # summation. A truly constant vector still has undefined correlation.
    nonconstant = (np.ptp(a, axis=axis) > 0) & (np.ptp(b, axis=axis) > 0)
    return np.divide(np.sum(ac * bc, axis=axis), denominator,
                     out=np.full(denominator.shape, np.nan), where=(denominator > 1e-12) & nonconstant)


def correlation(a, b):
    value = axis_correlations(np.asarray(a).ravel(), np.asarray(b).ravel(), 0).item()
    return float(value) if np.isfinite(value) else None


def finite_mean(x):
    x = np.asarray(x)
    valid = x[np.isfinite(x)]
    return float(valid.mean()) if len(valid) else None


def evaluate_predictions(pred, truth, train_target):
    pred, truth = matrix(pred, "predictions"), matrix(truth, "truth")
    train_target = matrix(train_target, "training targets")
    if pred.shape != truth.shape or pred.shape[1] != train_target.shape[1]:
        raise ValueError("Prediction/truth shape or training-target feature count mismatch")
    center = train_target.mean(axis=0, keepdims=True)
    residual_pred, residual_truth = pred - center, truth - center
    error = (pred - truth)**2
    mean_error = (truth - center)**2
    mse, mean_mse = float(error.mean()), float(mean_error.mean())
    sample = {"pearson": axis_correlations(pred, truth, 1),
              "pearson_training_mean_removed": axis_correlations(residual_pred, residual_truth, 1),
              "mse": error.mean(axis=1), "mean_predictor_mse": mean_error.mean(axis=1)}
    gene = {"pearson": axis_correlations(pred, truth, 0),
            "pearson_training_mean_removed": axis_correlations(residual_pred, residual_truth, 0),
            "mse": error.mean(axis=0), "mean_predictor_mse": mean_error.mean(axis=0),
            "predicted_variance": pred.var(axis=0), "observed_variance": truth.var(axis=0),
            "training_mean": center[0]}
    observed_variance = float(truth.var(axis=0).mean())
    metrics = {"pearson_flat": correlation(pred, truth),
               "pearson_training_mean_removed": correlation(residual_pred, residual_truth),
               "pearson_per_sample_mean": finite_mean(sample["pearson"]),
               "pearson_per_gene_mean": finite_mean(gene["pearson"]),
               "pearson_per_sample_training_mean_removed": finite_mean(sample["pearson_training_mean_removed"]),
               "pearson_per_gene_training_mean_removed": finite_mean(gene["pearson_training_mean_removed"]),
               "target_training_mean_predictor_r": correlation(np.broadcast_to(center, truth.shape), truth),
               "mse": mse, "rmse": float(np.sqrt(mse)),
               "target_training_mean_mse": mean_mse,
               "target_training_mean_rmse": float(np.sqrt(mean_mse)),
               "mse_improvement_over_mean": 1 - mse / mean_mse if mean_mse > 0 else None,
               "prediction_variance_ratio": float(pred.var(axis=0).mean() / observed_variance)
               if observed_variance > 0 else None}
    for label, values in (("sample", sample), ("gene", gene)):
        for field in ("pearson", "pearson_training_mean_removed"):
            metrics[f"{label}_{field}_defined_count"] = int(np.isfinite(values[field]).sum())
    return metrics, sample, gene


def score_predictions(pred, truth, train_target):
    """Compatibility interface for the existing FlowTransOP control runner."""
    metrics, sample, gene = evaluate_predictions(pred, truth, train_target)
    return metrics, sample["pearson"], gene["pearson"]
