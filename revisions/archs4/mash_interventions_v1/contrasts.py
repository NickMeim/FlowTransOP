import numpy as np
import pandas as pd


ENDPOINTS = ("predicted_nas_score", "predicted_fibrosis_stage")
SPACES = ["raw_mouse_orthologues", "translated_orthologues", "translated_all_genes"]


def treatment_contrasts(scores, treated, control):
    observed_fit = scores.loc[scores.model_family.eq("raw_human_plsr")]
    rows = []
    for endpoint in ENDPOINTS:
        arms = []
        for label in (treated, control):
            part = observed_fit.loc[observed_fit.mouse_treatment.eq(label)]
            wide = part.pivot(index="sample_id", columns="scoring_space", values=endpoint)[SPACES]
            if wide.empty or not np.isfinite(wide.to_numpy()).all():
                raise ValueError(f"Incomplete specimen scores for {label}")
            a = wide.to_numpy()
            arms.append(np.column_stack([a, a[:, 1] - a[:, 0]]))
        t, c = arms
        rng = np.random.default_rng(20261202)
        boot = (t[rng.integers(len(t), size=(10000, len(t)))].mean(axis=1)
                - c[rng.integers(len(c), size=(10000, len(c)))].mean(axis=1))
        low, high = np.quantile(boot, [0.025, 0.975], axis=0)
        for j, space in enumerate(SPACES + ["change_in_matched_gene_contrast"]):
            rows.append(dict(treated=treated, control=control, endpoint=endpoint, scoring=space,
                             n_treated=len(t), n_control=len(c), treated_mean=t[:, j].mean(),
                             control_mean=c[:, j].mean(), difference=t[:, j].mean()-c[:, j].mean(),
                             lower=low[j], upper=high[j]))
    return pd.DataFrame(rows)
