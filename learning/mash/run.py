from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import score_liver_mas_fibrosis_final_expression_mean as original
from contrasts import ENDPOINTS, treatment_contrasts


def extra_arms(args, context):
    expected = pd.read_csv(Path(__file__).with_name("additional_samples.csv")).set_index("sample_id", verify_integrity=True)
    meta = original.base.read_metadata(args.splits_dir / "liver_metadata_mouse.csv")
    extra = meta.loc[expected.index].copy()
    pd.testing.assert_series_equal(extra.title, expected.title)
    if not expected.index.isin(context["mouse_ids"]).all():
        raise ValueError("An intervention GSM is missing from the frozen mouse expression matrix")
    if not extra.characteristics_ch1.eq("tissue: Liver,treatment: CDAA-HFD " + expected.mouse_treatment).all():
        raise ValueError("Unexpected CDAA-HFD arm labels")
    extra["mouse_treatment"] = expected.mouse_treatment
    extra["mouse_model"] = "CDAA-HFD"
    extra["dataset"] = "GSE269493"
    return extra


def reproduce(name, scores):
    expected = pd.read_csv(Path(__file__).resolve().parents[2] / "results/source_data/liver" / (name + ".csv"))
    keys = ["sample_id", "model_family", "scoring_space"]
    a = scores.set_index(keys, verify_integrity=True).sort_index()
    b = expected.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(a.index, b.index)
    pd.testing.assert_series_equal(a.mouse_treatment, b.mouse_treatment)
    diff = (a[list(ENDPOINTS)] - b[list(ENDPOINTS)]).abs()
    np.testing.assert_allclose(a[list(ENDPOINTS)], b[list(ENDPOINTS)], atol=1e-4, rtol=0, equal_nan=False)
    return dict(dataset=name, score_rows=len(a), max_absolute_error=diff.max().max())


def main():
    args = original.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    ctx = original.load_context(args)
    extra = extra_arms(args, ctx)
    ctx["mouse_subsets"]["additional"] = extra
    device = torch.device(args.device)
    members, recon, translations = original.average_ensemble_expression(args, ctx, device)
    if list(members) != list(range(10)):
        raise ValueError("Expected historical full ensemble 0-9")
    human = original.base.load_rows(ctx["human_X"], ctx["human_rows"])
    fits = [original.fit_plsr_family(x, ctx["y_human"], ctx["human_orth_idx"], args) for x in (human, recon)]
    scored, parity = {}, []
    for name in original.MOUSE_COHORTS:
        scored[name] = original.score_mouse_dataset(ctx, name, translations[name], *fits)
        parity.append(reproduce(name, scored[name]))
    new = original.score_mouse_dataset(ctx, "additional", translations["additional"], *fits)
    cdaa = scored["mouse_cdaa_lanifibranor"]
    if set(cdaa.sample_id) & set(new.sample_id):
        raise ValueError("Overlap between historical and added samples")
    cdaa = pd.concat([cdaa, new], ignore_index=True)
    nlrp3 = scored["mouse_nlrp3"]
    contrasts = [treatment_contrasts(nlrp3, "GS-444217", "Nlrp3 Control chow+placebo")]
    for drug in ("Lanifibranor", "Semaglutide", "Chow reversal"):
        contrasts.append(treatment_contrasts(cdaa, drug, "CDAA-HFD vehicle"))
    args.out_dir.mkdir(exist_ok=True, parents=True)
    result = args.out_dir / "mash_intervention_results.zip"
    tmp = result.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for name, table in [("historical_parity", pd.DataFrame(parity)), ("animal_scores", pd.concat([nlrp3,cdaa])),
                            ("contrasts", pd.concat(contrasts))]:
            z.writestr(name + ".csv", table.to_csv(index=False))
        z.write(Path(__file__).with_name("additional_samples.csv"), "additional_samples.csv")
    tmp.replace(result)
    print("COMPLETE. Return", result.resolve(), flush=True)


if __name__ == "__main__":
    main()
