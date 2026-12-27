# ARCHS4 models and data

## Choose a model

| Purpose | Model | Required weights |
|---|---|---|
| Figure 5A–D and calibrated validation | One native-order calibrated model per held-out fold | Matching fold autoencoders and both calibrated flows |
| New profiles | Calibrated by default. Select one fold or average across folds | Same as above |
| Figure 5E–H and MASH intervention scoring | Original full-data ensemble, explicit `--variant original` | [Original archive](https://doi.org/10.5281/zenodo.20434738) |

**Calibrated archive pending publication.** The original DOI contains the full-data ensemble. It cannot supply the fold autoencoders. The [figure inputs](../benchmarks/manuscript_analysis/) work independently of the weights. Use only trusted checkpoints because the study checkpoint loader uses Python deserialization.

The [fold results](../learning/archs4_calibrated/comparison.csv) give the following medians of fold-level centered correlations. Labels identify the source species. These correlations compare translated and source profiles over matched genes. They do not measure prediction of paired target specimens.

| Kernel setting | Human liver | Mouse liver | Human validation | Mouse validation |
|---|---:|---:|---:|---:|
| Original | −0.0430 | 0.1010 | −0.0075 | 0.0489 |
| Intermediate | 0.1252 | 0.1203 | 0.1498 | 0.0801 |
| Calibrated | 0.1555 | 0.1283 | 0.1513 | 0.1417 |

This comparison supports the calibrated default for these readouts. The average across ten folds is an inference convenience. For held-out evaluation use only the designated fold. Training sets overlap across folds.

## Install downloaded files

From the repository root, set `DOWNLOAD` to the directory holding the flat record and run the following in Bash.

```bash
(cd "$DOWNLOAD" && sha256sum -c ARCHS4_calibrated.sha256)
mkdir -p archs4/{models,preprocessed}
cp "$DOWNLOAD"/fold_*_normal*.pt "$DOWNLOAD"/calibrated.zip archs4/models/
cp "$DOWNLOAD"/*_genes.npy "$DOWNLOAD"/*_quantile_ref.npy archs4/preprocessed/
cp "$DOWNLOAD"/target_training_means.zip archs4/
```

Each fold F uses the four frozen encoder/decoder states in `fold_F_normal.pt`. Inside calibrated.zip, entry 2F.pt maps human to mouse and (2F+1).pt maps mouse to human. The historical reverse checkpoint is needed by the evaluation controls. Keep calibrated.zip intact. The package overrides both original flows in memory.

## Predict

Use a samples-by-genes float matrix, in the order of the source species' genes file. For raw counts first select the retained genes, align every column exactly, then apply log1p and the stored rank reference as in the [mouse](../learning/preprocess_archs4_mouse.py) and [human](../learning/preprocess_archs4.py) batch writers. Never re-normalize the supplied test matrices. Check identifiers and duplicate symbols before converting to an unlabeled array.

```python
import numpy as np
from flowtransop import load_archs4_ensemble

genes = np.load("archs4/preprocessed/mouse_genes.npy")
ref = np.load("archs4/preprocessed/mouse_quantile_ref.npy")
counts = np.load("mouse_counts_in_gene_order.npy")
assert counts.ndim == 2 and counts.shape[1] == len(genes) == len(ref)
assert np.isfinite(counts).all() and (counts >= 0).all()
order = np.argsort(np.log1p(counts.astype(np.float32)), axis=1)
x = np.empty(counts.shape, dtype=np.float32)
np.put_along_axis(x, order, ref[None, :], axis=1)
np.save("mouse.npy", x)
model = load_archs4_ensemble(ensemble_ids="0", device="cpu")
human = model.translate(x, direction="m2h")
np.save("human.npy", human)
```

Use human_genes.npy for output columns. The output is normalized expression. Use `--ensemble-ids 0` for a low-memory run. The default loads all ten models simultaneously. The original training and fine-tuning commands still fit the historical models used for the intervention study.

## Refit and evaluate

Use Python 3.10+, CUDA and the reproduction dependencies. Prepare the original train, validation and external test matrices with the [study workflow](reproduction.md). Preserve sample order and the original split indices. The weights alone cannot reconstruct these matrices. For the reference means use target_training_means.zip from the calibrated deposit or the ARCHS4 evaluation companion archive. Fold identity and the calibration sample hashes are checked. The three training batches per species have 4,096 rows each. Gamma is log(2) divided by the median across batches of the species-averaged squared-distance estimates. The structural coefficient is 0.001. The smaller 0.000025 coefficient was a sensitivity run.

```bash
export ARCHS4_ROOT="$PWD/archs4"
cd learning/archs4_calibrated
# Run one task per GPU, or run sequentially.
for i in {0..19}; do
  python full.py --root "$ARCHS4_ROOT" --task "$i" --out "runs/refit/$i" || exit 1
done
python pack.py runs/refit runs/calibrated.zip
```

Each fit.zip includes the flow, epoch history, diagnostics and external scores. Use a fresh output directory after changing inputs. For the published evaluation, keep the downloaded calibrated.zip in models. To evaluate a refit, use a separate copy of the workspace with the new archive in models and a fresh runs directory. The following replay covers Figure 5A–B and S8–S9 and checks the historical controls.

```bash
for f in {0..9}; do python evaluate.py "$f" || exit 1; done
python evaluate.py collect
```

The remaining revised panels and statistical tests start from [distributed numerical tables](../benchmarks/manuscript_analysis/README.md). The repository does not contain every intermediate prediction, raw atlas, training return or third-party data file. The two study ZIPs listed in [study_data.sha256](study_data.sha256) are separate from the calibrated record.

## Maintainer instructions for Engaging

Submit from the directory containing scripts/ with Python requests available in the nikos environment. The first command checks all inputs and prints total bytes without a token or network access. Check the draft quota and the log before running the second command. Use a new empty draft, with your token stored privately in ~/.config/zenodo/token.

```bash
sbatch scripts/upload_archs4.slurm
sbatch scripts/upload_archs4.slurm --upload NEW_DRAFT_ID
```

Override `--root`, `--flows` and `--means` if the directories differ on your cluster. The latter two must contain calibrated.zip from A4_figures_v2 and target_training_means.zip from A4_gamma_extension. The uploader verifies their release hashes, streams 26 files individually, then adds a SHA-256 manifest. Repeating the same command skips identical remote files and stops on conflicts. Review all 27 entries before manually publishing and updating this page with the new DOI.
