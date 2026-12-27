# FlowTransOP analysis of the revised benchmarks

Use these files for the updated figures, alongside the main FlowTransOP repository. Run the following in this directory with Python 3, NumPy, pandas, matplotlib, SciPy, Pillow and R with ggplot2 and patchwork. The statistics script writes under statistics/results. All other commands write under outputs. Run sensitivity first to create outputs.

    python sensitivity.py
    python statistics/reproduce.py
    python reference_banks.py
    Rscript figure3/plot_figure3.R figure3 outputs
    python artwork.py

## Figure and table sources

* Figure 3 uses figure3/*.csv. The two- and three-pair decoders use reconstructed assignments. The dashed direct translation line pools the 406 distinct pairs. Published benchmark memberships are used for the main comparisons.
* Figures S21, S25, S26, S28 and S29 use reference_banks.py. The strict exclusion analysis applies to weighting only. Each bank size specifies access at inference after alignment fitting. The archived fold correlations do not yield centered scores for all original neural fits.
* Figure 5 and Figures S7-S9, S23 and S30 use artwork.py. A-D use fold-specific calibrated native order flows. E-H use original ensemble scores. The training-mean species control is in data/species_training_mean.csv. Population moments compare two unpaired cohorts. Across-specimen variance of conditional means differs from total predictive variance.
* Figures S31 and S32 and Table S5 use sensitivity.py. L1000_summary.csv contains 450 coefficient fits plus 16 extra assignment controls. The 32 S32 records include 16 reused fits. L1000_losses.csv summarizes the first and last 100 epochs and weight diagnostics sampled on the first batch of each epoch. ARCHS4_summary.csv contains 15 fold-by-coefficient evaluations. ARCHS4_history.csv covers both directions. Each nonzero coefficient multiplies a sum of distances. The ratio to mean flow loss measures scale, not gradients.
* statistics/data contains the scores and ranks for the statistical comparisons. The animal bootstrap for Table S5 uses the paired sample IDs within each arm and shared vehicle draws. Original score units are in Table S4.

The numerical inputs support reanalysis without GPU inference. This directory does not include raw transcriptomes, all individual predictions, or the pretrained species autoencoders. The separate ARCHS4 flows archive contains the native and order-control directional parameters. The original Zenodo record (10.5281/zenodo.20434738) is distinct from this calibration. Verify availability of the matching frozen autoencoders and preprocessing before attempting end-to-end inference. See the [model setup and calibrated refit](../../docs/archs4.md) and [full figure workflow](../../docs/reproduction.md).
