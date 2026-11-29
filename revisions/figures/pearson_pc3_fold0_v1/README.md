# Pearson boxplots

Raw and target-training-mean-removed per-sample Pearson correlations for the four requested predictors. Each box describes the same 286 held-out samples from one PC3 fold, direction 2→1, with 489 target genes. These are not CV-fold or training-repeat distributions. The mean predictor is undefined after centering and is not plotted as zero.

Both flow models use 1000-epoch AEs/flows, batch size 512 and structural coefficient 0.01. The weighted predictor is the separately fitted frozen training-reference baseline, not exact legacy minibatch guidance. Tiny float32/float64 input differences are checked within precision; each artifact's own target training mean is used for centering. No random baseline or significance test was added.

See summary.csv for means, medians, quartiles and defined/undefined counts; per_sample_correlations.csv contains all plotted values.
