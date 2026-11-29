# Fold-specific bracket construction

**Training-only bracket inputs constructed; no models trained.**

Splits: 1. Feature sets: 10. Genes per domain: 489.
Validation expression was not used for gene selection, partition optimization, overlap draws, or difficulty labels.
Existing sample assignments were preserved. New arrays are complete and contain unique genes.

Difficulty is the mean signed cross-gene Pearson correlation over training samples. Identical shared-gene correlations are included, with an additional excluding-identical statistic saved.
Overlap fractions are measured. A 30% import fraction is not a 30% final shared-gene fraction.
Pool labels reflect achieved within-fold correlation rank; gene membership can differ across folds.
No correlation threshold, guaranteed gap coverage, or optimal partition claim is inferred.
The manifest is bound to these construction folds; it must not be reused on a different fold.

See bracket_summary.csv for correlations and actual overlaps; manifest.json contains IDs, ordered features, input hashes, and configuration.
