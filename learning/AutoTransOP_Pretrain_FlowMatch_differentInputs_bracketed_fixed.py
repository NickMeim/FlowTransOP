#!/usr/bin/env python3
"""Train the corrected overlap brackets using the original L1000 CV splits.

Run CreateHighCorrelationSets_fixed.py first. This entry point uses the normal
flow-matching objective and reference-only mode of the new diagnostic runner.
It writes a separate result directory and never loads historical checkpoints.
"""

from TRANSACTrandomBaselineScript import HERE, main


if __name__ == "__main__":
    main(defaults={
        "gene_manifest": HERE / "../preprocessing/preprocessed_data/SameCellimputationModel/bracketed_difficulty_fixed/gene_subsets_manifest.json",
        "cmap_file": HERE / "../preprocessing/preprocessed_data/CellPairs/cmap_all_genes_q1_tas03.csv",
        "output_dir": HERE / "../results/AutoTransOP_CellPairs_diffenetInputs_bracketed_fixed",
        "baselines": ["reference"],
    })
