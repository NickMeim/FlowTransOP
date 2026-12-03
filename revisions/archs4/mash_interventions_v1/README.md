MASH intervention scoring for Reviewer 2.5
=========================================
Submit from the extracted directory with sbatch worker.slurm. One H200, four CPUs, one serial job. ARCHS4_ROOT can override /home/meimetis/meimetis/FlowTransOP/archs4. The completed job prints the absolute path to mash_intervention_results.zip.

The original ten full-ensemble checkpoints 0-9, conditional-mean aggregation, eight-component human PLSR and expression preprocessing are used. The two original cohorts retain their original inference batches. Each of the 318 historical sample/family/space records must match both archived score values within 0.0001 absolute score units and have the same treatment label. Results are published only after those checks pass. The additional 18 accessions are pinned by GSM, title and treatment. No human LOOCV is needed to reproduce application scores.

The contrasts table uses the observed-human PLSR family. For each endpoint it gives raw matched, translated matched and translated all-gene estimates, and the change in the matched-gene contrast after translation. The latter uses the within-animal score difference before taking the difference of arm means. Intervals use 10,000 resamples within arms, conditional on fitted models. The eight continuously chow-fed animals are separate from chow reversal. GSE269493 designates the ten deposited CDAA-HFD vehicle specimens as comparator. Chow reversal is a descriptive RNA-seq comparison; the study describes dietary reversal after a longer induction than the drug intervention. Avoid a time-matched efficacy interpretation for that contrast.

GSE140742 used GS-444217 in mice. Selonsertib (GS-4997) is a different ASK1 inhibitor. Study: https://doi.org/10.1172/jci.insight.123294
GSE269493 design: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE269493 and https://doi.org/10.1152/ajpgi.00110.2024
