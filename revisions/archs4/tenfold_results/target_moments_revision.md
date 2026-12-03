# Liver gene moments and the MASH revision

3 December 2026. [Cluster return](../target_moments.zip) · [Returned figure](target_moments.pdf) · [Earlier species and tissue comparisons](tenfold_report.md)

The submission wording and figure are in [the revised manuscript](FlowTransOP_manuscript_revision.docx) and [Figure 5](FlowTransOP_Figure5.pdf). Figure 5A and B show the across-gene Pearson correlations for cohort means and total variances.

## What the ten checkpoints show

The observed target cohorts contained 424 human liver profiles from three linked study groups and 712 mouse liver profiles from two. Two additional study groups per species supplied the study-balanced fixed liver reference. Reference and test studies were disjoint for this comparison. The same external cohorts were evaluated at every checkpoint. The entries below are arithmetic means of the ten checkpoint results. Each correlation and error was computed across 37,933 native human genes or 29,477 native mouse genes.

| Target | Prediction | Gene mean Pearson r | Gene mean R² | Gene mean RMSE | Gene variance Pearson r | Gene variance R² | Gene variance RMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| Human | Direct reconstruction | 0.906 | 0.820 | 0.901 | 0.491 | −2.278 | 1.569 |
| Human | Latent cycle | 0.836 | 0.681 | 1.198 | 0.290 | −0.383 | 1.026 |
| Human | Mouse → human | 0.848 | 0.705 | 1.151 | 0.330 | −0.353 | 1.014 |
| Human | Fixed human liver | 0.955 | 0.910 | 0.637 | 0.551 | 0.234 | 0.765 |
| Mouse | Direct reconstruction | 0.877 | 0.768 | 1.056 | 0.286 | −13.343 | 1.743 |
| Mouse | Latent cycle | 0.769 | 0.559 | 1.456 | 0.391 | −1.148 | 0.700 |
| Mouse | Human → mouse | 0.766 | 0.553 | 1.467 | 0.383 | −1.237 | 0.714 |
| Mouse | Fixed mouse liver | 0.988 | 0.977 | 0.336 | 0.699 | 0.215 | 0.427 |

For each gene, total predicted variance equals the average conditional decoder variance plus the variance of the conditional means across inputs. The observed comparison is the empirical variance of that gene across target liver profiles. A positive Pearson r can coexist with negative R² when the predicted variances tend to rank genes in the right order but have large numerical errors. A negative R² here means that using the same value for every gene, the average observed gene variance of the evaluation cohort, would have lower squared error. The fixed liver reference is a separate empirical comparator constructed with knowledge of the target tissue.

Across all genes, the between-input term accounted for 0.116% of total predicted variance for mouse-to-human translation and 1.413% for human-to-mouse translation. Each percentage is the ten-checkpoint average of the ratio of sums across genes. Total predicted variance summed across genes was 1.31 and 2.24 times the corresponding observed sum, respectively. The decoder therefore produced appreciable conditional dispersion while the predicted means varied comparatively little across inputs. These are aggregate quantities. They do not measure variation along the MAS or fibrosis PLSR coefficient vectors.

## Sensitivity of gene-mean correlations to reference subtraction

The [fold-specific all-tissue training means](../target_training_means.zip) matched the native gene order for both species in every fold. We subtracted the same vector from the observed liver cohort mean and from the direct reconstruction, latent cycle, one-way translation and fixed liver reference. Each entry below is a mean of ten across-gene Pearson correlations to observed liver.

| Target | Direct reconstruction | Latent cycle | One-way translation | Fixed target liver |
|---|---:|---:|---:|---:|
| Human | 0.557 | −0.066 | 0.011 | 0.814 |
| Mouse | 0.457 | −0.090 | −0.101 | 0.960 |

Using the fixed liver reference itself as the comparison profile, the correlations of the all-tissue-centered translation with the all-tissue-centered reference were 0.045 for the human target and −0.109 for the mouse target. These use the same predicted profiles as the translation column above, with an independent reference cohort in place of the observed test cohort.

For each native target gene, subtract its fixed liver reference mean from both its predicted cohort mean and its observed test-cohort mean. Correlate the two resulting vectors across genes within each checkpoint and average the ten correlations. The reference was estimated from separate liver studies. This calculation asks whether the model tracks cohort differences from a typical target liver profile. The historical per-specimen test instead subtracts each gene’s species-specific fold-training mean before comparing matched genes.

| Target | Direct reconstruction | Latent cycle | One-way translation |
|---|---:|---:|---:|
| Human | 0.445 | 0.110 | 0.133 |
| Mouse | 0.202 | 0.149 | 0.147 |

The fixed predictor has an all-zero residual vector, so its residual correlation is undefined. Its prediction error is well defined. Translation had 3.27 times the fixed reference’s mean squared error for human target gene means and 19.15 times its error for mouse target gene means (average of within-checkpoint ratios). Subtracting the same reference from predictions and observations leaves these errors unchanged. A shared estimated reference can also contribute to residual correlation through its own estimation error. These descriptive correlations do not isolate a disease or treatment effect.

## Submission wording for the ARCHS4 centering comparison

The original per-specimen correlations used log-transformed, quantile-normalized expression and retained gene-specific mean differences. For the specimen-level comparison in the text we subtract each gene's species-specific fold-training mean before correlating across 15,666 genes matched by case-insensitive symbol intersection. For the same 1,286 curated mouse liver profiles, mean centered Pearson r was 0.125 with the individual human translation and 0.639 with the fixed human liver profile. This comparison measures conservation of the mouse expression pattern. The Results report median human-liver rank among seven tissues across checkpoints (observed human liver, 1; reconstructed human liver, 4; mouse-to-human liver translation, 3). The translated specimens had no first-place assignments.

## Proposed reviewer answer for MASH and remaining analysis

“We have revised the case study as a retrospective application of human MAS- and fibrosis-associated expression scores. The GSE140742 animals received GS-444217. Each animal’s translated expression profile was the average of its decoder mean vectors across the full-ensemble checkpoints. We then applied the human PLSR scorer. The across-animal means and variances used in the distributional evaluation play no role in this calculation. For lanifibranor, the treated-minus-vehicle fibrosis contrast was −0.198 on observed mouse matched genes and +0.007 on translated matched genes using the same scorer. The translated all-gene contrast was −0.029. The matched-gene comparison shows attenuation of this contrast after translation.”

1. Reproduce the historical per-animal scores for GS-444217 and lanifibranor before extending the analysis. The helper is available in `archived/score_liver_mas_fibrosis.py`. The ensemble code in `learning/score_liver_mas_fibrosis_final_expression_mean.py` averages each animal’s conditional mean and applies the fitted PLSR. Check GSM identity, feature order, centering, coefficients, aggregation and numeric agreement against saved values. Document application-study exposure separately.
2. Extend the existing GSE269493 selector. It currently recognizes vehicle, lanifibranor and continuously chow-fed animals. Local metadata also contains 9 records labeled CDAA-HFD semaglutide and 9 labeled CDAA-HFD chow reversal, alongside 10 vehicle and 10 lanifibranor records. Confirm series membership, matrix availability, independent animal identity and endpoint timing before reporting final counts. Use the time-matched CDAA-HFD vehicle arm for each applicable contrast. Continuously chow-fed mice provide healthy context. Keep the scorer frozen across interventions.
3. For each intervention and both endpoints, show the arm means and treated-minus-control contrast for observed and translated matched genes using identical PLSR coefficients. Bootstrap animals within arms with their two scores kept together to estimate the change in contrast caused by translation. Report translated all-gene scoring separately. Show uncertainty and direction even when a contrast is small or changes sign. Add semaglutide and chow-reversal results to the reviewer answer when scored.
4. Quantify attenuation directly along each frozen PLSR score using the spread of the animal scores and the change in treatment contrast. The aggregate variance decomposition motivates this check, but the cohorts and checkpoints differ. Random draws from the conditional decoder distribution cannot establish recovery of between-animal treatment differences. Keep the separate reviewer-requested ARCHS4 feature-order control on the revision tracker.
