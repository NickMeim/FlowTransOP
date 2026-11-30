# ARCHS4 candidate reference studies

Upload archs4_reference_candidates_v1.zip to the cluster project directory and run

```bash
cd /home/meimetis/meimetis/FlowTransOP
unzip -n archs4_reference_candidates_v1.zip
cd archs4_reference_candidates_v1
sbatch reference_candidates.slurm /orcd/pool/005/meimetis/FlowTransOP/archs4_reference_metadata_v1/runs/job_31075480_attempt_0
```

The job reads the two specimen tables that the metadata audit left on the cluster. It uses the observed co-membership of any GSM in multiple GEO Series to join those series into linked groups, across both species and all fold roles. This groups known overlaps conservatively before allocating reference and query cohorts. Training membership in either species is recorded for each group. Tissue and culture annotations remain provisional. The shortlist includes human external liver, mouse external liver and non-liver human tissues represented in the non-liver pool. It gives review priority to groups with no known training series and then to groups with more candidate specimens.

The job requests one CPU, 8 GB RAM and two hours on mit_normal. It uses the Python 3 standard library. The log gives the path to reference_candidates.zip. Return that ZIP. It contains all candidate group counts, cohort coverage, up to three reproducibly chosen metadata examples for each shortlisted group, and missing study ID counts. The full series-to-group map stays in the job directory for constructing the next-stage sample manifest.
