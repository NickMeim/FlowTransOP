# ARCHS4 candidate reference studies

Upload `archs4_reference_candidates_v2.zip` to the cluster project directory. Run this from a login node.

```bash
(
  set -e
  cd /home/meimetis/meimetis/FlowTransOP
  extract_dir=$(mktemp -d "$PWD/archs4_reference_candidates_v2.XXXXXX")
  unzip archs4_reference_candidates_v2.zip -d "$extract_dir"
  cd "$extract_dir/archs4_reference_candidates_v2"
  sha256sum -c SHA256SUMS
  printf 'Job directory: %s\n' "$PWD"
  sbatch --output="$PWD/archs4_reference_candidates_%j.log" reference_candidates.slurm \
    /orcd/pool/005/meimetis/FlowTransOP/archs4_reference_metadata_v1/runs/job_31075480_attempt_0
)
```

The job reads the two specimen tables that the metadata audit left on the cluster. It uses the observed co-membership of any GSM in multiple GEO Series to join those series into linked groups, across both species and all fold roles. This groups known overlaps conservatively before allocating reference and query cohorts. Training membership in either species is recorded for each group. Tissue and culture annotations remain provisional. The shortlist includes human external liver, mouse external liver and non-liver human tissues represented in the non-liver pool. It gives review priority to groups with no known training series and then to groups with more candidate specimens.

The job requests 24 CPUs, 72 GB RAM and 48 hours on `pi_lauffen`. Slurm sends start, completion and failure notifications to `meimetis@mit.edu`. The launcher loads `miniforge/24.3.0-0` and activates `nikos`, matching the completed metadata job. The shortlist program scans the two specimen tables in a single Python process.

The submission prints the job directory and ID. Look there for `archs4_reference_candidates_<jobID>.log`. The ZIP is normally at `runs/job_<jobID>_attempt_0/reference_candidates.zip`. After a requeue, consult the `COMPLETE. Return` line for the attempt directory. The ZIP contains the candidate group counts, cohort coverage, representative specimen descriptions and missing study ID counts. The full series-to-group map stays on the cluster for constructing the sample manifest.
