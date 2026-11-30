# ARCHS4 reference metadata audit

Upload archs4_reference_metadata_v1.zip to /home/meimetis/meimetis/FlowTransOP and run

```bash
cd /home/meimetis/meimetis/FlowTransOP
unzip -n archs4_reference_metadata_v1.zip
cd archs4_reference_metadata_v1
sbatch reference_metadata.slurm
```

The Slurm job uses the mit_normal CPU partition, two CPUs, 24 GB RAM and a four-hour time limit. The nikos environment needs NumPy and h5py. The package reads sample metadata, split definitions and preprocessed accession/index arrays. The lookup for the HDF5 files prefers the project's species_gene_v2.latest.h5 names. Every included GSM is checked against its original HDF5 column and ordered preprocessed accession list.

The last log line gives the path to metadata_audit.zip. Return that ZIP. It contains four small tables with field availability, nonmissing specimen annotations and GEO Series coverage, specimen counts and unique series counts per tissue hint, and counts of series shared across fold roles within each species. The individual specimen records and source annotation text remain on the cluster as human_specimens.csv.gz and mouse_specimens.csv.gz. They are inputs to the subsequent reference curation. A new job creates a new output directory.

Tissue hints use exact tissue and source names or an explicit tissue tag, with a small vocabulary. Culture terms flag records for inspection. Missing hints, conflicting annotations, ambiguous specimen types, shared study or donor membership and cross-species series still require review before assigning reference and query roles. Missing study IDs are counted. Completion indicates that the audit finished, independent of how many eligible studies are ultimately available. No expression matrices, weights, or model outputs are needed for this job.
