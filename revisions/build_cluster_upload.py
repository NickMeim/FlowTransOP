"""Build a small, checksummed upload archive that uses an existing expression CSV."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    waves = parser.add_mutually_exclusive_group()
    waves.add_argument("--wave-a", action="store_true", help="Build the versioned full Wave A upload ZIP.")
    waves.add_argument("--wave-b", action="store_true", help="Build the versioned Wave B upload ZIP.")
    args = parser.parse_args()
    required = [
        "learning/TRANSACTrandomBaselineScript.py", "learning/models.py", "learning/trainingUtils.py",
        "learning/evaluationUtils.py", "learning/utility.py", "learning/transact_utility_gpu.py",
        "learning/revision_runtime.py", "learning/run_revision_wave_a.py", "learning/revision_wave_a.slurm", "learning/check_revision_upload.py",
        "revisions/revision_baselines.py", "revisions/revision_metrics.py", "revisions/revision_data.py",
        "revisions/audit_revision_inputs.py", "revisions/run_within_cell_baselines.py",
        "revisions/make_gene_brackets.py", "revisions/prepare_cluster_inputs.py", "revisions/CLUSTER_START_HERE.md",
        "revisions/test_gene_brackets.py", "revisions/test_revision_baselines.py",
        "revisions/data/within_cell_inputs_v1/manifest.json", "revisions/data/brackets_pc3_fold0_v1/manifest.json",
        "preprocessing/prepare_revision_inputs.py", "revisions/build_cluster_upload.py",
    ]
    required += [str(p.relative_to(ROOT)).replace("\\","/") for p in (ROOT/"preprocessing/preprocessed_data/revision_inputs_v1").rglob("*") if p.is_file()]
    required += [str(p.relative_to(ROOT)).replace("\\","/") for p in (ROOT/"learning").glob("test_revision_wave*.py")]
    if args.wave_a:
        required += ["learning/revision_wave_a_full.slurm", "revisions/CLUSTER_WAVE_A.md"]
    if args.wave_b:
        required += ["learning/revision_wave_b.slurm", "learning/wave_b_status.py", "revisions/CLUSTER_WAVE_B.md"]
    files = sorted(set(required))
    for relative in files:
        if not (ROOT/relative).is_file():
            raise FileNotFoundError(relative)
    checksums = {relative: sha256(ROOT/relative) for relative in files}
    checksum_entry = "revisions/cluster_bundle_sha256.json"
    checksum_text = json.dumps(checksums,indent=2)+"\n"
    if not args.wave_b:
        (ROOT/checksum_entry).write_text(checksum_text,encoding="utf8")
    folder = ROOT/"revisions/cluster_upload"
    folder.mkdir(exist_ok=True)
    wave = "wave_b" if args.wave_b else "wave_a" if args.wave_a else "start"
    archive_name = f"flowtransop_revision_{wave}_v1.zip"
    output = folder/archive_name
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for relative in files:
            z.write(ROOT/relative,relative)
        z.writestr(checksum_entry, checksum_text)
    with zipfile.ZipFile(output) as z:
        if z.testzip() is not None:
            raise ValueError("Archive integrity failure")
        for relative,expected in checksums.items():
            if hashlib.sha256(z.read(relative)).hexdigest()!=expected:
                raise ValueError("Archive checksum mismatch: "+relative)
    report = {"archive":output.name,"archive_sha256":sha256(output),"bytes":output.stat().st_size,"files":len(files)+1,
              "expression_csv_included":False,"checksums_verified":True,"training_started":False}
    report_name = "PACKAGE_VERIFICATION.json" if wave == "start" else f"{wave.upper()}_VERIFICATION.json"
    (folder/report_name).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
