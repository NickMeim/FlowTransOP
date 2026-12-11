"""Stream the cluster download once and retain Wave A analysis inputs."""
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
import csv, gzip, hashlib, json, shutil, tarfile, time
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/benchmarks/wave_a_review'
ARCHIVE=OUT.parent/'wave_a_results.tar.gz'
def keep(name):
    p=PurePosixPath(name)
    if 'training' not in p.parts:
        return p.name in ('manifest.json','wave_a_jobs.json','cluster_bundle_sha256.json') and 'construction' not in p.parts
    return (p.name in ('baseline_metrics.csv','metrics.csv','component_timing.jsonl','runtime_environment.json','runtime.json','completed.json','launch_config.json','task.json','guidance_diagnostic.json','permutations.npz','transact_permutation_paired_differences.csv','run_plan.json')
            or p.name.endswith(('_weights.npz','_training_reference_weighted_predictions.npz','_test_original_inputs_and_targets_expression.npz')))
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    partial=OUT/'retained.partial.zip'
    count=Counter()
    seen=set()
    with gzip.open(ARCHIVE,'rb') as gz, tarfile.open(fileobj=gz,mode='r|',bufsize=1024*1024) as tar, ZipFile(partial,'w',allowZip64=True) as dst, (OUT/'archive_inventory.tsv').open('w',encoding='utf8',newline='') as listing:
        writer=csv.writer(listing,delimiter='\t');writer.writerow(['member','bytes','retained'])
        for m in tar:
            if not m.isfile(): continue
            take=keep(m.name)
            writer.writerow([m.name,m.size,int(take)])
            if take:
                if m.name in seen: raise ValueError(m.name)
                seen.add(m.name)
                dst.writestr(m.name,tar.extractfile(m).read(),compress_type=ZIP_STORED if m.name.endswith('.npz') else ZIP_DEFLATED)
            count['members']+=1;count['retained']+=int(take)
        while gz.read(1024*1024): pass
    partial.replace(OUT/'retained.zip')
    print(count,flush=True)
if __name__=='__main__': main()
