"""Install the publication expression matrices from an AutoTransOP data distribution."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

FILES = {
    "all_cmap_landmarks.csv": ("drug_landmarks.csv", "1cb13f23cada75c4c5e2a4c6419a2395798a0bbd53ebf78180a4faa72caf332b"),
    "cmap_all_genes_q1_tas03.csv": ("cmap_all_genes_q1_tas03.csv", "a51654626783bcb7e03fd6108a833fa0e052e6a892f0b1184f2775f74084799a"),
}


def digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(4 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing the two AutoTransOP CSV files")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "preprocessed_data/CellPairs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for original, (name, expected) in FILES.items():
        target = args.out / name
        if target.exists():
            if digest(target) != expected:
                raise ValueError(f"{target} exists with different content")
            print(f"Verified {target}")
            continue
        with NamedTemporaryFile(dir=args.out, delete=False) as handle:
            tmp = Path(handle.name)
        try:
            shutil.copyfile(args.source / original, tmp)
            if digest(tmp) != expected:
                raise ValueError(f"{original} differs from the publication matrix")
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        print(f"Installed {target}")


if __name__ == "__main__":
    main()
