"""Install selected ARCHS4 weights from the published Zenodo records."""
from pathlib import Path
import hashlib
import re
import tempfile
from urllib.request import urlopen

RECORDS = {
    "calibrated": ("25690288", "ARCHS4_calibrated.sha256"),
    "original": ("20434738", "FlowTransOP_archs4_full_ensemble_models.sha256"),
}


def _digest(stream, output=None):
    sha = hashlib.sha256()
    for block in iter(lambda: stream.read(4 << 20), b""):
        sha.update(block)
        if output is not None:
            output.write(block)
    return sha.hexdigest()


def download_archs4(archs4_dir="archs4", ensemble_ids="0-9", variant="calibrated"):
    """Verify installed files, download missing files and refuse conflicting copies."""
    from .archs4 import parse_ensemble_ids

    ids = parse_ensemble_ids(ensemble_ids)
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(range(10)):
        raise ValueError("Select distinct member IDs from 0 to 9")
    record, manifest = RECORDS[variant]
    base = f"https://zenodo.org/records/{record}/files/"
    root = Path(archs4_dir)
    prefix = "fold" if variant == "calibrated" else "full_ensemble"
    paths = [root / "models" / f"{prefix}_{i}_normal{suffix}.pt"
             for i in ids for suffix in ("", "_m2h")]
    if variant == "calibrated":
        paths.extend([root / "models/calibrated.zip", root / "target_training_means.zip"])
        paths.extend(root / "preprocessed" / f"{species}_{key}.npy"
                     for species in ("human", "mouse") for key in ("genes", "quantile_ref"))
    with urlopen(base + manifest + "?download=1", timeout=120) as response:
        lines = response.read(65536).decode("utf-8-sig").splitlines()
    hashes = {}
    for line in lines:
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        if not re.fullmatch("[0-9a-fA-F]{64}", digest) or name in hashes:
            raise ValueError(f"Invalid manifest from record {record}")
        hashes[name] = digest.lower()
    missing = [p.name for p in paths if p.name not in hashes]
    if missing:
        raise ValueError(f"Missing from {manifest}: {missing}")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            with path.open("rb") as stream:
                if _digest(stream) != hashes[path.name]:
                    raise FileExistsError(f"Checksum conflict. Kept existing file {path}")
            print("Verified", path)
            continue
        print("Downloading", path, flush=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / path.name
            with urlopen(base + path.name + "?download=1", timeout=300) as source, part.open("wb") as out:
                if _digest(source, out) != hashes[path.name]:
                    raise ValueError(f"SHA-256 mismatch for {path.name}")
            part.rename(path)
    return paths
