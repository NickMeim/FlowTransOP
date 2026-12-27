"""Stage the calibrated ARCHS4 release in an empty Zenodo draft. Never publish."""
import argparse
import hashlib
import os
import re
import time
from pathlib import Path
from zipfile import ZipFile

import requests

API = "https://zenodo.org/api"
FLOW_HASH = "9a445298f26e368ca2cbb90836a0d7c183726e812cf2ff80c021e2fad94b03f2"
MEANS_HASH = "e5cc8016cc88b2d4eb5766302b8c756233258b42ed231742cdd0791c7c93d8e2"


def inventory(root, flows, means):
    files = [root / "models" / f"fold_{i}_normal{suffix}.pt"
             for i in range(10) for suffix in ("", "_m2h")]
    files.extend(root / "preprocessed" / f"{species}_{key}.npy"
                 for species in ("human", "mouse") for key in ("genes", "quantile_ref"))
    files.extend([flows / "calibrated.zip", means / "target_training_means.zip"])
    for path in files:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty: {path}")
    with ZipFile(files[-2]) as archive:
        if sorted(archive.namelist()) != sorted(f"{i}.pt" for i in range(20)):
            raise ValueError("Expected exactly 20 native flows")
    return files


def fingerprint(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            sha.update(block)
            md5.update(block)
    return path.stat().st_size, sha.hexdigest(), md5.hexdigest()


def request(session, url, path=None):
    for attempt in range(6):
        try:
            if path is None:
                response = session.get(url, timeout=(30, 120), allow_redirects=False)
            else:
                with path.open("rb") as stream:
                    response = session.put(url, data=stream, timeout=(60, 1800), allow_redirects=False)
            if 200 <= response.status_code < 300:
                return response.json() if path is None else None
            if response.status_code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(f"Zenodo HTTP {response.status_code} for {url}")
        except (requests.Timeout, requests.ConnectionError):
            pass
        time.sleep(60)
    raise RuntimeError(f"Retry limit for {url}")


def stage(session, draft, items):
    url = f"{API}/deposit/depositions/{draft}"
    record = request(session, url)
    bucket = record["links"]["bucket"].rstrip("/")
    if (record.get("submitted") is not False or str(record["id"]) != draft
            or not re.fullmatch(API + r"/files/[0-9a-fA-F-]+", bucket)):
        raise ValueError("Expected a new unpublished Zenodo draft and a Zenodo bucket")

    def verified():
        remote = request(session, url + "/files")
        names = set()
        for entry in remote:
            name = entry["filename"]
            if name not in items:
                raise ValueError(f"Unexpected draft file: {name}")
            _, (size, _, md5) = items[name]
            if int(entry["filesize"]) != size or entry["checksum"].split(":")[-1] != md5:
                raise ValueError(f"Conflicting remote file: {name}. No overwrite.")
            names.add(name)
        return names

    present = verified()
    for name, (path, _) in items.items():
        if name in present:
            print("Verified existing", name)
            continue
        print("Uploading", name)
        request(session, bucket + "/" + name, path)
        if name not in verified():
            raise RuntimeError(f"Upload unconfirmed: {name}")
    if verified() != set(items):
        raise RuntimeError("Incomplete remote inventory")
    print("All files verified. Draft remains unpublished.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path("/orcd/pool/005/meimetis/FlowTransOP")
    parser.add_argument("--root", type=Path, default=Path(os.getenv("ARCHS4_ROOT", "/home/meimetis/meimetis/FlowTransOP/archs4")))
    parser.add_argument("--flows", type=Path, default=base / "A4_figures_v2")
    parser.add_argument("--means", type=Path, default=base / "A4_gamma_extension")
    parser.add_argument("--upload", metavar="NEW_DRAFT_ID")
    args = parser.parse_args()
    if args.upload and (not re.fullmatch("[1-9][0-9]*", args.upload) or args.upload == "20434738"):
        parser.error("Specify a new numeric draft ID")
    files = inventory(args.root, args.flows, args.means)
    total = sum(p.stat().st_size for p in files)
    print(f"{len(files)} payload files, {total:,} bytes before manifest. Check draft quota.")
    items = {}
    for path in files:
        print("Checking", path)
        items[path.name] = path, fingerprint(path)
    for name, expected in [("calibrated.zip", FLOW_HASH), ("target_training_means.zip", MEANS_HASH)]:
        if items[name][1][1] != expected:
            raise ValueError(f"Wrong study archive: {name}")
    manifest = Path("ARCHS4_calibrated.sha256")
    manifest.write_bytes("".join(f"{fp[1]}  {name}\n" for name, (_, fp) in items.items()).encode())
    if not args.upload:
        print("Preflight only. No network requests.")
        return
    items[manifest.name] = manifest, fingerprint(manifest)
    token = (Path.home() / ".config/zenodo/token").read_text().strip()
    if not token:
        raise ValueError("Empty token")
    with requests.Session() as session:
        session.headers["Authorization"] = "Bearer " + token
        stage(session, args.upload, items)


if __name__ == "__main__":
    main()
