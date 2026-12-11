"""Check staged Git blobs or a commit against the ordinary GitHub file limit."""
import argparse
import subprocess
import sys

LIMIT = 100 * 1024 ** 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rev", help="Inspect a commit or tree instead of the current index")
    args = parser.parse_args()
    command = ["ls-tree", "-r", "-z", args.rev] if args.rev else ["ls-files", "--stage", "-z"]
    records = subprocess.check_output(["git", *command]).split(b"\0")
    blobs = {}
    for record in filter(None, records):
        fields, path = record.split(b"\t", 1)
        mode, second, third = fields.split()
        if mode == b"160000":
            continue
        oid = third if args.rev else second
        blobs.setdefault(oid, []).append(path.decode("utf-8", "replace"))
    sizes = subprocess.check_output(["git", "cat-file", "--batch-check=%(objectsize)"],
                                    input=b"\n".join(blobs) + b"\n").splitlines() if blobs else []
    oversized = [(path, int(size)) for paths, size in zip(blobs.values(), sizes)
                 if int(size) > LIMIT for path in paths]
    for path, size in oversized:
        print(f"{size / 1024**2:.2f} MiB  {path}", file=sys.stderr)
    print(f"Checked {len(blobs)} distinct Git blobs; {len(oversized)} oversized paths.")
    return int(bool(oversized))


if __name__ == "__main__":
    raise SystemExit(main())
