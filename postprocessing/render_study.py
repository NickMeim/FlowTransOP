"""Rebuild the clean manuscript panels from the checked-in study tables."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, default=ROOT / "results/source_data")
    parser.add_argument("--out", type=Path, default=ROOT / "figures/rendered")
    parser.add_argument("--group", choices=["main", "supplement", "revised", "all"], default="revised")
    args = parser.parse_args()
    data, out = args.source_data.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.group != "supplement":
        for number in (1, 2):
            name = f"Figure_{number}.svg"
            shutil.copyfile(ROOT / "figures/schematics" / name, out / name)
        subprocess.run([os.environ.get("RSCRIPT", "Rscript"), str(HERE / "plot_figure3.R"),
                        str(data / "cross_cell"), str(out)], check=True)
        subprocess.run([sys.executable, HERE / "plot_figure5.py", data, out], check=True)
    subprocess.run([sys.executable, HERE / "plot_l1000_panels.py", data, out, args.group], check=True)
    if args.group != "main":
        subprocess.run([sys.executable, HERE / "plot_feature_order.py", data, out], check=True)
    if args.group in {"all", "supplement"}:
        from assemble_supplement import assemble
        assemble(ROOT, out, data)


if __name__ == "__main__":
    main()
