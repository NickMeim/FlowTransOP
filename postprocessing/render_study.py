"""Rebuild the clean manuscript panels from the checked-in study tables."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def render_current(out, group):
    """Overlay the final study panels only for the distributed inputs."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "analysis"
        shutil.copytree(ROOT / "benchmarks/manuscript_analysis", work,
                        ignore=shutil.ignore_patterns("outputs", "results", "__pycache__"))
        generated = work / "outputs"
        generated.mkdir()
        if group != "supplement":
            subprocess.run([os.environ.get("RSCRIPT", "Rscript"), "figure3/plot_figure3.R",
                            "figure3", "outputs"], cwd=work, check=True)
        tasks = ["artwork.py"]
        if group != "main":
            tasks.extend(["reference_banks.py", "sensitivity.py"])
        for task in tasks:
            subprocess.run([sys.executable, task], cwd=work, check=True)
        for path in generated.iterdir():
            stem = path.stem
            if stem in ("S31", "S32"):
                stem = "Figure_" + stem
            if not stem.startswith("Figure_") or not stem[-1].isdigit():
                continue
            supplement = stem.startswith("Figure_S")
            if group == "main" and supplement or group == "supplement" and not supplement:
                continue
            shutil.copyfile(path, out / (stem + path.suffix))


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
    if data == (ROOT / "results/source_data").resolve():
        render_current(out, args.group)


if __name__ == "__main__":
    main()
