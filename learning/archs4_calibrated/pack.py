"""Assemble twenty completed calibrated fits in native fold order."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from design import task_spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    temporary = args.out.with_suffix(".partial")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as output:
        for task in range(20):
            expected = task_spec(task)
            with ZipFile(args.runs / str(task) / "fit.zip") as fit:
                info = json.loads(fit.read("diagnostics.json"))
                if (any(info[k] != expected[k] for k in ("variant", "fold", "direction"))
                        or info["epochs_completed"] != 30
                        or info["settings"]["conditional_flow_lambda"] != expected["coefficient"]):
                    raise ValueError(f"Unexpected fit for task {task}")
                output.writestr(f"{task}.pt", fit.read("flow.pt"))
    temporary.rename(args.out)


if __name__ == "__main__":
    main()
