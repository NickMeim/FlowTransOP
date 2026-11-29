"""Rebuild the portable inputs from the preprocessing directory."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"revisions"))
from prepare_cluster_inputs import main
if __name__ == "__main__":
    main()
