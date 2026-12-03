"""Four-cluster Review Analysis entry point (delegates to root prompt_distill)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prompt_distill.trainer import main

if __name__ == "__main__":
    if "--sampling" not in sys.argv:
        sys.argv.extend(["--sampling", "cluster"])
    main()
