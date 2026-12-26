"""Entry point so the GUI can be launched with ``python -m gui``."""

import sys
from pathlib import Path

# Make sure the repository root is importable regardless of the launch cwd.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gui.app import main

if __name__ == "__main__":
    main()