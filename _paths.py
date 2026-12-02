"""Shared paths. Importing this puts the QuantiPhy repo on sys.path so `import qp` works."""
import sys
from pathlib import Path

PROTOTYPE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PROTOTYPE_DIR.parent
QUANTIPHY_ROOT = PROJECT_ROOT / "QuantiPhy"
UPLOAD_DIR = PROTOTYPE_DIR / ".uploads"

if str(QUANTIPHY_ROOT) not in sys.path:
    sys.path.insert(0, str(QUANTIPHY_ROOT))
