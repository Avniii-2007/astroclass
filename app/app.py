"""Entrypoint for running AstroClass via `streamlit run app/app.py`."""

import importlib.util
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_spec = importlib.util.spec_from_file_location("astroclass_root_app", PROJECT_ROOT / "app.py")
assert _spec is not None and _spec.loader is not None
_root_app = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_root_app)

if __name__ == "__main__":
    _root_app.main()

