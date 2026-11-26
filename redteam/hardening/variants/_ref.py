"""Load the reference ZSMerge module by path (variants subclass it)."""
import importlib.util
import sys
from pathlib import Path

REF_PATH = Path(__file__).resolve().parents[3] / "method" / "zsmerge" / "online_cache.py"


def load_reference():
    name = "_hardening_zsmerge_reference"
    spec = importlib.util.spec_from_file_location(name, str(REF_PATH))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
