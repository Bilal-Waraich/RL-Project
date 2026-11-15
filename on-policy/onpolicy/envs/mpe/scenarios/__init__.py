# Patched: `imp` was removed in Python 3.12; importlib is the drop-in replacement.
import importlib.util
import os.path as osp

def load(name):
    # Build the absolute path to the scenario file, e.g. .../scenarios/simple_spread.py
    pathname = osp.join(osp.dirname(__file__), name)
    # Load the file as an anonymous module (same behaviour as imp.load_source('', path))
    spec = importlib.util.spec_from_file_location("scenario_module", pathname)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
