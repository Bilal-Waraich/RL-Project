# `imp` was removed in Python 3.12; load scenario files with importlib instead.
import importlib.util
import os.path as osp

def load(name):
    pathname = osp.join(osp.dirname(__file__), name)
    spec = importlib.util.spec_from_file_location("scenario_module", pathname)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
