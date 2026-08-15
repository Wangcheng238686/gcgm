"""No-dependency test runner: discovers test_* functions in test modules and
runs them, so the suite works without pytest (any python, any box).

Usage: python tests/run_all.py           # all modules
       python tests/run_all.py test_tiling test_graph ...
"""

import importlib
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))


def run_all(*module_names):
    if not module_names:
        module_names = sorted(
            f[:-3] for f in os.listdir(HERE)
            if f.startswith("test_") and f.endswith(".py"))
    passed, failed = 0, 0
    for mname in module_names:
        mod = importlib.import_module(mname)
        fns = [(n, f) for n, f in vars(mod).items()
               if n.startswith("test_") and callable(f)]
        for name, fn in fns:
            try:
                fn()
                print(f"PASS {mname}::{name}")
                passed += 1
            except Exception:
                print(f"FAIL {mname}::{name}")
                traceback.print_exc()
                failed += 1
    print(f"\n{passed} passed, {failed} failed, {passed + failed} total")
    return 1 if failed else 0


def run_module(module_name):
    """Entry used by `if __name__ == '__main__'` inside test modules."""
    return run_all(module_name)


if __name__ == "__main__":
    sys.exit(run_all(*sys.argv[1:]))
