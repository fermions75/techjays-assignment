"""Tiny zero-dependency test runner (no pytest needed).

    python run_tests.py
"""
import traceback

from tests import test_covers_model, test_inventory, test_staffing

MODULES = [test_covers_model, test_inventory, test_staffing]


def main():
    passed = failed = 0
    for mod in MODULES:
        for name in dir(mod):
            if not name.startswith("test_"):
                continue
            fn = getattr(mod, name)
            if not callable(fn):
                continue
            label = f"{mod.__name__}.{name}"
            try:
                fn()
                print(f"  PASS  {label}")
                passed += 1
            except Exception:
                print(f"  FAIL  {label}")
                traceback.print_exc()
                failed += 1
    print(f"\n{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
