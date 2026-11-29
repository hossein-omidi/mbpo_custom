#!/usr/bin/env python3
"""Verify the installed Geometry10 native V4.1 corrective patch."""
import argparse
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("v41_installer", HERE / "install.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent)
    args = parser.parse_args()
    receipt = module.verify_v41(args.root.resolve())
    print("PASS: Geometry10 native V4.1 receipt and source fingerprints")
    for path, digest in receipt["files"].items():
        print(f"  {path}: {digest[:16]}")
    print("V4 core SAC/MBPO algorithm preserved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
