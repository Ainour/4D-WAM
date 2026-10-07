#!/usr/bin/env python3
"""Build a self-contained local HTML/JSON/CSV/SVG report; no GPU required."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fastwam.diagnostics.evaluation_report import read_manifest, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = read_manifest(args.manifest)
    write_report(report, args.out)
    print(f"Report: {args.out.resolve() / 'index.html'}")
    print(f"{len(report['scores'])} task/domain scores; {len(report['episodes'])} trajectories; {len(report['warnings'])} warnings")


if __name__ == "__main__":
    main()
