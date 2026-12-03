# SPDX-License-Identifier: GPL-3.0-only
"""Summarize score.json files or sweep summary.json arrays without rerunning trials."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.evaluation import summarize_trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    records = []
    for path in args.inputs:
        data = json.loads(path.read_text())
        records.extend(data if isinstance(data, list) else [data])
    try:
        report = summarize_trials(records)
    except ValueError as exc:
        parser.error(str(exc))
    text = json.dumps(report, indent=2) + '\n'
    if args.output:
        # Never overwrite input evidence or an earlier analysis.
        with args.output.open('x') as stream:
            stream.write(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
