# SPDX-License-Identifier: GPL-3.0-only
"""Package a successful reference or verify a downloaded golden without starting a simulator."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.goldens import package_golden, verify_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    pack = commands.add_parser('pack', help='archive a successful canonical go reference')
    pack.add_argument('--batch', type=Path, required=True)
    pack.add_argument('--task', required=True)
    pack.add_argument('--output', type=Path, required=True)
    pack.add_argument('--revision', help='Git revision matching the run; otherwise use working-tree source')
    pack.add_argument('--runtime-freeze', type=Path, help='package inventory captured on the run host')
    verify = commands.add_parser('verify', help='check archive and every file against a retained manifest')
    verify.add_argument('archive', type=Path)
    verify.add_argument('manifest', type=Path)
    args = parser.parse_args()
    if args.command == 'pack':
        result = package_golden(args.batch, args.task, args.output, source_root=ROOT,
                                revision=args.revision, runtime_freeze=args.runtime_freeze)
        print(result['manifest_path'])
        print(result['archive'])
    else:
        verify_archive(args.archive, json.loads(args.manifest.read_text()))
        print('Golden archive and file checksums verified.')


if __name__ == '__main__':
    main()
