# SPDX-License-Identifier: GPL-3.0-only
"""Fetch the pinned public robot mesh and its license, with content verification."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

REVISION = 'ec0455d2b4ce35f21fc126418ea5e74ac567133d'
DIGEST = '8b997d9c864a53a00abba54d2381d3aebf71853f7918450305afc11e73aeb499'
BASE = f'https://raw.githubusercontent.com/ARISE-Initiative/yamlab/{REVISION}/'


def main():
    dest = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets'
    dest.mkdir(parents=True, exist_ok=True)
    mesh = dest / 'yam.usd'
    if not mesh.exists() or sha256(mesh.read_bytes()).hexdigest() != DIGEST:
        with urlopen(BASE + 'yamlab/robot/yam/arm/yam.usd', timeout=60) as response:
            data = response.read()
        if sha256(data).hexdigest() != DIGEST:
            raise ValueError('Downloaded YAM asset did not match the pinned SHA-256')
        mesh.write_bytes(data)
    with urlopen(BASE + 'LICENSE', timeout=30) as response:
        (dest / 'LICENSE').write_bytes(response.read())
    print('Pinned YAM USD asset and license available:', dest)


if __name__ == '__main__':
    main()
