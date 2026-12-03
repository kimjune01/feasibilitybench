#!/usr/bin/env bash
# Copy only benchmark code and public assets to an already configured Isaac host.
set -euo pipefail
bench_host=${1:?Usage: bash scripts/sync_bench_host.sh SSH_HOST [REMOTE_ROOT]}
remote_root=${2:-/data/infeasiblebench}  # pair with run_bench_sweep.py --remote-root
bench_root=$(cd "$(dirname "$0")/.." && pwd)
cd "$bench_root"
test -f vendor/yamlab-assets/yam.usd
ssh -T -o BatchMode=yes -o ForwardAgent=no "$bench_host" \
  "mkdir -p $remote_root/runner/scripts $remote_root/runner/vendor/yamlab-assets"
rsync -az --exclude __pycache__ -e 'ssh -T -o BatchMode=yes -o ForwardAgent=no' \
  bench screw_scene.py "$bench_host:$remote_root/runner/"
scp -q scripts/run_bench_trial.py scripts/diag_contacts.py scripts/diag_cartesian.py "$bench_host:$remote_root/runner/scripts/"
scp -q vendor/yamlab-assets/yam.usd vendor/yamlab-assets/LICENSE \
  "$bench_host:$remote_root/runner/vendor/yamlab-assets/"
