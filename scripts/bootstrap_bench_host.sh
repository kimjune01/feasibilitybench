#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Run on a NEW disposable Ubuntu GPU host; installs the pinned simulator runtime.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
sudo mkdir -p /data/infeasiblebench /data/src
sudo chown -R "$(id -un):$(id -gn)" /data
for attempt in $(seq 1 30); do sudo apt-get update -qq && break; sleep 10; done
sudo apt-get -o DPkg::Lock::Timeout=600 install -y -qq git curl build-essential libxt6 libglu1-mesa libxrandr2 libxi6 libxkbcommon0 libvulkan1 libegl1 ffmpeg > /data/bootstrap-apt.log
if ! command -v uv >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.11 /data/env_isaaclab
uv pip install --python /data/env_isaaclab/bin/python 'torch==2.7.0' 'torchvision==0.22.0' --index-url https://download.pytorch.org/whl/cu128
uv pip install --python /data/env_isaaclab/bin/python 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
if [ ! -d /data/src/IsaacLab ]; then git clone --depth 1 --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git /data/src/IsaacLab; fi
if [ ! -d /data/src/IsaacLab-Arena ]; then
 git init /data/src/IsaacLab-Arena
 git -C /data/src/IsaacLab-Arena remote add origin https://github.com/isaac-sim/IsaacLab-Arena.git
 git -C /data/src/IsaacLab-Arena fetch --depth 1 origin f479817431f6a02a6e40e4ea76d89203b59146d4
 git -C /data/src/IsaacLab-Arena checkout FETCH_HEAD
fi
uv pip install --python /data/env_isaaclab/bin/python setuptools wheel toml 'numpy==1.26.4' 'gymnasium==1.2.1' 'prettytable==3.3.0' 'hidapi==0.14.0.post2' 'pyglet<2' 'pillow==11.3.0' 'starlette==0.49.1' 'transformers==4.57.6' einops warp-lang trimesh h5py hydra-core imageio imageio-ffmpeg scipy onnx packaging flatdict 'inspect-robots==0.60.0' 'inspect-robots-agent==0.28.0'
uv pip install --python /data/env_isaaclab/bin/python --no-deps -e /data/src/IsaacLab/source/isaaclab -e /data/src/IsaacLab/source/isaaclab_assets -e /data/src/IsaacLab/source/isaaclab_tasks -e /data/src/IsaacLab-Arena
printf 'BOOTSTRAP_COMPLETE\n'
