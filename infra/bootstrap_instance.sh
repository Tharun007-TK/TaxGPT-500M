#!/usr/bin/env bash
# Run ON the instance after connecting (Session Manager opens a shell as ssm-user):
#   sudo su - ubuntu
#   git clone https://github.com/Tharun007-TK/TaxGPT-500M.git repo && bash repo/infra/bootstrap_instance.sh
set -euo pipefail
REPO=${GITHUB_REPO:-https://github.com/Tharun007-TK/TaxGPT-500M.git}
[ -d ~/repo ] || git clone "$REPO" ~/repo
cd ~/repo && git pull --ff-only

if [ -d /opt/pytorch ]; then            # Deep Learning AMI: reuse its CUDA PyTorch
  source /opt/pytorch/bin/activate
  pip install -q -r requirements-train.txt
  ACT="source /opt/pytorch/bin/activate"
  DATA=/opt/dlami/nvme
  sudo chown -R ubuntu:ubuntu $DATA 2>/dev/null || true
else                                   # CPU prep box
  python3 -m venv ~/venv && source ~/venv/bin/activate
  pip install -q -r requirements-data.txt
  ACT="source ~/venv/bin/activate"
  DATA=/data; sudo mkdir -p $DATA && sudo chown ubuntu:ubuntu $DATA
fi
grep -q "taxgpt-env" ~/.bashrc || cat >> ~/.bashrc <<B
# taxgpt-env
$ACT
cd ~/repo
source infra/env.sh >/dev/null
export DATA=$DATA
export HF_HOME=$DATA/hf_cache
B
echo "Bootstrap done. Run:  source ~/.bashrc   (DATA=$DATA). Auto-shutdown: $(cat /etc/taxgpt-shutdown-time 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "(no GPU on this box)"
