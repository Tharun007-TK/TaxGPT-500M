#!/usr/bin/env bash
# Run ON the GPU box inside tmux:   tmux new -s train   then   bash infra/run_train.sh train/configs/taxgpt-500m.json
# Pulls shards from S3 to local NVMe, trains (auto-resumes), uploads logs, shuts the box down.
set -uo pipefail
CFG=${1:?config json}; shift || true
source infra/env.sh >/dev/null
DATA=${DATA:-/opt/dlami/nvme}
mkdir -p $DATA/shards
aws s3 sync --only-show-errors $S3/shards $DATA/shards --exclude "gst_docs/*"
du -sh $DATA/shards/*
sed "s#REPLACE_BUCKET#$BUCKET#" $CFG > /tmp/run_cfg.json
python train/train.py --config /tmp/run_cfg.json "$@" 2>&1 | tee -a $DATA/train_stdout.log
STATUS=${PIPESTATUS[0]}
RUN=$(python -c "import json;print(json.load(open('/tmp/run_cfg.json'))['s3_uri'])")
aws s3 cp --only-show-errors $DATA/train_stdout.log $RUN/train_stdout.log
OUT=$(python -c "import json;print(json.load(open('/tmp/run_cfg.json'))['out_dir'])")
aws s3 cp --only-show-errors $OUT/log.jsonl $RUN/log.jsonl || true
echo "train.py exit status $STATUS"
if [ "${AUTO_SHUTDOWN:-1}" = "1" ]; then
  echo "Shutting down in 5 minutes (Ctrl+C then 'sudo shutdown -c' to cancel)"; sleep 300; sudo shutdown -h now
fi
