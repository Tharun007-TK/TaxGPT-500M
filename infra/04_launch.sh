#!/usr/bin/env bash
# Launch one of the three machines this project uses, with hard cost stops built in.
#
#   infra/04_launch.sh prep  [--hours 8]          c7i.8xlarge  (32 vCPU, CPU only)  data prep
#   infra/04_launch.sh smoke [--hours 2] --spot   g6e.xlarge   (1x L40S)            pipeline test
#   infra/04_launch.sh train [--hours 40] [--spot] p5.4xlarge  (1x H100 80GB)       the real run
#
# Cost stops on every instance:
#   1. OS shutdown timer at --hours (hard wall-clock cap)
#   2. CloudWatch alarm: CPU < 2% for 60 min -> stop/terminate (forgotten idle box)
#   3. train scripts shut the box down themselves when finished
set -euo pipefail
source "$(dirname "$0")/env.sh"

KIND=${1:?usage: 04_launch.sh prep|smoke|train [--hours N] [--spot] [--type override]}; shift
SPOT=0; HOURS=""; TYPE=""
while [ $# -gt 0 ]; do case $1 in
  --spot) SPOT=1;; --hours) HOURS=$2; shift;; --type) TYPE=$2; shift;; *) echo "unknown arg $1"; exit 1;;
esac; shift; done

case $KIND in
  prep)  TYPE=${TYPE:-c7i.8xlarge}; HOURS=${HOURS:-8};  DISK=400; GPU=0;;
  smoke) TYPE=${TYPE:-g6e.xlarge};  HOURS=${HOURS:-2};  DISK=200; GPU=1;;
  train) TYPE=${TYPE:-p5.4xlarge};  HOURS=${HOURS:-40}; DISK=200; GPU=1;;
  *) echo "kind must be prep|smoke|train"; exit 1;;
esac

if [ $GPU = 1 ]; then
  AMI=""
  for v in 2.12 2.11 2.10 2.9; do
    AMI=$(aws ssm get-parameter --name /aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-${v}-ubuntu-24.04/latest/ami-id \
          --query Parameter.Value --output text 2>/dev/null) && { echo "AMI: Deep Learning OSS PyTorch $v (Ubuntu 24.04) $AMI"; break; }
  done
  [ -z "$AMI" ] && { echo "Could not find a Deep Learning AMI via SSM in $AWS_REGION"; exit 1; }
else
  AMI=$(aws ssm get-parameter --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id \
        --query Parameter.Value --output text)
  echo "AMI: Ubuntu 24.04 $AMI"
fi

SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=${PROJECT}-sg --query 'SecurityGroups[0].GroupId' --output text)
MIN=$(python3 -c "print(int(float('$HOURS')*60))")
cat > /tmp/userdata.sh <<U
#!/bin/bash
shutdown -h +$MIN "TaxGPT hard time cap ($HOURS h) reached"
echo "This instance auto-shuts down at: \$(date -d '+$MIN min')" > /etc/taxgpt-shutdown-time
if ! command -v aws >/dev/null; then snap install aws-cli --classic || true; fi
apt-get update -y && apt-get install -y git tmux python3-venv htop >/dev/null 2>&1 || true
U

if [ $SPOT = 1 ]; then
  MARKET=(--instance-market-options '{"MarketType":"spot","SpotOptions":{"SpotInstanceType":"one-time","InstanceInterruptionBehavior":"terminate"}}')
  SHUTDOWN=terminate
else
  MARKET=(); SHUTDOWN=stop
fi

IID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" \
  --iam-instance-profile Name=${PROJECT}-ec2-role --security-group-ids "$SG" \
  --metadata-options HttpTokens=required,HttpEndpoint=enabled \
  --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$DISK,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]" \
  --instance-initiated-shutdown-behavior $SHUTDOWN "${MARKET[@]}" \
  --user-data file:///tmp/userdata.sh \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=${PROJECT}-${KIND}},{Key=Project,Value=$PROJECT}]" \
                       "ResourceType=volume,Tags=[{Key=Project,Value=$PROJECT}]" \
  --query 'Instances[0].InstanceId' --output text)
echo "launched $IID ($TYPE, $([ $SPOT = 1 ] && echo spot || echo on-demand), hard cap ${HOURS}h, on shutdown: $SHUTDOWN)"

ACTION=$([ $SPOT = 1 ] && echo terminate || echo stop)
aws cloudwatch put-metric-alarm --alarm-name "${PROJECT}-idle-$IID" \
  --namespace AWS/EC2 --metric-name CPUUtilization --dimensions Name=InstanceId,Value=$IID \
  --statistic Average --period 600 --evaluation-periods 6 --threshold 2 \
  --comparison-operator LessThanThreshold --treat-missing-data notBreaching \
  --alarm-actions "arn:aws:automate:${AWS_REGION}:ec2:${ACTION}"
echo "idle alarm set (CPU<2% for 60 min -> $ACTION)"

aws ec2 wait instance-running --instance-ids $IID
echo
echo "Connect (wait ~2 min for the SSM agent):"
echo "  browser : EC2 console -> Instances -> $IID -> Connect -> Session Manager -> Connect"
echo "  terminal: aws ssm start-session --target $IID"
echo "When finished: aws ec2 terminate-instances --instance-ids $IID"
echo "$IID" > /tmp/${PROJECT}-${KIND}.iid
