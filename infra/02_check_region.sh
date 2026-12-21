#!/usr/bin/env bash
# STEP 2 - which GPU types exist in your region, and what your quotas are.
set -uo pipefail
source "$(dirname "$0")/env.sh"
for t in p5.4xlarge g6e.xlarge g5.xlarge c7i.8xlarge; do
  az=$(aws ec2 describe-instance-type-offerings --location-type availability-zone \
        --filters Name=instance-type,Values=$t --query 'InstanceTypeOfferings[].Location' --output text)
  printf "%-12s %s\n" "$t" "${az:-NOT OFFERED in $AWS_REGION}"
done
echo; echo "vCPU quotas (p5.4xlarge needs 16 'P' vCPUs, g6e.xlarge needs 4 'G and VT' vCPUs):"
for code in L-417A185B L-7212CCBC L-DB2E81BA L-3819A6DF L-1216C47A; do
  aws service-quotas get-service-quota --service-code ec2 --quota-code $code \
    --query 'Quota.[QuotaName,Value]' --output text 2>/dev/null
done
echo
echo "If a quota is 0 (or below what you need), request it:"
echo "  aws service-quotas request-service-quota-increase --service-code ec2 --quota-code L-417A185B --desired-value 16   # On-Demand P"
echo "  aws service-quotas request-service-quota-increase --service-code ec2 --quota-code L-7212CCBC --desired-value 16   # Spot P"
echo "  aws service-quotas request-service-quota-increase --service-code ec2 --quota-code L-DB2E81BA --desired-value 8    # On-Demand G and VT"
echo "  aws service-quotas request-service-quota-increase --service-code ec2 --quota-code L-3819A6DF --desired-value 8    # Spot G and VT"
