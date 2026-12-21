#!/usr/bin/env bash
# STEP 3 - private S3 bucket, an IAM role for the EC2 boxes (S3 + Session Manager),
# and a security group with NO inbound ports (you connect via Session Manager).
set -euo pipefail
source "$(dirname "$0")/env.sh"

if aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then echo "bucket exists: $BUCKET"
else
  if [ "$AWS_REGION" = "us-east-1" ]; then aws s3api create-bucket --bucket "$BUCKET"
  else aws s3api create-bucket --bucket "$BUCKET" --create-bucket-configuration LocationConstraint=$AWS_REGION; fi
  echo "bucket created: $BUCKET"
fi
aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-lifecycle-configuration --bucket "$BUCKET" --lifecycle-configuration \
  '{"Rules":[{"ID":"abort-mpu","Status":"Enabled","Filter":{},"AbortIncompleteMultipartUpload":{"DaysAfterInitiation":2}}]}'
aws s3api put-bucket-tagging --bucket "$BUCKET" --tagging "TagSet=[{Key=Project,Value=$PROJECT}]"

ROLE="${PROJECT}-ec2-role"
cat > /tmp/ec2-trust.json <<'J'
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}
J
cat > /tmp/ec2-s3.json <<J
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":["s3:ListBucket"],"Resource":"arn:aws:s3:::${BUCKET}"},
 {"Effect":"Allow","Action":["s3:GetObject","s3:PutObject","s3:DeleteObject"],"Resource":"arn:aws:s3:::${BUCKET}/*"}]}
J
aws iam create-role --role-name "$ROLE" --assume-role-policy-document file:///tmp/ec2-trust.json >/dev/null \
  && echo "ec2 role created" || echo "ec2 role exists"
aws iam put-role-policy --role-name "$ROLE" --policy-name s3-project-bucket --policy-document file:///tmp/ec2-s3.json
aws iam attach-role-policy --role-name "$ROLE" --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam create-instance-profile --instance-profile-name "$ROLE" >/dev/null 2>&1 \
  && aws iam add-role-to-instance-profile --instance-profile-name "$ROLE" --role-name "$ROLE" \
  && echo "instance profile created" || echo "instance profile exists"

VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
[ "$VPC" = "None" ] && { echo "No default VPC in $AWS_REGION. Create one: aws ec2 create-default-vpc"; exit 1; }
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=${PROJECT}-sg Name=vpc-id,Values=$VPC \
      --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = "None" ]; then
  SG=$(aws ec2 create-security-group --group-name ${PROJECT}-sg --description "no inbound; SSM only" \
        --vpc-id $VPC --query GroupId --output text)
  echo "security group created: $SG (no inbound rules)"
else echo "security group exists: $SG"; fi
echo "STEP 3 OK  bucket=$BUCKET  role=$ROLE  sg=$SG"
