# ---- EDIT THESE, then:  source infra/env.sh  (in every new terminal / CloudShell tab)
export AWS_REGION=ap-south-1                 # Mumbai. Use us-east-1 if p5.4xlarge isn't offered here (step 2 checks)
export AWS_DEFAULT_REGION=$AWS_REGION
export PROJECT=taxgpt
export ALERT_EMAIL="you@example.com"         # budget alerts go here
export MONTHLY_BUDGET_USD=350
export GITHUB_REPO="https://github.com/Tharun007-TK/TaxGPT-500M.git"

# ---- derived (don't edit)
export ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text 2>/dev/null)
export BUCKET="${PROJECT}-${ACCOUNT_ID}-${AWS_REGION}"
export S3=s3://$BUCKET
echo "region=$AWS_REGION account=$ACCOUNT_ID bucket=$BUCKET"
