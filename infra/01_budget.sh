#!/usr/bin/env bash
# STEP 1 - cost guardrails: monthly budget + email alerts (50/80/100% actual,
# 100% forecast) + an automatic action at 100% that attaches a "deny launching
# or starting EC2" policy to your IAM user.
# AWS has NO true hard spending cap; billing data lags by hours. The real
# hard stops for GPU time are the shutdown timer + idle alarm in 04_launch.sh.
set -euo pipefail
source "$(dirname "$0")/env.sh"

ARN=$(aws sts get-caller-identity --query Arn --output text)
if [[ "$ARN" == *":root" ]]; then
  echo "You are using the ROOT user. Create an IAM admin user first (RUNBOOK step 1.1), then re-run."; exit 1
fi
USER_NAME=${ARN##*/}
echo "Budget: \$${MONTHLY_BUDGET_USD}/month, alerts to $ALERT_EMAIL, action applies to IAM user '$USER_NAME'"

cat > /tmp/budget.json <<J
{"BudgetName":"${PROJECT}-monthly","BudgetType":"COST","TimeUnit":"MONTHLY",
 "BudgetLimit":{"Amount":"${MONTHLY_BUDGET_USD}","Unit":"USD"}}
J
sub='[{"SubscriptionType":"EMAIL","Address":"'"$ALERT_EMAIL"'"}]'
notif() { echo '{"Notification":{"NotificationType":"'$1'","ComparisonOperator":"GREATER_THAN","Threshold":'$2',"ThresholdType":"PERCENTAGE"},"Subscribers":'"$sub"'}'; }
echo "[$(notif ACTUAL 50),$(notif ACTUAL 80),$(notif ACTUAL 100),$(notif FORECASTED 100)]" > /tmp/notifs.json

aws budgets create-budget --account-id "$ACCOUNT_ID" --budget file:///tmp/budget.json \
  --notifications-with-subscribers file:///tmp/notifs.json && echo "budget created" || echo "budget already exists (keeping it)"

# deny policy that the action attaches
cat > /tmp/deny.json <<'J'
{"Version":"2012-10-17","Statement":[{"Sid":"BudgetExceededNoNewEC2","Effect":"Deny",
 "Action":["ec2:RunInstances","ec2:StartInstances","ec2:RequestSpotInstances"],"Resource":"*"}]}
J
POLICY_ARN="arn:aws:iam::${ACCOUNT_ID}:policy/${PROJECT}-budget-deny-ec2"
aws iam create-policy --policy-name "${PROJECT}-budget-deny-ec2" --policy-document file:///tmp/deny.json >/dev/null \
  && echo "deny policy created" || echo "deny policy already exists"

# role that AWS Budgets assumes to attach that policy (and only that policy)
cat > /tmp/trust.json <<'J'
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"budgets.amazonaws.com"},"Action":"sts:AssumeRole"}]}
J
cat > /tmp/role-perms.json <<J
{"Version":"2012-10-17","Statement":[{"Effect":"Allow",
 "Action":["iam:AttachUserPolicy","iam:DetachUserPolicy"],
 "Resource":"arn:aws:iam::${ACCOUNT_ID}:user/${USER_NAME}",
 "Condition":{"ArnEquals":{"iam:PolicyARN":"${POLICY_ARN}"}}}]}
J
ROLE="${PROJECT}-budgets-action-role"
aws iam create-role --role-name "$ROLE" --assume-role-policy-document file:///tmp/trust.json >/dev/null \
  && echo "budgets role created" || echo "budgets role already exists"
aws iam put-role-policy --role-name "$ROLE" --policy-name attach-deny --policy-document file:///tmp/role-perms.json
sleep 10   # IAM propagation

aws budgets create-budget-action --account-id "$ACCOUNT_ID" --budget-name "${PROJECT}-monthly" \
  --notification-type ACTUAL --action-type APPLY_IAM_POLICY \
  --action-threshold ActionThresholdValue=100,ActionThresholdType=PERCENTAGE \
  --definition "{\"IamActionDefinition\":{\"PolicyArn\":\"${POLICY_ARN}\",\"Users\":[\"${USER_NAME}\"]}}" \
  --execution-role-arn "arn:aws:iam::${ACCOUNT_ID}:role/${ROLE}" \
  --approval-model AUTOMATIC --subscribers "$sub" >/dev/null && echo "budget action created" || echo "budget action not created (it may already exist: aws budgets describe-budget-actions-for-budget ...)"

aws budgets describe-budgets --account-id "$ACCOUNT_ID" \
  --query "Budgets[?BudgetName=='${PROJECT}-monthly'].[BudgetName,BudgetLimit.Amount]" --output table
echo "Done. Check $ALERT_EMAIL for a subscription email if AWS asks you to confirm."
echo "If the action ever fires: IAM console -> Users -> $USER_NAME -> detach ${PROJECT}-budget-deny-ec2 to launch again."
