#!/usr/bin/env bash
# Deploys the risk engine: IAM role -> Lambda (wintershield-assess) -> HTTP API with POST /assess.
# Run in AWS CloudShell, region Mumbai. Safe to run again: later runs just upload the latest code.
#
#   git clone https://github.com/namruthtej-123/hackathon_amazon.git
#   cd hackathon_amazon
#   BUDGET_EMAIL=you@example.com bash infra/deploy_api.sh   # BUDGET_EMAIL is optional, once only
#
set -euo pipefail
REGION=ap-south-1
FN=wintershield-assess
ROLE=wintershield-assess-role
API=wintershield-api
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
echo "AWS account $ACCOUNT, region $REGION"

# 1. Package the code
rm -f /tmp/assess.zip
(cd "$HERE/backend/assess" && zip -q /tmp/assess.zip lambda_function.py risk.py)
echo "Packaged backend/assess"

# 2. IAM role the Lambda runs as (logs + read DynamoDB)
if ! aws iam get-role --role-name "$ROLE" > /dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE" --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}' > /dev/null
  aws iam attach-role-policy --role-name "$ROLE" --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
  aws iam attach-role-policy --role-name "$ROLE" --policy-arn arn:aws:iam::aws:policy/AmazonDynamoDBReadOnlyAccess
  echo "Created role $ROLE"
fi
ROLE_ARN="arn:aws:iam::$ACCOUNT:role/$ROLE"

# 3. Lambda: create, or update the code if it already exists
if aws lambda get-function --function-name "$FN" --region "$REGION" > /dev/null 2>&1; then
  aws lambda update-function-code --function-name "$FN" --zip-file fileb:///tmp/assess.zip --region "$REGION" > /dev/null
  aws lambda wait function-updated-v2 --function-name "$FN" --region "$REGION"
  echo "Updated Lambda $FN"
else
  for i in 1 2 3 4 5 6; do   # a new role takes a few seconds before Lambda accepts it
    if aws lambda create-function --function-name "$FN" --runtime python3.12 \
         --handler lambda_function.lambda_handler --role "$ROLE_ARN" \
         --zip-file fileb:///tmp/assess.zip --timeout 10 --memory-size 256 \
         --region "$REGION" > /dev/null 2>&1; then break; fi
    [ "$i" = 6 ] && { echo "Could not create the Lambda"; exit 1; }
    echo "Role not ready yet, retrying in 10 s..."; sleep 10
  done
  aws lambda wait function-active-v2 --function-name "$FN" --region "$REGION"
  echo "Created Lambda $FN"
fi
FN_ARN="arn:aws:lambda:$REGION:$ACCOUNT:function:$FN"

# 4. HTTP API with one route, POST /assess, and CORS for the web app
API_ID=$(aws apigatewayv2 get-apis --region "$REGION" --query "Items[?Name=='$API'].ApiId | [0]" --output text)
if [ "$API_ID" = "None" ] || [ -z "$API_ID" ]; then
  API_ID=$(aws apigatewayv2 create-api --name "$API" --protocol-type HTTP \
    --route-key "POST /assess" --target "$FN_ARN" \
    --cors-configuration '{"AllowOrigins":["*"],"AllowMethods":["POST","OPTIONS"],"AllowHeaders":["content-type"]}' \
    --region "$REGION" --query ApiId --output text)
  echo "Created HTTP API $API ($API_ID)"
fi
aws lambda add-permission --function-name "$FN" --statement-id apigw-invoke \
  --action lambda:InvokeFunction --principal apigateway.amazonaws.com \
  --source-arn "arn:aws:execute-api:$REGION:$ACCOUNT:$API_ID/*/*/assess" \
  --region "$REGION" > /dev/null 2>&1 || true
URL="$(aws apigatewayv2 get-api --api-id "$API_ID" --region "$REGION" --query ApiEndpoint --output text)/assess"

# 5. Optional: email when spending passes $4 of a $5 monthly budget
if [ -n "${BUDGET_EMAIL:-}" ]; then
  aws budgets create-budget --account-id "$ACCOUNT" \
    --budget '{"BudgetName":"wintershield-5usd","BudgetLimit":{"Amount":"5","Unit":"USD"},"TimeUnit":"MONTHLY","BudgetType":"COST"}' \
    --notifications-with-subscribers '[{"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":80,"ThresholdType":"PERCENTAGE"},"Subscribers":[{"SubscriptionType":"EMAIL","Address":"'"$BUDGET_EMAIL"'"}]}]' \
    > /dev/null 2>&1 && echo "Budget alert set for $BUDGET_EMAIL" || echo "Budget already exists (skipped)"
fi

# 6. Smoke test
echo
echo "Testing $URL"
sleep 3
curl -s -X POST "$URL" -H 'content-type: application/json' \
  -d '{"trainA":"12303","trainB":"12301","station":"CNB","date":"2026-12-18","currentDelayA":20}'
echo
echo
echo "API URL (send this to Vaishnavi): $URL"
