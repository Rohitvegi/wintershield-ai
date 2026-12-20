#!/usr/bin/env bash
# Deploys the risk engine: IAM role -> Lambda (wintershield-assess) -> HTTP API
#   POST /assess, POST /plan, POST /rescue, GET /connections, GET /stations, GET /route, GET /health
# Run in AWS CloudShell, region Mumbai. Safe to run again: later runs upload the latest code.
#
#   git clone https://github.com/Rohitvegi/wintershield-ai.git && cd wintershield-ai
#   bash infra/create_tables.sh && python3 infra/load_data.py     # (or --sample)
#   bash infra/deploy_api.sh
#
# Optional, set before running:
#   BUDGET_EMAIL=you@example.com     email when spending passes $4 of a $5 monthly budget
#   BEDROCK_MODEL_ID=<model or inference-profile id>   Bedrock rewrites the explanation
#                                    (enable that model in Bedrock > Model access first)
set -euo pipefail
REGION=ap-south-1
FN=wintershield-assess
ROLE=wintershield-assess-role
API=wintershield-api
ROUTES=("POST /assess" "POST /plan" "POST /rescue" "POST /tickets/parse" "POST /replay/start" "POST /replay/step" "GET /replay/scenarios" "GET /connections" "GET /stations" "GET /route" "GET /models" "GET /health")
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
echo "AWS account $ACCOUNT, region $REGION"

# 1. Package the code + pan-India network & calibrated route model (falls back cleanly when LightGBM/PyMuPDF layers aren't attached)
rm -f /tmp/assess.zip
(cd "$HERE/backend/assess" && zip -q /tmp/assess.zip lambda_function.py risk.py data.py fog.py explain.py route_predict.py ensemble_infer.py replay.py ticket_ocr.py)
for extra in route_stops.csv route_model.json network.db replay_scenarios.json; do
  if [ -f "$HERE/datasets/processed/$extra" ]; then
    (cd "$HERE/datasets/processed" && zip -q /tmp/assess.zip "$extra")
  fi
done
[ -f "$HERE/code/ml/evaluation/eval_report.json" ] && (cd "$HERE/code/ml/evaluation" && zip -q /tmp/assess.zip eval_report.json)
[ -f "$HERE/trained_models/wintershield_fog_delay_v1/evaluation/model_comparison_metrics.csv" ] && (cd "$HERE/trained_models/wintershield_fog_delay_v1/evaluation" && zip -q /tmp/assess.zip model_comparison_metrics.csv)
[ -f "$HERE/trained_models/wintershield_fog_delay_v1/models/ensemble_meta.json" ] && (cd "$HERE/trained_models/wintershield_fog_delay_v1/models" && zip -q /tmp/assess.zip ensemble_meta.json)
echo "Packaged backend/assess"

# 2. IAM role the Lambda runs as (logs + read DynamoDB [+ Bedrock])
if ! aws iam get-role --role-name "$ROLE" > /dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE" --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}' > /dev/null
  aws iam attach-role-policy --role-name "$ROLE" --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
  aws iam attach-role-policy --role-name "$ROLE" --policy-arn arn:aws:iam::aws:policy/AmazonDynamoDBReadOnlyAccess
  echo "Created role $ROLE"
fi
if [ -n "${BEDROCK_MODEL_ID:-}" ]; then
  aws iam put-role-policy --role-name "$ROLE" --policy-name bedrock-invoke --policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":["bedrock:InvokeModel"],"Resource":"*"}]}'
fi
ROLE_ARN="arn:aws:iam::$ACCOUNT:role/$ROLE"
ENV="{\"Variables\":{\"DATA_SOURCE\":\"dynamodb\",\"BEDROCK_MODEL_ID\":\"${BEDROCK_MODEL_ID:-}\"}}"

# 3. Lambda: create, or update code + settings if it already exists
if aws lambda get-function --function-name "$FN" --region "$REGION" > /dev/null 2>&1; then
  aws lambda update-function-configuration --function-name "$FN" --environment "$ENV" \
    --timeout 30 --memory-size 512 --region "$REGION" > /dev/null
  aws lambda wait function-updated-v2 --function-name "$FN" --region "$REGION"
  aws lambda update-function-code --function-name "$FN" --zip-file fileb:///tmp/assess.zip --region "$REGION" > /dev/null
  aws lambda wait function-updated-v2 --function-name "$FN" --region "$REGION"
  echo "Updated Lambda $FN"
else
  for i in 1 2 3 4 5 6; do   # a new role takes a few seconds before Lambda accepts it
    if aws lambda create-function --function-name "$FN" --runtime python3.12 \
         --handler lambda_function.lambda_handler --role "$ROLE_ARN" \
         --zip-file fileb:///tmp/assess.zip --timeout 30 --memory-size 512 \
         --environment "$ENV" --region "$REGION" > /dev/null 2>&1; then break; fi
    [ "$i" = 6 ] && { echo "Could not create the Lambda"; exit 1; }
    echo "Role not ready yet, retrying in 10 s..."; sleep 10
  done
  aws lambda wait function-active-v2 --function-name "$FN" --region "$REGION"
  echo "Created Lambda $FN"
fi
FN_ARN="arn:aws:lambda:$REGION:$ACCOUNT:function:$FN"

# 4. HTTP API + routes
CORS='{"AllowOrigins":["*"],"AllowMethods":["GET","POST","OPTIONS"],"AllowHeaders":["content-type"]}'
API_ID=$(aws apigatewayv2 get-apis --region "$REGION" --query "Items[?Name=='$API'].ApiId | [0]" --output text)
if [ "$API_ID" = "None" ] || [ -z "$API_ID" ]; then
  API_ID=$(aws apigatewayv2 create-api --name "$API" --protocol-type HTTP \
    --route-key "POST /assess" --target "$FN_ARN" --cors-configuration "$CORS" \
    --region "$REGION" --query ApiId --output text)
  echo "Created HTTP API $API ($API_ID)"
else
  aws apigatewayv2 update-api --api-id "$API_ID" --cors-configuration "$CORS" --region "$REGION" > /dev/null
fi
INTEGRATION=$(aws apigatewayv2 get-integrations --api-id "$API_ID" --region "$REGION" \
  --query "Items[?IntegrationUri=='$FN_ARN'].IntegrationId | [0]" --output text)
if [ "$INTEGRATION" = "None" ] || [ -z "$INTEGRATION" ]; then
  INTEGRATION=$(aws apigatewayv2 create-integration --api-id "$API_ID" --integration-type AWS_PROXY \
    --integration-uri "$FN_ARN" --payload-format-version 2.0 --region "$REGION" --query IntegrationId --output text)
fi
EXISTING=$(aws apigatewayv2 get-routes --api-id "$API_ID" --region "$REGION" --query "Items[].RouteKey" --output text)
for R in "${ROUTES[@]}"; do
  if ! grep -qF "$R" <<< "$EXISTING"; then
    aws apigatewayv2 create-route --api-id "$API_ID" --route-key "$R" \
      --target "integrations/$INTEGRATION" --region "$REGION" > /dev/null
    echo "Added route $R"
  fi
done
aws lambda add-permission --function-name "$FN" --statement-id apigw-invoke-all \
  --action lambda:InvokeFunction --principal apigateway.amazonaws.com \
  --source-arn "arn:aws:execute-api:$REGION:$ACCOUNT:$API_ID/*/*/*" \
  --region "$REGION" > /dev/null 2>&1 || true
BASE="$(aws apigatewayv2 get-api --api-id "$API_ID" --region "$REGION" --query ApiEndpoint --output text)"

# 5. Optional budget alert
if [ -n "${BUDGET_EMAIL:-}" ]; then
  aws budgets create-budget --account-id "$ACCOUNT" \
    --budget '{"BudgetName":"wintershield-5usd","BudgetLimit":{"Amount":"5","Unit":"USD"},"TimeUnit":"MONTHLY","BudgetType":"COST"}' \
    --notifications-with-subscribers '[{"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":80,"ThresholdType":"PERCENTAGE"},"Subscribers":[{"SubscriptionType":"EMAIL","Address":"'"$BUDGET_EMAIL"'"}]}]' \
    > /dev/null 2>&1 && echo "Budget alert set for $BUDGET_EMAIL" || echo "Budget already exists (skipped)"
fi

# 6. Smoke test
sleep 3
echo
echo "GET $BASE/health"
curl -s "$BASE/health"; echo
FIRST=$(curl -s "$BASE/connections" | python3 -c 'import json,sys; c=json.load(sys.stdin)["connections"]; print(c[0]["trainA"], c[0]["trainB"]) if c else print("")')
if [ -n "$FIRST" ]; then
  read -r A B <<< "$FIRST"
  echo "POST $BASE/assess  ($A -> $B)"
  curl -s -X POST "$BASE/assess" -H 'content-type: application/json' \
    -d "{\"trainA\":\"$A\",\"trainB\":\"$B\",\"date\":\"$(date -d tomorrow +%F)\"}" | head -c 400; echo
else
  echo "No connections in DynamoDB yet: run python3 infra/load_data.py (or --sample)"
fi
echo "$BASE" > /tmp/wintershield_api_url
echo
echo "API base URL: $BASE"
echo "Next: bash infra/deploy_frontend.sh   (puts the web app on Amplify using this URL)"
