#!/usr/bin/env bash
# Builds the web app and publishes it on AWS Amplify Hosting (manual deploy, no Git hookup).
# Run in AWS CloudShell after deploy_api.sh. Safe to run again: each run publishes a new version.
#
#   bash infra/deploy_frontend.sh                  # uses the API URL deploy_api.sh saved
#   API_URL=https://xxxx.execute-api.ap-south-1.amazonaws.com bash infra/deploy_frontend.sh
set -euo pipefail
REGION=ap-south-1
APP=wintershield
BRANCH=main
HERE="$(cd "$(dirname "$0")/.." && pwd)"
API_URL="${API_URL:-$(cat /tmp/wintershield_api_url 2>/dev/null || true)}"
[ -z "$API_URL" ] && { echo "Set API_URL (printed at the end of deploy_api.sh)"; exit 1; }

# 1. Build
cd "$HERE/frontend"
npm ci --no-audit --no-fund --loglevel=error
VITE_API_URL="$API_URL" npm run build
rm -f /tmp/web.zip && (cd dist && zip -qr /tmp/web.zip .)
echo "Built frontend for $API_URL"

# 2. Amplify app + branch
APP_ID=$(aws amplify list-apps --region "$REGION" --query "apps[?name=='$APP'].appId | [0]" --output text)
if [ "$APP_ID" = "None" ] || [ -z "$APP_ID" ]; then
  APP_ID=$(aws amplify create-app --name "$APP" --region "$REGION" --query app.appId --output text)
  echo "Created Amplify app $APP ($APP_ID)"
fi
aws amplify get-branch --app-id "$APP_ID" --branch-name "$BRANCH" --region "$REGION" > /dev/null 2>&1 \
  || aws amplify create-branch --app-id "$APP_ID" --branch-name "$BRANCH" --region "$REGION" > /dev/null

# 3. Upload and publish
read -r JOB URL < <(aws amplify create-deployment --app-id "$APP_ID" --branch-name "$BRANCH" \
  --region "$REGION" --query "[jobId, zipUploadUrl]" --output text)
curl -s -f -X PUT -H "Content-Type: application/zip" --upload-file /tmp/web.zip "$URL"
aws amplify start-deployment --app-id "$APP_ID" --branch-name "$BRANCH" --job-id "$JOB" --region "$REGION" > /dev/null
for i in $(seq 1 30); do
  STATUS=$(aws amplify get-job --app-id "$APP_ID" --branch-name "$BRANCH" --job-id "$JOB" \
    --region "$REGION" --query job.summary.status --output text)
  [ "$STATUS" = "SUCCEED" ] && break
  [ "$STATUS" = "FAILED" ] && { echo "Amplify deployment failed"; exit 1; }
  sleep 5
done
DOMAIN=$(aws amplify get-app --app-id "$APP_ID" --region "$REGION" --query app.defaultDomain --output text)
echo
echo "Web app live: https://$BRANCH.$DOMAIN"
