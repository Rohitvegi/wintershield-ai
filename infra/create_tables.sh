#!/usr/bin/env bash
# Creates the 3 WinterShield DynamoDB tables (pay-per-request, almost free at hackathon scale).
# Run in AWS CloudShell (the >_ icon at the top of the AWS console), region Mumbai.
# Safe to run again: tables that already exist are skipped.
set -euo pipefail
REGION=ap-south-1

for TABLE in connections timetable journeys; do
  if aws dynamodb describe-table --table-name "$TABLE" --region "$REGION" > /dev/null 2>&1; then
    echo "Exists  $TABLE"
    continue
  fi
  aws dynamodb create-table \
    --table-name "$TABLE" \
    --attribute-definitions AttributeName=pk,AttributeType=S \
    --key-schema AttributeName=pk,KeyType=HASH \
    --billing-mode PAY_PER_REQUEST \
    --region "$REGION" > /dev/null
  echo "Created $TABLE"
done

aws dynamodb list-tables --region "$REGION"
