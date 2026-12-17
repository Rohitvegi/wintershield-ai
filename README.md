# WinterShield AI

**Will I make my connecting train tonight?** A fog-aware connection checker for train passengers changing at Kanpur Central (CNB). Built for AWS Winter Hacks 2026 (WeMakeDevs x AWS).

> Work in progress. Problem, screenshots and demo video are added by Sunday.

## Team

| Person | Owns |
| --- | --- |
| Rohit Naidu | Team lead, AWS, backend (`backend/assess`, `infra/`) |
| Vaishnavi | Frontend (`frontend/`) |
| Namruth | Data, fog, alerts (`data/`, `backend/monitor`) |
| Keerthana | Station research, README, video (`docs/`) |

## AWS services

Amplify (web app) · API Gateway (`POST /assess`) · Lambda (Python 3.12) · DynamoDB · S3 · Bedrock · EventBridge + SNS (alerts). Region: ap-south-1 (Mumbai).

## Repo layout

```
frontend/          React + Vite + Tailwind
backend/assess/    risk-engine Lambda: lambda_function.py, risk.py
backend/monitor/   alert Lambda
data/scripts/      filtering and stats notebooks
data/processed/    small CSVs loaded into DynamoDB
docs/              architecture, video script, sources
infra/             create_tables.sh (run in AWS CloudShell)
```

## Data sources

- Train delays: [pjay-in/indian-railways-delays](https://huggingface.co/datasets/pjay-in/indian-railways-delays) (cc-by-4.0)
- Past fog days: NOAA Integrated Surface Database (airport visibility)
- Tonight's fog: Open-Meteo forecast API

Every number in the app is labelled OBSERVED, FORECAST, ESTIMATE or SIMULATED.
