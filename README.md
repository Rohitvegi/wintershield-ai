# WinterShield AI

**Fog-aware Indian Railways journey planner, delayed-train rescue engine, and connection-protection assistant.**  
Built for **AWS Winter Hacks 2026 (WeMakeDevs × AWS)**.

WinterShield AI covers **11,002 Indian Railways trains** and **8,598 stations** with **time-shifted Open-Meteo route weather forecasts**. Instead of checking weather only at one station or requiring manual delay entry, it walks every train's route stop-by-stop, queries the weather forecast for each upcoming station **at the future hour the train is projected to reach it**, models fog slowdowns alongside express delay recovery, and ranks direct trains, multi-train interchanges, and mid-journey switches in **English and Hindi**.

---

## Core Features

1. **Find Trains (Source → Destination) — Zero Manual Entry (`POST /plan`)**
   - Enter only **Source**, **Destination**, and **Journey Date** across all `8,598` stations.
   - Evaluates **direct trains** and **1-hop multi-train interchanges via any shared Indian hub station** (`15–240 min` transfer window).
   - Predicts expected (`P50`) and worst-case (`P85`) arrival delays, foggy stops count, minimum route visibility, recovered vs. weather-lost minutes, and an expandable station-by-station timeline.

2. **Rescue Delayed Train (`POST /rescue`)**
   - Already on (or booked on) a delayed train? Enter your **train number**, **destination**, **optional current station**, and **current delay**.
   - Simulates staying on board vs. switching to any faster/connecting train at every upcoming intermediate station along your route, ranked by **minutes saved**.

3. **Check Specific Connection (`POST /assess`)**
   - Evaluates a specific **Train A → Train B** transfer at Kanpur Central (`CNB`) using both last winter's observed connection failure rates (`131` pairs in `datasets/processed/connections.csv`) and live route weather lookahead.
   - Returns **Comfortable · Tight · High risk · Likely to miss**, time to spare (`P50` & `P85`), back-up trains to the same destination, and English/Hindi explanations (template + optional Amazon Bedrock rewrite with strict numeric verification).

4. **Historical Fog Journey Replay (`GET /replay/scenarios`, `POST /replay/start`, `POST /replay/step`)**
   - Step station-by-station through real December 2025 dense-fog journeys approaching `CNB` (`datasets/processed/replay_scenarios.json`), re-anchoring on each observed arrival delay and dynamically updating downstream delay and connection margins.

5. **Ticket PDF / SMS Auto-Fill (`POST /tickets/parse`)**
   - Extracts train number, source, destination, date, class, and masked PNR (zero PII stored) from digital IRCTC PDFs (`pymupdf`) or pasted confirmation SMS text, then auto-fills **Find Trains** or **Rescue**.

6. **Models & SHAP Intelligence (`GET /models`) & Interactive Corridor Map**
   - Evaluates predictions with **LightGBM Ensemble v1** (`trained_models/wintershield_fog_delay_v1/`, achieving **`25.83 min`** Dec 2026 multi-stop rollout MAE with pure-Python `route_model.json` fallback) alongside SHAP driver plots and out-of-time comparisons.
   - Every expanded train timeline renders an interactive **Leaflet** dark-tile fog visibility map + **Recharts** speed/delay profile chart across stops.

---

## How the Prediction Model Works

1. **All-India Railway Network (`datasets/processed/network.db`):**
   - Built from `20,960,701` Indian Railways running records (`2025-02-08` to `2026-10-31`) filtered through journey-quality checks (exact deduplication, `completed` status, modal canonical routes to exclude one-off diversions, reversed-timestamp removal, and `|step jump| < 120 min` anomaly gating while retaining genuine extreme delays).
   - Stores `11,002` trains with priority tiers (`PREMIUM` e.g. Rajdhani/Shatabdi/Vande Bharat, `EXPRESS`, `LOCAL`), `8,598` station coordinates, `215,042` canonical stops, `29,688` segment priors, and `126,577` train-segment priors.

2. **Time-Shifted Weather Lookahead (`backend/assess/fog.py`):**
   - Calls Open-Meteo's live 16-day hourly Forecast API in batched multi-coordinate requests across all upcoming route stations.
   - At each stop $S_k$, looks up `visibility_m`, `relative_humidity_2m`, `temperature_2m`, `wind_speed_10m`, and `precipitation` for the **projected arrival hour** $\hat{t}_k = \text{sched\_arr}_k + \text{accumulated\_delay}$.

3. **Speed Drag & Delay Recovery (`code/ml/training/train_segment_model.py`):**
   - Trained on `101,991` winter 2025–26 segments (`99.5%` matched with Open-Meteo historical arrival-hour weather).
   - Real-data analysis confirmed both physical effects: median speed drops from `46.32 km/h` (`> 5 km` clear) to `39.75 km/h` (`< 200 m` dense fog), while late trains on clear final stretches (`75–100%` of route) recover delay on `38.8%` of segments vs. `17.1%` in early-route fog.
   - Exports both `HistGradientBoostingRegressor` quantile models (`segment_models.joblib`) and a zero-dependency pure-Python artifact (`datasets/processed/route_model.json`) for fast local and AWS Lambda execution.

### Out-of-Time Evaluation (December 2026 — `884` Multi-Stop Journeys to `CNB`)

| Method | MAE (min) | Within 15 min |
| :--- | :---: | :---: |
| Timetable baseline (0 delay) | `42.57` | — |
| Single-station `CNB` winter median | `41.07` | `35.2%` |
| Carry-forward current delay | `30.98` | `40.5%` |
| **Compact Pure-Python Route Rollout** (fallback engine) | **`29.24`** | **`39.9%`** |
| **GBDT Route Rollout** (`code/ml/`) | **`28.35`** | **`41.7%`** |
| **LightGBM Ensemble v1 Route Rollout** (primary runtime engine) | **`25.83`** | — |

Segment-level December 2026 MAE: **`9.16 min`** vs. prior-only `9.64 min` (`P85` coverage `82.7%`). See [`code/ml/evaluation/eval_report.json`](code/ml/evaluation/eval_report.json).

---

## API Endpoints

Served by [`backend/local_server.py`](backend/local_server.py) (local) and AWS API Gateway + Lambda ([`backend/assess/lambda_function.py`](backend/assess/lambda_function.py)):

| Route | Purpose |
| :--- | :--- |
| `GET /health` | Health check and active data source (`processed`, `sample`, or `dynamodb`) |
| `GET /stations?q=` | Search all `8,598` stations by code or name |
| `GET /connections?station=CNB` | List recorded transfer pairs at a junction |
| `GET /route?trainA=&station=` | Ordered stops for a train (full route or upstream of `station`) |
| `GET /models` | Combined benchmark metrics (`eval_report.json` + Stacked Ensemble v1) |
| `GET /replay/scenarios` | List historical December 2025 dense-fog `CNB` replay scenarios |
| `POST /replay/start` | Initialize a station-by-station replay session (`{scenarioId}`) |
| `POST /replay/step` | Advance one station stop with observed delay re-anchoring (`{sessionId}`) |
| `POST /tickets/parse` | Parse IRCTC PDF (`contentBase64`) or SMS `text` into journey fields (PNR masked) |
| `POST /plan` | Find direct & 1-hop interchange trains for `{source, destination, date}` |
| `POST /rescue` | Find mid-journey switches for `{trainA, destination, date, currentStation?, currentDelayMin?}` |
| `POST /assess` | Connection feasibility for `{trainA, trainB, date, transferMin?, currentStation?, currentDelayA?}` |

---

## Repository Structure

```text
frontend/                    React 19 + Vite 7 + Tailwind 4 bilingual (EN/HI) web app
backend/
  local_server.py            Standard-library HTTP server mirroring API Gateway (port 8787)
  assess/
    lambda_function.py       HTTP router and connection assessment handler
    route_predict.py         Pan-India route rollout, 1-hop interchange, and rescue engine
    ensemble_infer.py        LightGBM + P90 quantile inference adapter (with prior-model fallback)
    replay.py                Historical December 2025 dense-fog step-by-step replay simulator
    ticket_ocr.py            IRCTC PDF / text / image ticket parser (PNR-masked)
    fog.py                   Open-Meteo batched hourly route weather & CNB fog forecast
    data.py                  SQLite (network.db), CSV, and DynamoDB data access
    risk.py                  Overnight margin and risk status rules
    explain.py               English/Hindi templates + optional Amazon Bedrock rewrite
    test_assess.py           Offline unit & integration test suite
code/
  ml/training/train_segment_model.py   Quantile GBDT training & Dec 2026 rollout benchmark
  ml_fog_delay/                        Stacked Ensemble (LightGBM + XGBoost + Causal GRU) training & forecast
  preprocessing_pipeline/              Modular journey-quality preprocessing package
trained_models/wintershield_fog_delay_v1/  Ensemble evaluation metrics & SHAP plots
datasets/
  scripts/                   build_dataset.py, build_segments.py, build_india_network.py, make_sample.py
  processed/                 network.db, route_model.json, route_stops.csv, stations_coords.csv, timetable.csv, connections.csv, fog_days.csv
  sample/                    SIMULATED tables for offline testing
  metadata/                  Dataset inventory and data quality notes
infra/                       AWS CloudShell scripts (DynamoDB, Lambda/HTTP API, Amplify, Budgets)
docs/                        Problem definition, architecture docs, and diagrams
research/                    Literature review and RSTGCN reference paper
```

---

## Run Locally

Requires **Python 3.10+** and **Node.js 20+**.

```powershell
# 1. Start the backend API (no third-party packages required for serving)
python backend/local_server.py          # http://127.0.0.1:8787

# 2. In a second terminal, start the React frontend
cd frontend
npm install
npm run dev                             # open http://localhost:5173
```

Run backend verification tests:
```powershell
python backend/assess/test_assess.py
```

---

## Rebuild Datasets & Retrain ML (Optional)

```powershell
pip install -r datasets/scripts/requirements.txt
python datasets/scripts/build_dataset.py
python datasets/scripts/build_segments.py
python datasets/scripts/build_india_network.py
python code/ml/training/train_segment_model.py
```

---

## Deploy to AWS (Region `ap-south-1`, Mumbai)

Run in **AWS CloudShell**:

```bash
git clone https://github.com/Rohitvegi/wintershield-ai.git && cd wintershield-ai
bash infra/create_tables.sh                          # Creates DynamoDB tables
python3 infra/load_data.py                           # Loads real CSVs into DynamoDB
BUDGET_EMAIL=you@example.com bash infra/deploy_api.sh # Packages Lambda (incl. network.db) + HTTP API
bash infra/deploy_frontend.sh                        # Builds & publishes web app on AWS Amplify
```

To enable optional Amazon Bedrock natural-language explanations, grant model access in Bedrock and pass `BEDROCK_MODEL_ID=<model-id>` to `deploy_api.sh`.

---



## Data Credits & Acknowledgments

- **Train running records:** [pjay-in/indian-railways-delays](https://huggingface.co/datasets/pjay-in/indian-railways-delays) (CC-BY-4.0; Kaggle subset by rxydenxd, MIT).
- **Station coordinates:** [DataMeet Indian Railways](https://github.com/datameet/railways) `stations.json`.
- **Weather & visibility:** [Open-Meteo](https://open-meteo.com) Forecast & Historical Forecast APIs (CC-BY-4.0) and NOAA Integrated Surface Database (ISD).
- **Background research:** [RSTGCN](https://github.com/KoyenaChowdhury/RSTGCN).
- **AI coding tools used:** Claude and Gemini coding assistants (disclosed per hackathon guidelines).

## License

MIT — see [LICENSE](LICENSE).
