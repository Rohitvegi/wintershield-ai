# WinterShield AI — Complete System Architecture

**Mode:** Local-First Modular Monolith (Python, FastAPI, SQLite, React + Vite + Tailwind CSS)  
**Core Formula:**  
`Connection Margin = Connecting Train Departure - Predicted Incoming Train Arrival - Estimated Transfer Time`

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    User["Passenger (React + Vite + Tailwind)"] -->|"REST API (JSON)"| API["FastAPI Backend (Modular Monolith)"]
    API --> JM["Journey Management"]
    API --> DR["Data Reliability & Validation"]
    API --> ML["ML Inference (Delay, Fog, Anomaly)"]
    API --> TE["Transfer-Time Estimator"]
    API --> CR["Connection Risk Engine"]
    API --> AR["Alternative Train Recommender"]
    API --> MON["Journey Monitor & Alerts"]
    API --> DB[("SQLite (App State)")]
    ML --> FS[("Local Filesystem (Models & Datasets)")]
```

## 2. Data Acquisition & Data Engineering Architecture

```mermaid
flowchart LR
    R_SRC["Railway Sources (RSTGCN / HF Parquet / Timetables)"] --> R_ING["Railway Ingestion"]
    W_SRC["Weather Sources (Open-Meteo / NOAA ISD)"] --> W_ING["Weather Ingestion"]
    R_ING --> RAW[("datasets/raw/")]
    W_ING --> RAW
    RAW --> VAL["Validation & Provenance Tagging"]
    VAL --> ALIGN["Temporal & Station Alignment"]
    ALIGN --> PROC[("datasets/processed/")]
```

## 3. Machine Learning Architecture

```mermaid
flowchart TB
    PROC[("Processed Datasets")] --> SPLIT["Time-Based Train/Test Split"]
    SPLIT --> M1["Railway Delay Model (XGBoost / RF / Linear)"]
    SPLIT --> M2["Fog Risk Model / Heuristic"]
    SPLIT --> M3["Weather Anomaly Detector (Isolation Forest / Z-Score)"]
    M1 --> ART[("Saved Models (.joblib / .pkl)")]
    M2 --> ART
    M3 --> ART
    ART --> INF["FastAPI ML Inference Service"]
```

## 4. Railway Delay Prediction Data Flow

```mermaid
flowchart LR
    IN["Train ID + Station + Date + Weather"] --> FEAT["Feature Builder (Historical Delay, Distance, Time, Weather)"]
    FEAT --> MODEL["Delay Regressor"]
    MODEL --> OUT["Predicted Delay (min) + Predicted Arrival + Uncertainty"]
```

## 5. Fog Prediction & Weather Anomaly Detection Architecture

```mermaid
flowchart TB
    W["Weather Observation"] --> RANGE["Physical Range & Rolling Z-Score"]
    RANGE --> IF["Isolation Forest"]
    IF -->|"Reliable"| FOG["Fog Risk Model / Proxy"]
    IF -->|"Anomalous"| FLAG["Flag Anomaly + Lower Confidence"]
    FOG --> OUT["Fog Risk Category + Confidence"]
```

## 6. Station Transfer-Time Estimation Architecture

```mermaid
flowchart LR
    ST["Connecting Station + Platforms (if known)"] --> LOOKUP{"Platform Layout Available?"}
    LOOKUP -->|"Yes"| DIST["Platform Distance Calculation"]
    LOOKUP -->|"No"| DEF["Documented Station-Level Default (e.g. 15 min)"]
    DIST --> OUT["Estimated Transfer Time + Method + Uncertainty"]
    DEF --> OUT
```

## 7. Connection Risk Assessment Architecture

```mermaid
flowchart LR
    PA["Predicted Arrival (Train A)"] --> CALC["Margin = Dep(B) - Arr(A) - Transfer"]
    DEP["Scheduled Departure (Train B)"] --> CALC
    TR["Estimated Transfer Time"] --> CALC
    REL["Data Reliability & Uncertainty"] --> CAT["Risk Category (Comfortable / Tight / High-Risk / Missed)"]
    CALC --> CAT
```

## 8. Alternative Train Recommendation Architecture

```mermaid
flowchart LR
    MISS["Connection Tight / Missed"] --> SEARCH["Query Timetable from Connecting Station"]
    SEARCH --> FILTER["Filter: Departure >= Predicted Arrival + Transfer"]
    FILTER --> RANK["Rank by Feasibility, Wait Time, Duration"]
    RANK --> OUT["Ranked Timetable Alternatives (Unconfirmed Seats)"]
```

## 9. Backend & Frontend Application Architecture

```mermaid
flowchart LR
    FE["React + Vite + Tailwind (10 Screens)"] <-->|"HTTP/JSON"| BE["FastAPI Routers"]
    BE --> SVC["Domain Services (Journey, ML, Risk, Alternatives, Monitor)"]
    SVC --> DB[("SQLite")]
    SVC --> MODELS[("Local .joblib Models")]
```

## 10. Database & Local Storage Architecture

```mermaid
flowchart TB
    SQL[("SQLite: journeys, trains, stations, predictions, assessments, alerts")]
    FS[("Local Filesystem: datasets/raw, datasets/processed, ml/saved_models, research/")]
```

## 11. Complete End-to-End Passenger Journey Workflow

```mermaid
sequenceDiagram
    participant P as Passenger
    participant UI as React Frontend
    participant API as FastAPI Backend
    participant ML as ML & Risk Engines
    participant DB as SQLite
    P->>UI: Enter Train A, Train B, Station, Date
    UI->>API: POST /api/journeys
    API->>ML: Validate Data -> Predict Delay -> Estimate Transfer -> Compute Margin
    ML-->>API: Risk Assessment + Alternatives (if missed)
    API->>DB: Save Journey, Assessment & Alerts
    API-->>UI: Return Full Assessment & Explanation
    UI-->>P: Display Connection Status & Actionable Next Steps
```

## 12. Historical Fog Replay & Simulation Architecture

```mermaid
flowchart LR
    HIST[("Historical Weather + Railway Archive")] --> REPLAY["Replay Controller (Timestamp Stepper)"]
    REPLAY --> TAG["Tag: OBSERVED / PREDICTED / SIMULATED"]
    TAG --> RISK["Connection Risk Engine"]
    RISK --> UI["Dashboard Replay View"]
```

## 13. Optional Future AWS Deployment Architecture

```mermaid
flowchart TB
    U["Passenger"] --> EC2["Amazon EC2 (FastAPI + React)"]
    EC2 --> DDB[("Amazon DynamoDB")]
    EC2 --> S3[("Amazon S3 (Datasets & Models)")]
    EB["AWS EventBridge"] --> LMB["AWS Lambda (Scheduled Monitor)"]
    LMB --> DDB
    LMB --> SNS["Amazon SNS (Alerts)"]
    EC2 -.->|"Optional Explanation"| BR["Amazon Bedrock"]
```

---

## 14. Recommended API Endpoints

- `POST /api/journeys` — Register a passenger journey & run initial assessment
- `GET /api/journeys/{id}` — Get journey status, margin, and explanation
- `POST /api/journeys/{id}/refresh` — Re-evaluate with latest updates
- `GET /api/trains/search` — Search trains and schedules
- `GET /api/weather/current` — Get weather + anomaly status for a station
- `GET /api/alternatives` — Search feasible alternative trains
- `GET /api/alerts` — List journey alerts
- `GET /api/health` — System & data reliability status
