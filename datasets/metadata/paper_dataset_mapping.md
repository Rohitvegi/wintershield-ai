# WinterShield AI — Research Paper & Dataset Mapping

This document maps each collected research paper to the dataset(s) used in the study, along with additional open datasets available for local development.

## 1. Research Papers & Corresponding Datasets

| Research Paper | Paper Link | Corresponding Dataset Used | Dataset Availability | Dataset Link / Source |
| :--- | :--- | :--- | :--- | :--- |
| **RSTGCN: Railway-centric Spatio-Temporal Graph Convolutional Network for Train Delay Prediction** | [Local PDF](../../research/papers/RSTGCN%20Railway-centric%20Spatio-Temporal%20Graph%20Convolutional%20Network%20for%20Train%20Delay%20Prediction.pdf) / [arXiv](https://arxiv.org/pdf/2510.01262) | Indian Railway Network (IRN) Sept 2024 Operational Dataset (4,735 stations, 3,892 trains) | Available (GitHub) | [KoyenaChowdhury/RSTGCN](https://github.com/KoyenaChowdhury/RSTGCN) |
| **Machine Learning Approach in the Prediction of Fog: An Early Warning System** | [MAUSAM Journal](https://mausamjournal.imd.gov.in/index.php/MAUSAM/article/view/5919) (`DOI: 10.54302/mausam.v75i4.5919`) | Synoptic Meteorological Data (Patna Airport / Indo-Gangetic Plains) | Restricted (IMD / Airport synoptic records) | Use [NOAA ISD](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) as open visibility alternative |
| **Data-driven fog forecasting for the Indo-Gangetic Plains** | [Current Science DOI](https://doi.org/10.18520/cs/v129/i6/502-512) | IGP Regional Fog Observatories & INSAT-3D Satellite Time-Series | Restricted (IIT Kanpur / INSAT-3D) | Use [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) + [NOAA ISD](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) locally |
| **Train Delay Estimation in Indian Railways by Including Weather Factors Through Machine Learning Techniques** | [Bentham Science DOI](https://doi.org/10.2174/2666255813666190912095739) | Indian Railways Historical Delay + Weather Data | Not publicly bundled | Replicate using [Mangesh-07/indian-railways-delays](https://huggingface.co/datasets/Mangesh-07/indian-railways-delays) + [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) |
| **Train Delay Prediction using Machine Learning** | [IJEAT DOI](https://doi.org/10.35940/ijeat.A2088.129219) | Indian Railways Train Running History | Not publicly bundled | Replicate using [Mangesh-07/indian-railways-delays](https://huggingface.co/datasets/Mangesh-07/indian-railways-delays) |
| **Train Delay Prediction System in India Using Machine Learning Techniques** | [IARJSET DOI](https://doi.org/10.17148/IARJSET.2021.8325) | Indian Railways Operational Delay Records | Not publicly bundled | Replicate using [Mangesh-07/indian-railways-delays](https://huggingface.co/datasets/Mangesh-07/indian-railways-delays) |

---

## 2. Additional Open Datasets (Recommended for WinterShield AI)

| Dataset Name | Domain | Format / Access | Coverage | Observations vs. Model | Link |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Mangesh-07/indian-railways-delays** | Railway | Parquet (Hugging Face `datasets`) | Indian Railways tracking & delays | Observed tracking records | [Hugging Face](https://huggingface.co/datasets/Mangesh-07/indian-railways-delays) |
| **prabh21243343/indian-railways-delays** | Railway | Parquet (Hugging Face `datasets`) | Large-scale Indian Railways delay history | Observed tracking records | [Hugging Face](https://huggingface.co/datasets/prabh21243343/indian-railways-delays) |
| **yadavsaurabh/indian-railways-runs** | Railway | Hugging Face `datasets` | Train runs & operational status | Observed tracking records | [Hugging Face](https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs) |
| **Open-Meteo Historical Weather API** | Weather | REST API (JSON/CSV, no key) | Global hourly weather | Model-derived reanalysis (no human visibility label) | [Open-Meteo Docs](https://open-meteo.com/en/docs/historical-weather-api) |
| **NOAA Integrated Surface Database (ISD)** | Weather | CSV (HTTPS / AWS Open Data) | Global surface stations | Actual station visibility & weather codes | [NOAA ISD](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) |
