# Weathera 🌤 | Smart HVAC Energy Optimizer

[![Live Demo](https://img.shields.io/badge/Live-Streamlit%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://weatheraenergyoptimizator.streamlit.app)
[![Case Study](https://img.shields.io/badge/Case_Study-Portfolio-1A1917?style=flat-square)](https://euchawin.vercel.app/projects/weathera)
[![Award](https://img.shields.io/badge/Award-1st%20Place%20AiCE%20Warp%20Camp%202025-10B981?style=flat-square)](https://euchawin.vercel.app/projects/weathera)
[![Python](https://img.shields.io/badge/Python-XGBoost%20%2B%20RF-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](./LICENSE)

> 🏆 **First Place Winner** — AiCE Warp Camp Final Showcase 2025, CMKL University

Weathera is an AI-powered thermostat and HVAC optimization system that predicts and minimizes energy consumption using ensemble Machine Learning. 

This repository demonstrates a complete end-to-end ML pipeline: from raw thermostat sensor data processing and feature engineering to model training and deployment via a modern Streamlit dashboard.

## 🚀 Features

- **Ensemble ML Model**: Combines XGBoost and Random Forest for highly accurate, robust predictions (R² ~ 0.73).
- **Prospective Feature Engineering**: Rigorously engineered to prevent data leakage, ensuring the model only uses data known *before* the prediction interval.
- **Interactive Dashboard**: A sleek, dark-themed glassmorphism Streamlit app featuring Plotly charts.
- **AI Optimization**: Automatically calculates the most efficient heating/cooling setpoints to minimize energy usage based on real-time weather and indoor conditions.

## 📁 Repository Structure

```
Weathera/
├── app/
│   └── weathera_app.py        # Streamlit dashboard and UI
├── data/
│   └── raw/                   # Raw thermostat datasets
├── models/
│   ├── rf_pipeline.pkl        # Serialized Random Forest model + preprocessor
│   └── xgb_pipeline.pkl       # Serialized XGBoost model + preprocessor
├── notebooks/
│   └── 01_eda_and_modeling.ipynb # Data exploration and research notebook
├── src/
│   ├── preprocessing.py       # Data cleaning & feature engineering logic
│   ├── train.py               # Model training and serialization script
│   └── evaluate.py            # Evaluation metrics and CV utilities
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

## 📊 Dataset & Modeling

The model is trained on a dataset of **105,120 rows** representing 5-minute thermostat snapshots across 2023.

### Data Cleaning & Leakage Prevention
During the exploratory data analysis, several critical steps were taken:
1. **Zero-Energy Filtering**: 81% of the dataset represented times when the HVAC was off (0 kWh). We filter these out to focus on predicting energy consumption *when the system is active*.
2. **Leakage Prevention**: Features like `Cool Stage 1 (sec)` and `Heat Stage 1 (sec)` are recorded simultaneously with energy consumption. Using them to predict energy is circular (data leakage). These were excluded to create a true *prospective* model.

### Performance

| Model | MAE (kWh) | RMSE (kWh) | R² |
|-------|-----------|------------|----|
| XGBoost | 0.0357 | 0.0501 | 0.7326 |
| Random Forest | 0.0348 | 0.0517 | 0.7148 |
| **Ensemble (0.6 XGB + 0.4 RF)** | **0.0347** | **0.0497** | **0.7368** |

*Note: Metrics are based on 5-minute intervals. Hourly MAE is approximately 0.4 kWh.*

## ⚙️ Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/Weathera.git
   cd Weathera
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the model (Optional, models are pre-trained):**
   ```bash
   python src/train.py
   ```

4. **Run the Streamlit app:**
   ```bash
   streamlit run app/weathera_app.py
   ```

## 🔮 Future Work

- Time-series specific models (LSTM, Transformers) incorporating temporal lags.
- Real-time model retraining pipeline based on continuous user feedback.
- Deployment via Docker and a cloud provider (AWS/GCP).