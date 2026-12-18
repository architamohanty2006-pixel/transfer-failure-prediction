# Transfer Failure Prediction Using Machine Learning

## Overview
A machine learning-based system that predicts the probability of transfer failures and provides risk-based decisions through a FastAPI application.

## Key Features
- Exploratory Data Analysis
- Data leakage detection
- Data preprocessing and validation
- Machine learning model training
- Probability calibration
- Cost-based decision-making
- Population Stability Index (PSI) drift detection
- SHAP-based model explainability
- FastAPI prediction endpoint

## Technologies Used
Python, Pandas, NumPy, Scikit-learn, XGBoost, SHAP, FastAPI.

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the API:

```bash
uvicorn main:app --reload
```

Open API documentation:

http://127.0.0.1:8000/docs

## Model Artifact
The trained model and calibration object are stored in `model_artifacts.joblib`.