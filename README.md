# ANN Classification — Diabetes Prediction

## Overview
Artificial Neural Network (ANN) binary classification project using the Pima Indians Diabetes dataset.

## Project Structure
```
ANN_Classification/
├── data/
│   └── diabetes.csv           # Pima Indians Diabetes dataset
├── models/
│   ├── ann_model.keras        # Trained ANN model
│   ├── scaler.pkl             # StandardScaler
│   └── feature_names.pkl      # Feature column names
├── notebooks/
│   └── ANN_Classification.ipynb
├── static/
│   └── css/style.css          # App styling
├── app.py                     # Streamlit frontend
├── train_model.py             # Training script
├── requirements.txt
└── README.md
```

## Dataset
- **Source:** Pima Indians Diabetes Dataset
- **Records:** 768
- **Features:** 8 (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age)
- **Target:** Outcome (0 = No Diabetes, 1 = Diabetes)

## Model Architecture
```
Input(8) → Dense(64, ReLU) → Dropout(0.3)
         → Dense(32, ReLU) → Dropout(0.2)
         → Dense(16, ReLU)
         → Dense(1, Sigmoid)
```

## Steps
1. **Train** — `python train_model.py`
2. **Run App** — `streamlit run app.py`

## Results
| Metric | Score |
|--------|-------|
| Test Accuracy | ~73% |
| Optimizer | Adam (lr=0.001) |
| Loss | Binary Crossentropy |
