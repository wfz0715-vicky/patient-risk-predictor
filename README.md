# Patient Readmission Risk Predictor 

This project predicts whether a patient is likely to be readmitted based on clinical and hospitalization features.

## Features
- age
- gender
- prior_admission
- comorbidity_score
- length_of_stay

## Tech Stack
- Python
- pandas
- scikit-learn
- FastAPI
- joblib

## Project Structure 
patient-risk-predictor/
- data/: input dataset
- src/train.py: train_model
- src/predict.py: local_prediction
- src/api.py: API service
- model/model.pkl: saved model
- requirement.txt: dependencies

## How to Run

### 1. Install dependencies
```bash
python3 src/train.py