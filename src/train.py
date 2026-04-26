import pandas as pd
from sklearn.linear_model import LogisticRegression
import joblib

df = pd.read_csv("data/patient_data.csv")

X = df[["age","gender","prior_admission","comorbidity_score","length_of_stay"]]
y = df[["readmitted"]]

model = LogisticRegression()
model.fit(X,y)

joblib.dump(model,"model/model.pkl")

print("model training has done!")