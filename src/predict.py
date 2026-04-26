import joblib
import pandas as pd

model = joblib.load("model/model.pkl")

new_data = pd.DataFrame({
    "age": [60],
    "gender": [1],
    "prior_admission": [1],
    "comorbidity_score": [7],
    "length_of_stay": [10]
})

prediction = model.predict(new_data)
probability = model.predict_proba(new_data)

print("prediction:", prediction)
print("probability:", probability)