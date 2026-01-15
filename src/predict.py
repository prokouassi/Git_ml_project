import joblib
import pandas as pd

model = joblib.load("models/model.pkl")

new_data = pd.read_csv("data/processed/clients_to_predict.csv")
predictions = model.predict(new_data)

print(predictions)
