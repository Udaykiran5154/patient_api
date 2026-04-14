import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import pickle

data = {
    "heart_rate": [60, 120, 80, 140, 70, 150],
    "bp": [120, 180, 110, 200, 115, 210],
    "oxygen": [98, 85, 95, 80, 97, 75],
    "label": ["STABLE", "EMERGENCY", "STABLE", "EMERGENCY", "STABLE", "EMERGENCY"]
}

df = pd.DataFrame(data)

X = df[["heart_rate", "bp", "oxygen"]]
y = df["label"]

model = DecisionTreeClassifier()
model.fit(X, y)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model created!")