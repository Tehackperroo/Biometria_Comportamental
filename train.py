import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib

data = np.load("data/model/profile.npy")

scaler = StandardScaler()
data_scaled = scaler.fit_transform(data)

model = IsolationForest(
    n_estimators=500,
    contamination=0.25,   # más sensible
    random_state=42
)

model.fit(data_scaled)

joblib.dump(model, "data/model/model.pkl")
joblib.dump(scaler, "data/model/scaler.pkl")

print("Modelo entrenado con alta sensibilidad.")