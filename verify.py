import numpy as np
import joblib
import glob
from scipy.stats import skew, kurtosis

model = joblib.load("data/model/model.pkl")
scaler = joblib.load("data/model/scaler.pkl")

files = sorted(glob.glob("data/sessions/*.npy"))
latest_file = files[-1]

session = np.load(latest_file)

features = np.array([[
    np.mean(session),
    np.std(session),
    np.var(session),
    np.max(session),
    np.min(session),
    np.median(session),
    skew(session),
    kurtosis(session),
    np.percentile(session, 25),
    np.percentile(session, 75)
]])

features_scaled = scaler.transform(features)

prediction = model.predict(features_scaled)
score = model.decision_function(features_scaled)

print("Archivo evaluado:", latest_file)

if prediction[0] == 1:
    print("✅ Usuario legítimo")
else:
    print("🚨 IMPOSITOR DETECTADO")

print("Score:", score[0])