from flask import Flask, render_template, request, jsonify
import numpy as np
import os
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from scipy.stats import skew, kurtosis

app = Flask(__name__)

DATA_PATH = "data/sessions"
MODEL_PATH = "data/model"

os.makedirs(DATA_PATH, exist_ok=True)
os.makedirs(MODEL_PATH, exist_ok=True)

def extract_features(session):
    return [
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
    ]

@app.route("/")
def index():
    return render_template("login.html")

@app.route("/train", methods=["POST"])
def train():
    data = request.json
    session = np.array(data["timings"])

    if len(session) < 5:
        return jsonify({"message": "Muy pocos datos."})

    features = extract_features(session)

    filename = os.path.join(DATA_PATH, f"session_{len(os.listdir(DATA_PATH))}.npy")
    np.save(filename, features)

    return jsonify({"message": "Muestra guardada correctamente."})

@app.route("/build_model", methods=["POST"])
def build_model():
    sessions = []

    for file in os.listdir(DATA_PATH):
        sessions.append(np.load(os.path.join(DATA_PATH, file)))

    if len(sessions) < 5:
        return jsonify({"message": "Necesitas al menos 5 muestras para entrenar."})

    X = np.array(sessions)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(contamination=0.15, random_state=42)
    model.fit(X_scaled)

    joblib.dump(model, os.path.join(MODEL_PATH, "model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_PATH, "scaler.pkl"))

    return jsonify({"message": "Modelo entrenado correctamente."})

@app.route("/verify", methods=["POST"])
def verify():
    data = request.json
    session = np.array(data["timings"])

    if not os.path.exists(os.path.join(MODEL_PATH, "model.pkl")):
        return jsonify({"message": "Modelo no entrenado."})

    features = np.array([extract_features(session)])

    scaler = joblib.load(os.path.join(MODEL_PATH, "scaler.pkl"))
    model = joblib.load(os.path.join(MODEL_PATH, "model.pkl"))

    X_scaled = scaler.transform(features)
    score = model.decision_function(X_scaled)[0]

    if score > -0.1:
        message = f"✅ Usuario legítimo (Score: {round(score,3)})"
    else:
        message = f"🚨 Anomalía detectada (Score: {round(score,3)})"

    return jsonify({"message": message})

if __name__ == "__main__":
    app.run(debug=True)