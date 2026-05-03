import numpy as np
import glob
from scipy.stats import skew, kurtosis

files = glob.glob("data/sessions/*.npy")
data = []

for f in files:
    session = np.load(f)
    if len(session) > 15:

        features = [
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

        data.append(features)

data = np.array(data)

np.save("data/model/profile.npy", data)

print("Perfil creado.")
print("Shape:", data.shape)