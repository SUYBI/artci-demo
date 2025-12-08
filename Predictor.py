import os
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.ensemble import IsolationForest


# --- Base directory for loading model files (LOCAL + STREAMLIT CLOUD) ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")   # models/scaler.pkl, models/automodel.keras


class Predict:

    def __init__(self, model="autoencoder", data=None):
        self.features = ["cssr", "cdr", "debit", "nur"]
        self.model = model
        self.data = data
        self.processing_data = None
        self.scaler = None

    # ------------------------ SCALER LOADER ----------------------------------
    def load_scaler(self):
        scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler introuvable : {scaler_path}")

        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

    # ------------------------ AUTOENCODER PREDICTION --------------------------
    def pred_encoder(self):

        # Threshold réglé depuis ton entraînement
        threshold = np.float64(1.6346468448072313)

        # Charger le modèle avec chemin relatif
        model_path = os.path.join(MODEL_DIR, "automodel.keras")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Autoencoder introuvable : {model_path}")

        autoencoder = load_model(model_path)

        df = self.data.copy()

        # Preprocessing
        self.processing_data = self.scaler.transform(df[self.features])

        # Reconstruction
        recon = autoencoder.predict(self.processing_data)
        err = np.mean((self.processing_data - recon) ** 2, axis=1)

        df["reconstruction_error"] = err
        df["Prediction encoder"] = df["reconstruction_error"].apply(
            lambda x: "Anormal" if x > threshold else "Normal"
        )

        # Colonnes finales à renvoyer
        new_feature = (
            ['datetime', 'site', 'zone', 'lat', 'lon', 'operateur', 'type_reseau']
            + self.features
            + ["Prediction encoder"]
        )

        return df[new_feature]

    # ------------------------ ISOLATION FOREST PREDICTION ----------------------
    def pred_iso(self):

        df = self.data.copy()
        X_scaled = self.scaler.transform(df[self.features])

        iso = IsolationForest(
            n_estimators=200,
            contamination=0.05,
            random_state=42
        )

        df["anomaly_iforest_raw"] = iso.fit_predict(X_scaled)
        df["anomaly_iforest"] = df["anomaly_iforest_raw"].apply(lambda x: 1 if x == -1 else 0)

        # Règles métier
        df["regle_cssr"] = (df["cssr"] < 90).astype(int)
        df["regle_cdr"] = (df["cdr"] > 5).astype(int)
        df["regle_debit"] = (df["debit"] < 3).astype(int)
        df["regle_nur"] = (df["nur"] > 90).astype(int)

        # Anomalie finale
        df["Anomalie isolation "] = df[
            ["anomaly_iforest", "regle_cssr", "regle_cdr", "regle_debit", "regle_nur"]
        ].max(axis=1)

        df["Anomalie isolation "] = df["Anomalie isolation "].apply(
            lambda x: "Anomalie" if x == 1 else "Normal"
        )

        new_feature = (
            ['datetime', 'site', 'zone', 'lat', 'lon', 'operateur', 'type_reseau']
            + self.features
            + ["Anomalie isolation "]
        )

        return df[new_feature]

    # ------------------------ MAIN PREDICTION CALL -----------------------------
    def pred(self):
        self.load_scaler()

        if self.model == "autoencoder":
            return self.pred_encoder()
        else:
            return self.pred_iso()
