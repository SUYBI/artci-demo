import pickle
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.ensemble import IsolationForest


class Predict:

    def __init__(self,model = "autoencoder",data = None):
        self.features = ["cssr", "cdr", "debit", "nur"]
        self.model = model
        self.data = data
        self.processing_data = ""
        self.scaler = ""

    def load_scaler(self):

        with open(r"C:\Users\Suywi\Desktop\KayDan\ARTCI\Data\scaler.pkl", "rb") as f:
                self.scaler = pickle.load(f)

    def pred_encoder(self):

        threshold = np.float64(1.6346468448072313)
        autoencoder = load_model(r"C:\Users\Suywi\Desktop\KayDan\ARTCI\Data\automodel.keras")
        df = self.data.copy()
        print("chargement du model OK")
        self.processing_data = self.scaler.transform(df[self.features])

        recon = autoencoder.predict(self.processing_data)
        err = np.mean((self.processing_data - recon)**2, axis=1)
        df["reconstruction_error"] = err
        df["Prediction encoder"] = df["reconstruction_error"].apply(lambda x : "Anormal" if x > threshold else "Normal")
        new_feature = ['datetime', 'site', 'zone', 'lat', 'lon', 'operateur', 'type_reseau'] + self.features + ["Prediction encoder"]


        #return self.data.drop(columns=["reconstruction_error"])
        return df[new_feature]


    def pred_iso(self):
        df = self.data.copy()
        #scaler = StandardScaler()
        X_scaled = self.scaler.transform(df[self.features])

        iso = IsolationForest(
        n_estimators=200,
        contamination=0.05,  # approx 5% de points anormaux
        random_state=42)

        df["anomaly_iforest_raw"] = iso.fit_predict(X_scaled)  # -1 = anomalie, 1 = normal
        df["anomaly_iforest"] = df["anomaly_iforest_raw"].apply(lambda x: 1 if x == -1 else 0)

        # RÈGLES METIER (ARBITRAIRES MAIS REALISTES)
        df["regle_cssr"] = (df["cssr"] < 90).astype(int)
        df["regle_cdr"] = (df["cdr"] > 5).astype(int)
        df["regle_debit"] = (df["debit"] < 3).astype(int)
        df["regle_nur"] = (df["nur"] > 90).astype(int)

      # Anomalie finale = IA OU règles métier
        df["Anomalie isolation "] = df[["anomaly_iforest", "regle_cssr", "regle_cdr", "regle_debit", "regle_nur"]].max(axis=1)
        df["Anomalie isolation "] = df["Anomalie isolation "].apply(lambda x: "Anomalie" if x == 1 else "Normal")
        new_feature = ['datetime', 'site', 'zone', 'lat', 'lon', 'operateur', 'type_reseau'] + self.features + ["Anomalie isolation "]

        return df[new_feature]

    def pred(self):
        self.load_scaler()
        if self.model == "autoencoder":
            return self.pred_encoder()
        else:
            return self.pred_iso()