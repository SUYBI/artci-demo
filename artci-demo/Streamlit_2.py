import streamlit as st
import pandas as pd
import plotly.express as px
from Predictor import Predict as Pr

# ------------------------------- #
# CONFIGURATION STREAMLIT
# ------------------------------- #

st.set_page_config(page_title="Détection d'anomalies réseau", layout="wide")

st.title("📡 Dashboard Anomalies Réseau (QoS / QoE)")


# ==================================================
# 1️⃣ - UPLOAD DU FICHIER
# ==================================================

st.sidebar.header("Paramètres")
file = st.sidebar.file_uploader("Importer un fichier CSV", type=["csv"])

# Choix du modèle IA
choix = st.sidebar.radio(
    "Sélectionner le modèle IA",
    ("Isolation Forest + Règles", "Autoencoder")
)

# Vérification fichier
if file is None:
    st.info("Veuillez importer un fichier CSV pour commencer.")
    st.stop()

file.seek(0)
try:
    df = pd.read_csv(file)
except Exception as e:
    st.error(f"Erreur lors de la lecture du fichier CSV : {e}")
    st.stop()

st.success("Fichier chargé ✔")

# Affichage données brutes
st.subheader("📄 Données brutes importées")
st.dataframe(df)


# ==================================================
# 2️⃣ - PRÉDICTION IA (AVEC SESSION STATE)
# ==================================================

# Initialisation session_state si nécessaire
if "df_pred" not in st.session_state:
    st.session_state["df_pred"] = None
if "model_name" not in st.session_state:
    st.session_state["model_name"] = None

# Bouton prédire
if st.sidebar.button("Lancer la prédiction"):

    model_name = "autoencoder" if choix == "Autoencoder" else "isolation"
    st.session_state["model_name"] = model_name

    predictor = Pr(model=model_name, data=df)
    st.session_state["df_pred"] = predictor.pred()

# Si aucune prédiction chargée -> arrêter
if st.session_state["df_pred"] is None:
    st.warning("Cliquez sur 'Lancer la prédiction' pour commencer.")
    st.stop()

df_pred = st.session_state["df_pred"]
model_name = st.session_state["model_name"]


# ==================================================
# 3️⃣ - AFFICHAGE DES PREDICTIONS
# ==================================================

st.markdown("---")
st.subheader("📊 Résultat de la prédiction")
st.dataframe(df_pred)

# Déterminer la colonne d'anomalie selon le modèle
col_pred = "anomalie_iso" if model_name == "isolation" else "Prediction encoder"

if col_pred not in df_pred.columns:
    st.error(f"La colonne '{col_pred}' n'existe pas dans les résultats.")
    st.stop()

# Convertir en 0/1
df_pred["is_anomaly"] = df_pred[col_pred].apply(
    lambda x: 1 if str(x).lower().startswith("an") else 0
)


# ==================================================
# 4️⃣ - FILTRES (Zone, opérateur, technologie)
# ==================================================

st.sidebar.subheader("Filtres données")
fil_operateur = st.sidebar.multiselect("Opérateur", df_pred["operateur"].unique())
fil_zone = st.sidebar.multiselect("Zone", df_pred["zone"].unique())
fil_tech = st.sidebar.multiselect("Technologie", df_pred["type_reseau"].unique())

df_filtered = df_pred.copy()

if fil_operateur:
    df_filtered = df_filtered[df_filtered["operateur"].isin(fil_operateur)]
if fil_zone:
    df_filtered = df_filtered[df_filtered["zone"].isin(fil_zone)]
if fil_tech:
    df_filtered = df_filtered[df_filtered["type_reseau"].isin(fil_tech)]


# ==================================================
# 5️⃣ - STATISTIQUES GLOBALES
# ==================================================

st.markdown("---")
st.subheader("📈 Statistiques globales des anomalies")

total = len(df_filtered)
nb_anom = df_filtered["is_anomaly"].sum()
pct_anom = round((nb_anom / total) * 100, 2) if total > 0 else 0

colA, colB, colC = st.columns(3)
colA.metric("Total des points KPI", total)
colB.metric("Nombre d'anomalies", nb_anom)
colC.metric("Pourcentage d'anomalies", f"{pct_anom} %")

st.subheader("📡 Anomalies par opérateur")
st.dataframe(df_filtered.groupby("operateur")["is_anomaly"].sum())

st.subheader("🌍 Anomalies par zone")
st.dataframe(df_filtered.groupby("zone")["is_anomaly"].sum())

st.subheader("🛰️ Anomalies par technologie")
st.dataframe(df_filtered.groupby("type_reseau")["is_anomaly"].sum())


# ==================================================
# 6️⃣ - CARTE DES ANOMALIES
# ==================================================

st.markdown("---")
st.subheader("📍 Carte des anomalies détectées")

df_filtered["color"] = df_filtered["is_anomaly"].apply(lambda x: "red" if x == 1 else "green")

fig_map = px.scatter_mapbox(
    df_filtered,
    lat="lat",
    lon="lon",
    color="color",
    hover_name="site",
    hover_data=["operateur", "type_reseau", "cssr", "cdr", "debit", "nur"],
    zoom=11,
    height=550,
    color_discrete_map={"red": "red", "green": "green"}
)
fig_map.update_layout(mapbox_style="open-street-map")
st.plotly_chart(fig_map, use_container_width=True)


# ==================================================
# 7️⃣ - ÉVOLUTION DES KPI PAR SITE
# ==================================================

st.markdown("---")
st.subheader("📈 Évolution des KPIs (par site)")

site = st.selectbox("Choisir un site", df_filtered["site"].unique())

df_site = df_filtered[df_filtered["site"] == site]

# 🔥 Checkbox anomalies / normales
show_anomalies = st.checkbox("Afficher uniquement les anomalies")
show_normales = st.checkbox("Afficher uniquement les points normaux")

df_site_filtered = df_site.copy()

if show_anomalies and not show_normales:
    df_site_filtered = df_site_filtered[df_site_filtered["is_anomaly"] == 1]
elif show_normales and not show_anomalies:
    df_site_filtered = df_site_filtered[df_site_filtered["is_anomaly"] == 0]

# Graphiques KPI
col1, col2 = st.columns(2)
col1.plotly_chart(px.line(df_site_filtered, x="datetime", y="cssr", title="CSSR (%)"), use_container_width=True)
col2.plotly_chart(px.line(df_site_filtered, x="datetime", y="cdr", title="CDR (%)"), use_container_width=True)

col3, col4 = st.columns(2)
col3.plotly_chart(px.line(df_site_filtered, x="datetime", y="debit", title="Débit (Mbps)"), use_container_width=True)
col4.plotly_chart(px.line(df_site_filtered, x="datetime", y="nur", title="NUR (%)"), use_container_width=True)

st.markdown("---")
st.subheader("📄 Données finales filtrées")
st.dataframe(df_site_filtered)
