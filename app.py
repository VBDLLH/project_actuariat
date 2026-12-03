# Application Streamlit : prédiction de la fréquence de sinistres (auto RC)
# Lancer avec :  streamlit run app.py
import json
import joblib
import pandas as pd
import streamlit as st
from tensorflow import keras
from utils import prepare_features

st.set_page_config(page_title="Fréquence de sinistres", page_icon="🚗")


@st.cache_resource
def load_artifacts():
    model = keras.models.load_model("freq_model.keras")
    prep = joblib.load("preprocessor.joblib")
    meta = json.load(open("meta.json"))
    return model, prep, meta


model, prep, meta = load_artifacts()

st.title("🚗 Prédiction de la fréquence de sinistres")
st.caption("Modèle MLP entraîné avec une perte de Poisson sur le jeu freMTPL2freq (assurance auto RC, France).")

col1, col2 = st.columns(2)
with col1:
    drivage = st.slider("Âge du conducteur", 18, 90, 40)
    bonus = st.slider("Bonus-Malus", 50, 150, 100)
    vehage = st.slider("Âge du véhicule (années)", 0, 20, 5)
    vehpower = st.slider("Puissance du véhicule", 4, 15, 6)
with col2:
    area = st.selectbox("Zone (A = rural … F = urbain dense)", list("ABCDEF"), index=2)
    density = st.number_input("Densité (habitants/km²)", 1, 30000, 500)
    brand = st.selectbox("Marque (groupe)", meta["VehBrand"])
    gas = st.selectbox("Carburant", meta["VehGas"])
    region = st.selectbox("Région", meta["Region"])

exposure = st.slider("Durée de couverture (en années)", 0.1, 1.0, 1.0, 0.05)
avg_cost = st.number_input("Coût moyen d'un sinistre (€) - hypothèse", 100, 20000, int(meta.get("default_avg_cost", 1500)))

if st.button("Prédire"):
    row = pd.DataFrame([{
        "VehPower": vehpower, "VehAge": vehage, "DrivAge": drivage, "BonusMalus": bonus,
        "Density": density, "Area": area, "VehBrand": brand, "VehGas": gas, "Region": region,
    }])
    X = prep.transform(prepare_features(row))
    freq = float(model.predict(X, verbose=0).ravel()[0])
    ratio = freq / meta["portfolio_mean_freq"]

    st.subheader("Résultat")
    c1, c2, c3 = st.columns(3)
    c1.metric("Fréquence annuelle prédite", f"{freq:.2%}")
    c2.metric(f"Sinistres attendus ({exposure:.2f} an)", f"{freq * exposure:.3f}")
    c3.metric("Prime pure indicative", f"{freq * exposure * avg_cost:,.0f} €")

    if ratio > 1.5:
        st.error(f"Profil à risque élevé : {ratio:.1f}× la fréquence moyenne du portefeuille.")
    elif ratio < 0.75:
        st.success(f"Profil à faible risque : {ratio:.1f}× la fréquence moyenne du portefeuille.")
    else:
        st.info(f"Profil proche de la moyenne : {ratio:.1f}× la fréquence moyenne du portefeuille.")
    st.caption("Outil pédagogique : la prime pure ne tient pas compte de la variabilité du coût ni des chargements.")
