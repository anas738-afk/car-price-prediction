

import base64
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

CSV = "voitures_fr_kilometrage_prix_DH.csv"

st.set_page_config(page_title="Prédiction prix voitures", layout="wide")

# -----------------------------------------------------
# Arrière-plan : voiture dessinée en SVG (aucune image à télécharger)
# -----------------------------------------------------
SVG_VOITURE = """
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 800 280' fill='none'
     stroke='#22d3a6' stroke-opacity='0.22' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'>
  <path d='M30 200 L50 160 Q62 142 100 136 L230 124 Q272 70 345 62 L520 62 Q585 66 625 114
           L702 126 Q756 134 766 170 L770 200 Z'/>
  <path d='M262 124 Q290 84 345 78 L430 78 L430 124 Z'/>
  <path d='M446 78 L520 78 Q562 84 590 120 L446 124 Z'/>
  <circle cx='190' cy='202' r='44'/><circle cx='190' cy='202' r='20'/>
  <circle cx='610' cy='202' r='44'/><circle cx='610' cy='202' r='20'/>
  <path d='M30 200 L146 200 M234 200 L566 200 M654 200 L770 200'/>
  <path d='M700 150 L750 154 M60 156 L100 152'/>
  <path d='M0 262 L120 262 M170 262 L300 262 M350 262 L480 262 M530 262 L660 262 M710 262 L800 262'
        stroke='#6366f1'/>
</svg>
"""
SVG_B64 = base64.b64encode(SVG_VOITURE.encode()).decode()

# Style de la page (CSS). Les accolades sont doublées {{ }} .
st.markdown(
    f"""
    <style>
    .stApp {{
        background:
            url("data:image/svg+xml;base64,{SVG_B64}") no-repeat right 3vw bottom 4vh / min(820px, 65vw) auto,
            radial-gradient(900px 420px at 90% -10%, rgba(99,102,241,0.20), transparent 60%),
            radial-gradient(700px 400px at 0% 0%, rgba(34,211,166,0.14), transparent 60%),
            #0b0f17;
        background-attachment: fixed;
    }}
    header[data-testid="stHeader"] {{background: transparent;}}
    #MainMenu, footer {{visibility: hidden;}}
    .block-container {{max-width: 1150px; padding-top: 2.5rem; padding-bottom: 6rem;}}

    h1, h2, h3, [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label,
    [data-testid="stMarkdownContainer"] p, [data-testid="stSliderThumbValue"],
    [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {{color: #e5e7eb !important;}}
    [data-testid="stWidgetLabel"] p {{color: #aab2c5 !important; font-weight: 500;}}

    div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="base-input"],
    .stNumberInput input {{background: #131926 !important; color: #f1f5f9 !important;
        border: 1px solid #222c3f !important; border-radius: 10px !important;}}
    div[data-baseweb="select"] span, div[data-baseweb="select"] svg {{color: #f1f5f9 !important; fill: #f1f5f9 !important;}}
    .stNumberInput button {{background: #131926 !important; color: #f1f5f9 !important;}}

    .stButton > button {{border: none; border-radius: 12px; height: 3rem; font-weight: 700; color: #fff;
        background: linear-gradient(135deg, #22d3a6, #6366f1);}}
    .stButton > button:hover {{color: #fff; border: none; filter: brightness(1.1);}}

    div[data-baseweb="select"] div {{background-color: #131926 !important; color: #f1f5f9 !important;}}
    div[data-testid="stAlert"] {{background: #131926 !important; border: 1px solid #222c3f;
        border-left: 4px solid #22d3a6; border-radius: 12px;}}
    div[data-testid="stAlert"] * {{color: #f1f5f9 !important;}}
    div[data-testid="stAlert"] b, div[data-testid="stAlert"] strong {{color: #22d3a6 !important;}}

    h1 {{font-weight: 800; letter-spacing: -1px;}}
    h1::after {{content: ""; display: block; width: 70px; height: 5px; margin-top: 12px;
               border-radius: 4px; background: linear-gradient(90deg, #22d3a6, #6366f1);}}
    </style>
    """,
    unsafe_allow_html=True,
)



# -----------------------------------------------------
# Chargement des données et entraînement du modèle
# -----------------------------------------------------
@st.cache_data   
def charger_donnees():
    return pd.read_csv(CSV).drop_duplicates().dropna()


@st.cache_resource  
def entrainer(_df):
    # Les colonnes texte (marque, couleur...) deviennent des colonnes 0/1
    d = pd.get_dummies(_df, drop_first=True)
    # entrées du modèle
    X = d.drop("prix_dh", axis=1)  
    # valeur à prédire 
    y = d["prix_dh"]                

    # 80 % des données pour apprendre, 20 % pour tester
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    modeles = {
        "Régression linéaire": LinearRegression(),
    }
    scores = {}
    for nom, m in modeles.items():
        m.fit(X_train, y_train)
        pred = m.predict(X_test)
        scores[nom] = {
            "MAE (DH)": round(mean_absolute_error(y_test, pred), 0),
            "R² test": round(r2_score(y_test, pred), 3),
            "R² train": round(m.score(X_train, y_train), 3),
        }
    return modeles, scores, list(X.columns)


try:
    df = charger_donnees()
except FileNotFoundError:
    st.error(f"Fichier introuvable : {CSV}. Place-le dans le même dossier que app.py.")
    st.stop()

modeles, scores, colonnes = entrainer(df)

# -----------------------------------------------------
# Interface
# -----------------------------------------------------
st.title("Prédiction du prix d'une voiture d'occasion")
st.subheader("Caractéristiques de la voiture")

col1, col2, col3 = st.columns(3)
with col1:
    marque = st.selectbox("Marque", sorted(df["marque"].unique()))
    annee = st.slider("Année", int(df["annee"].min()), int(df["annee"].max()), 2015)
    kilometrage = st.number_input(
        "Kilométrage (km)", min_value=0, max_value=1_000_000, value=120_000, step=5_000
    )
    carburant = st.selectbox("Carburant", sorted(df["carburant"].unique()))
with col2:
    cylindree = st.selectbox("Cylindrée (cc)", sorted(df["cylindree_cc"].unique()), index=3)
    rendement = st.slider("Rendement (km/L)", 5.0, 35.0, 16.0, 0.5)
    boite = st.selectbox("Boîte de vitesses", sorted(df["boite_vitesses"].unique()))
    couleur = st.selectbox("Couleur", sorted(df["couleur"].unique()))
with col3:
    proprietaires = st.slider("Nombre de propriétaires", 1, 5, 2)
    accidents = st.slider("Nombre d'accidents", 0, 5, 0)
    entretien = st.selectbox("Historique d'entretien", sorted(df["historique_entretien"].unique()))
    assurance = st.selectbox("Assurance valide", sorted(df["assurance_valide"].unique()))

choix_modele = "Régression linéaire"


# Prédiction 

if st.button("Prédire le prix", type="primary"):
    nouvelle = pd.DataFrame([{
        "annee": annee,
        "kilometrage_km": kilometrage,
        "rendement_km_par_litre": rendement,
        "cylindree_cc": cylindree,
        "carburant": carburant,
        "nb_proprietaires": proprietaires,
        "marque": marque,
        "boite_vitesses": boite,
        "couleur": couleur,
        "historique_entretien": entretien,
        "accidents": accidents,
        "assurance_valide": assurance,
    }])

    # Même encodage que pour l'entraînement, avec les mêmes colonnes dans le même ordre
    nouvelle_enc = pd.get_dummies(nouvelle).reindex(columns=colonnes, fill_value=0)

    prix = float(modeles[choix_modele].predict(nouvelle_enc)[0])
    prix = max(prix, 0)
    mae = scores[choix_modele]["MAE (DH)"]

    # .replace(",", " ") : 104,918 devient 104 918
    st.success(f"Prix estimé : **{prix:,.0f} DH**".replace(",", " "))
    st.info(
        f"Fourchette indicative (± erreur moyenne du modèle) : "
        f"{max(prix - mae, 0):,.0f} DH à {prix + mae:,.0f} DH".replace(",", " ")
    )
