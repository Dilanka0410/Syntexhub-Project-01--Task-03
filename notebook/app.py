import streamlit as st
import pickle
import numpy as np
from PIL import Image
import requests
from io import BytesIO

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700;900&family=Cormorant+Garamond:ital,wght@0,300;0,400;1,300&family=Josefin+Sans:wght@200;300;400&display=swap');

  /* ── Root Variables ── */
  :root {
    --navy:      #0a0f1e;
    --deep-blue: #0d1b3e;
    --ocean:     #1a3a6e;
    --gold:      #c9a84c;
    --gold-lt:   #e8c97a;
    --cream:     #f5ede0;
    --rust:      #8b2e2e;
    --fog:       rgba(255,255,255,0.06);
    --fog2:      rgba(255,255,255,0.03);
  }

  /* ── Global Reset ── */
  html, body, [class*="css"] {
    font-family: 'Josefin Sans', sans-serif;
    color: var(--cream);
  }
  .stApp {
    background: var(--navy);
    background-image:
      radial-gradient(ellipse at 20% 50%, rgba(26,58,110,0.4) 0%, transparent 60%),
      radial-gradient(ellipse at 80% 20%, rgba(13,27,62,0.6) 0%, transparent 50%);
    min-height: 100vh;
  }

  /* ── Hero Banner ── */
  .hero-wrap {
    position: relative;
    width: 100%;
    height: 460px;
    overflow: hidden;
    border-radius: 0 0 32px 32px;
    margin-bottom: 48px;
  }
  .hero-wrap img.hero-img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center 60%;
    display: block;
    filter: brightness(0.45) saturate(0.8);
  }
  .hero-overlay {
    position: absolute;
    inset: 0;
    background: linear-gradient(
      to bottom,
      transparent 30%,
      rgba(10,15,30,0.5) 70%,
      var(--navy) 100%
    );
  }
  .hero-content {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: flex-end;
    padding-bottom: 56px;
    text-align: center;
  }
  .hero-eyebrow {
    font-family: 'Josefin Sans', sans-serif;
    font-weight: 200;
    font-size: 0.75rem;
    letter-spacing: 0.45em;
    text-transform: uppercase;
    color: var(--gold);
    margin-bottom: 14px;
  }
  .hero-title {
    font-family: 'Playfair Display', serif;
    font-weight: 900;
    font-size: clamp(2.4rem, 5vw, 4.2rem);
    line-height: 1.1;
    color: var(--cream);
    text-shadow: 0 4px 30px rgba(0,0,0,0.6);
    margin-bottom: 14px;
  }
  .hero-sub {
    font-family: 'Cormorant Garamond', serif;
    font-style: italic;
    font-size: 1.15rem;
    color: rgba(245,237,224,0.65);
    letter-spacing: 0.02em;
  }

  /* ── Thumbnail Strip ── */
  .thumb-strip {
    display: flex;
    gap: 14px;
    justify-content: center;
    margin-bottom: 56px;
    padding: 0 24px;
  }
  .thumb-strip img {
    width: 180px;
    height: 110px;
    object-fit: cover;
    border-radius: 10px;
    border: 1px solid rgba(201,168,76,0.3);
    opacity: 0.82;
    transition: opacity 0.3s, transform 0.3s;
  }
  .thumb-strip img:hover { opacity: 1; transform: scale(1.04); }

  /* ── Divider ── */
  .gold-divider {
    width: 80px;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--gold), transparent);
    margin: 0 auto 48px;
  }

  /* ── Form Container ── */
  .form-outer {
    max-width: 880px;
    margin: 0 auto;
    padding: 0 24px 80px;
  }
  .section-label {
    font-family: 'Josefin Sans', sans-serif;
    font-weight: 300;
    font-size: 0.68rem;
    letter-spacing: 0.38em;
    text-transform: uppercase;
    color: var(--gold);
    margin-bottom: 24px;
  }

  /* ── Card ── */
  .card {
    background: var(--fog);
    border: 1px solid rgba(201,168,76,0.15);
    border-radius: 18px;
    padding: 32px 36px;
    margin-bottom: 28px;
    backdrop-filter: blur(12px);
  }
  .card-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.05rem;
    color: var(--gold-lt);
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .card-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: rgba(201,168,76,0.18);
  }

  /* ── Streamlit Widget Overrides ── */
  label, .stSelectbox label, .stNumberInput label {
    font-family: 'Josefin Sans', sans-serif !important;
    font-weight: 300 !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.2em !important;
    text-transform: uppercase !important;
    color: rgba(245,237,224,0.55) !important;
    margin-bottom: 6px !important;
  }
  input[type="number"], .stSelectbox > div > div {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(201,168,76,0.2) !important;
    border-radius: 8px !important;
    color: var(--cream) !important;
    font-family: 'Josefin Sans', sans-serif !important;
    font-weight: 300 !important;
  }
  input[type="number"]:focus, .stSelectbox > div > div:focus-within {
    border-color: rgba(201,168,76,0.55) !important;
    box-shadow: 0 0 0 2px rgba(201,168,76,0.12) !important;
  }
  .stNumberInput [data-testid="stNumberInputContainer"] {
    background: transparent !important;
  }

  /* ── Predict Button ── */
  .stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #b8902e 0%, #e8c97a 50%, #b8902e 100%) !important;
    color: #0a0f1e !important;
    font-family: 'Josefin Sans', sans-serif !important;
    font-weight: 400 !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.35em !important;
    text-transform: uppercase !important;
    border: none !important;
    border-radius: 50px !important;
    padding: 16px 40px !important;
    cursor: pointer !important;
    transition: all 0.3s !important;
    box-shadow: 0 6px 30px rgba(201,168,76,0.25) !important;
    margin-top: 10px !important;
  }
  .stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 40px rgba(201,168,76,0.4) !important;
  }

  /* ── Result Cards ── */
  .result-survived {
    background: linear-gradient(135deg, rgba(16,64,38,0.9), rgba(22,88,50,0.7));
    border: 1px solid rgba(72,199,142,0.4);
    border-radius: 18px;
    padding: 36px;
    text-align: center;
    margin-top: 28px;
    backdrop-filter: blur(12px);
    animation: fadeUp 0.6s ease;
  }
  .result-died {
    background: linear-gradient(135deg, rgba(80,15,15,0.9), rgba(120,25,25,0.7));
    border: 1px solid rgba(239,100,100,0.4);
    border-radius: 18px;
    padding: 36px;
    text-align: center;
    margin-top: 28px;
    backdrop-filter: blur(12px);
    animation: fadeUp 0.6s ease;
  }
  .result-icon { font-size: 3rem; margin-bottom: 12px; }
  .result-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.8rem;
    font-weight: 700;
    margin-bottom: 8px;
  }
  .result-sub {
    font-family: 'Cormorant Garamond', serif;
    font-style: italic;
    font-size: 1rem;
    opacity: 0.72;
  }
  .survived-title { color: #6ee7b7; }
  .died-title     { color: #fca5a5; }

  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(18px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  /* ── Footer ── */
  .footer {
    text-align: center;
    padding: 32px 0 48px;
    font-family: 'Cormorant Garamond', serif;
    font-style: italic;
    font-size: 0.88rem;
    color: rgba(245,237,224,0.3);
    letter-spacing: 0.05em;
  }

  /* ── Hide Streamlit chrome ── */
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 0 !important; max-width: 100% !important; }
</style>
""", unsafe_allow_html=True)


# ── Hero ──────────────────────────────────────────────────────────────────────
IMG1 = "https://png.pngtree.com/background/20230517/original/pngtree-titanic-is-a-big-old-ship-in-the-water-picture-image_2637957.jpg"
IMG2 = "https://facts.net/wp-content/uploads/2024/10/35-facts-about-rms-titanic-1728152244.jpg"

st.markdown(f"""
<div class="hero-wrap">
  <img class="hero-img" src="{IMG1}" alt="Titanic at sea">
  <div class="hero-overlay"></div>
  <div class="hero-content">
    <p class="hero-eyebrow">April 15, 1912 — North Atlantic Ocean</p>
    <h1 class="hero-title">Titanic<br>Survival Predictor</h1>
    <p class="hero-sub">Would you have survived the unsinkable ship?</p>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Thumbnail Strip ────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="thumb-strip">
  <img src="{IMG1}" alt="Titanic — Painting">
  <img src="{IMG2}" alt="Titanic — Historical Photo">
</div>
<div class="gold-divider"></div>
""", unsafe_allow_html=True)


# ── Form ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="form-outer">', unsafe_allow_html=True)

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        return pickle.load(open("titanic.pkl", "rb"))
    except FileNotFoundError:
        return None

model2 = load_model()
if model2 is None:
    st.warning("⚠️  Model file `titanic.pkl` not found. Place it in the same directory.")

# ── Section: Passenger Profile ─────────────────────────────────────────────
st.markdown('<p class="section-label">Passenger Profile</p>', unsafe_allow_html=True)
st.markdown('<div class="card"><p class="card-title">👤  Personal Details</p>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    age    = int(st.number_input("Age", min_value=0, max_value=100,  step=1))
    sex    = st.selectbox("Sex", ["male", "female"])
with col2:
    fare   = int(st.number_input("Ticket Fare (£)", min_value=0, max_value=600, step=1))
    pclass = st.selectbox("Passenger Class", [1, 2, 3])
with col3:
    embarked = st.selectbox("Port of Embarkation", ["S — Southampton", "Q — Queenstown", "C — Cherbourg"])

st.markdown('</div>', unsafe_allow_html=True)

# ── Section: Family & Companions ───────────────────────────────────────────
st.markdown('<div class="card"><p class="card-title">👨‍👩‍👧  Family & Companions</p>', unsafe_allow_html=True)

col4, col5, col6, col7 = st.columns(4)
with col4:
    sibsp = int(st.number_input("Siblings / Spouses", min_value=0, max_value=10, value=0))
with col5:
    parch = int(st.number_input("Parents / Children", min_value=0, max_value=10, value=0))
with col6:
    family_size = int(st.number_input("Family Size", min_value=0, max_value=20, value=sibsp + parch + 1))
with col7:
    family_type = st.selectbox("Family Type", ["Alone", "Medium", "Large"])

st.markdown('</div>', unsafe_allow_html=True)

# ── Predict Button ─────────────────────────────────────────────────────────
_, btn_col, _ = st.columns([1, 2, 1])
with btn_col:
    predict_clicked = st.button("⚓  Predict My Fate")

# ── Encoding & Prediction ──────────────────────────────────────────────────
if predict_clicked:
    sex_male   = 1 if sex == "male" else 0
    pclass_2   = 1 if pclass == 2 else 0
    pclass_3   = 1 if pclass == 3 else 0
    emb_code   = embarked[0]          # first char: S / Q / C
    embarked_Q = 1 if emb_code == "Q" else 0
    embarked_S = 1 if emb_code == "S" else 0

    if family_type == "Alone":
        family_type_Large  = 0
        family_type_Medium = 0
    elif family_type == "Medium":
        family_type_Large  = 0
        family_type_Medium = 1
    else:
        family_type_Medium = 0
        family_type_Large  = 1

    input_data = np.array([[
        age, sibsp, parch, fare, sex_male,
        pclass_2, pclass_3, family_size,
        family_type_Large, family_type_Medium,
        embarked_Q, embarked_S
    ]])

    if model2 is not None:
        result = model2.predict(input_data)
        if result[0] == 1:
            st.markdown("""
            <div class="result-survived">
              <div class="result-icon">🌊✨</div>
              <p class="result-title survived-title">You Would Have Survived</p>
              <p class="result-sub">Against the odds, you make it onto a lifeboat and live to tell the tale.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="result-died">
              <div class="result-icon">🚢❄️</div>
              <p class="result-title died-title">You Would Not Have Survived</p>
              <p class="result-sub">You go down with the ship into the icy waters of the North Atlantic.</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.error("Cannot predict — model file missing.")

st.markdown('</div>', unsafe_allow_html=True)   # /form-outer

# ── Footer ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  "She sank with all the lights on." — Lawrence Beesley, survivor, 1912
</div>
""", unsafe_allow_html=True)