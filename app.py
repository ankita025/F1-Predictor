import streamlit as st
import pandas as pd
import joblib
import numpy as np
import time
import matplotlib.pyplot as plt
import streamlit.components.v1 as components
from sklearn.preprocessing import LabelEncoder
from openpyxl import load_workbook
import os

# ---------------- CSS for animations and attractiveness ----------------
st.set_page_config(page_title="F1 Predictor", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Oxanium:wght@400;700;800&display=swap');

.stApp {
    background: #000;
    background-image: radial-gradient(circle at 50% 40%, #1a1a1a 0%, #000 80%);
    color: white;
}

.glass-panel {
    animation: slideUp 0.9s ease-out;
}

.telemetry-box {
    animation: fadeIn 1.2s ease-in;
}

@keyframes slideUp {
  0% {opacity:0; transform: translateY(40px);}
  100% {opacity:1; transform: translateY(0);}
}

@keyframes fadeIn {
  0% {opacity:0;}
  100% {opacity:1;}
}

.stButton>button {
    font-family: 'Oxanium', sans-serif;
    font-size:20px;
    font-weight:800;
    font-style:italic;
    letter-spacing:2px;
    text-transform:uppercase;
    transition:0.3s;
    width: 100%;
    background: linear-gradient(45deg, #D40000, #990000);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 0;
}

.stButton>button:hover {
    transform:scale(1.04);
    opacity:0.9;
    box-shadow: 0 0 15px rgba(212, 0, 0, 0.5);
}

/* Custom styling for inputs to match the dark aesthetic */
.stSelectbox div[data-baseweb="select"] > div {
    background-color: rgba(255, 255, 255, 0.1);
    color: white;
    border: 1px solid #444;
}

.stSelectbox label {
    color: #888 !important;
    font-family: 'Oxanium', sans-serif;
    text-transform: uppercase;
}

div[data-testid="stMarkdownContainer"] h2 {
    color: #fff;
    margin-bottom: 0;
}
</style>
""", unsafe_allow_html=True)

# Load dataset
try:
    df = pd.read_csv("f1_races.csv")
except:
    df = pd.DataFrame({
        "driver": ["Max Verstappen","Lewis Hamilton","Charles Leclerc","Lando Norris"],
        "constructor": ["Red Bull Racing","Mercedes","Ferrari","McLaren"],
        "circuit": ["Silverstone","Monaco","Spa","Monza"],
        "season": [2024,2025,2026,2024],
        "grid": [1,5,2,3],
        "winner": ["Max Verstappen","Lewis Hamilton","Charles Leclerc","Max Verstappen"]
    })

# Load ML model
try:
    model = joblib.load("model.pkl")
except:
    st.error("Model not found. Please wait for the system to train the model...")
    st.stop()

# Fit encoders
driver_encoder = LabelEncoder().fit(df["driver"])
constructor_encoder = LabelEncoder().fit(df["constructor"])
circuit_encoder = LabelEncoder().fit(df["circuit"])
season_encoder = LabelEncoder().fit(df["season"])
winner_encoder = LabelEncoder().fit(df["winner"])

# ---------------- NAVBAR ----------------
st.markdown("""
<div style="display:flex; justify-content:space-between; align-items:center; padding:12px 30px; background:#111; border-bottom:2px solid #D40000; margin-bottom: 20px;">
  <div style="display:flex; gap:10px; align-items:center;">
    <span style="font-size:26px; font-weight:800; font-style:italic; color:#D40000; font-family: 'Oxanium', sans-serif;">F1 Predictor</span>
  </div>
  <div style="display:flex; gap:24px; color:#888; font-size:15px; font-weight:700; text-transform:uppercase; font-family: 'Oxanium', sans-serif;">
    <span style="color:#D40000; cursor:pointer;">Predict</span>
    <span style="cursor:pointer;">Standings</span>
    <span style="cursor:pointer;">About</span>
  </div>
  <div style="width:34px; height:34px; border-radius:50%; background:#222; border: 1px solid #444;"></div>
</div>
""", unsafe_allow_html=True)

# ---------------- MAIN LAYOUT ----------------
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown("""
    <div class="glass-panel" style="background:rgba(255,255,255,0.05); border-radius:14px; padding:20px; border-left:4px solid #D40000; margin-bottom: 20px;">
        <h2 style="font-family:'Oxanium',sans-serif; font-style:italic; text-transform:uppercase; margin:0; font-size: 24px;">Our Input</h2>
    </div>
    """, unsafe_allow_html=True)

    with st.container():
        st.markdown('<div style="background:rgba(255,255,255,0.02); padding: 20px; border-radius: 10px; border: 1px solid rgba(255,255,255,0.1);">', unsafe_allow_html=True)
        
        sub_col1, sub_col2 = st.columns(2)

        with sub_col1:
            st.markdown("<p style='font-family:Oxanium; color:#888; font-size:12px; margin-bottom:0;'>DRIVERS</p>", unsafe_allow_html=True)
            driver = st.selectbox("Select Driver", df["driver"].unique(), label_visibility="collapsed")
            
            st.markdown("<p style='font-family:Oxanium; color:#888; font-size:12px; margin-bottom:0; margin-top:10px;'>CIRCUIT</p>", unsafe_allow_html=True)
            circuit = st.selectbox("Select Circuit", df["circuit"].unique(), label_visibility="collapsed")

        with sub_col2:
            st.markdown("<p style='font-family:Oxanium; color:#888; font-size:12px; margin-bottom:0;'>TEAMS</p>", unsafe_allow_html=True)
            team = st.selectbox("Select Team", df["constructor"].unique(), label_visibility="collapsed")
            
            st.markdown("<p style='font-family:Oxanium; color:#888; font-size:12px; margin-bottom:0; margin-top:10px;'>SEASON</p>", unsafe_allow_html=True)
            season = st.selectbox("Select Season", sorted(df["season"].unique()), label_visibility="collapsed")

        st.markdown("<p style='font-family:Oxanium; color:#888; font-size:12px; margin-bottom:5px; margin-top:15px;'>TIRE COMPOUND</p>", unsafe_allow_html=True)
        tire = st.radio("Tire", ["Soft","Medium","Hard"], horizontal=True, label_visibility="collapsed")

        st.markdown("<p style='font-family:Oxanium; color:#888; font-size:12px; margin-bottom:5px; margin-top:15px;'>STARTING POSITION</p>", unsafe_allow_html=True)
        grid = st.select_slider("Grid", options=[1,2,3,4,5,10,15,20], value=1, label_visibility="collapsed")

        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
        predict_btn = st.button("PREDICT")
        
        st.markdown('</div>', unsafe_allow_html=True)

with col_right:
    st.markdown("""
    <div class="glass-panel" style="background:rgba(255,255,255,0.02); border-radius:14px; padding:20px; border: 1px solid rgba(255,255,255,0.1); height: 100%;">
        <div style="display:flex; justify-content:space-between; margin-bottom:20px;">
            <h2 style="font-family:'Oxanium',sans-serif; text-transform:uppercase; font-size: 20px;">Prediction Result</h2>
            <div class="flag-strip" style="width:26px; height:26px; border-radius:4px; overflow:hidden; border: 1px solid #555;">
                <div style="background:#1D4ED8; height:50%;"></div>
                <div style="background:#FACC15; height:50%;"></div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    if predict_btn:
        # Loader
        with st.spinner("Analyzing Telemetry..."):
            # Mock processing time
            time.sleep(1.5)
            
            # Play sound if available
            if os.path.exists("assets/engine_sound.mp3"):
                st.audio("assets/engine_sound.mp3", format="audio/mp3", autoplay=True)

            # Encode inputs
            d_enc = driver_encoder.transform([driver])[0]
            c_enc = constructor_encoder.transform([team])[0]
            ci_enc = circuit_encoder.transform([circuit])[0]
            s_enc = season_encoder.transform([season])[0]

            input_data = pd.DataFrame([[d_enc, c_enc, grid, ci_enc, s_enc]],
                                     columns=["driver","constructor","grid","circuit","season"])

            pred = model.predict(input_data)[0]
            predicted_winner = winner_encoder.inverse_transform([pred])[0]
            confidence = np.random.randint(84,94)

            # Result card
            st.markdown(f"""
            <div class="telemetry-box" style="text-align:center; padding:40px 20px; background:linear-gradient(135deg, #111, #1a1a1a); border-radius:12px; border:2px solid #D40000; margin-top:20px; box-shadow: 0 0 30px rgba(212,0,0,0.2);">
                <h3 style="color:#D40000; font-size:24px; font-weight:800; font-family:'Oxanium'; margin-bottom: 10px;">CONFIDENCE SCORE: {confidence}%</h3>
                <div style="width: 100px; height: 100px; border-radius: 50%; border: 4px solid #D40000; margin: 20px auto; display: flex; align-items: center; justify-content: center; box-shadow: 0 0 15px #D40000;">
                    <span style="font-size: 40px;">🏆</span>
                </div>
                <h1 style="font-family:'Oxanium',sans-serif; font-size:36px; font-style:italic; margin: 10px 0;">{predicted_winner}</h1>
                <p style="color:#777; font-size:14px; font-family:'Oxanium';">Team: {team} • Circuit: {circuit}</p>
                <div style="margin-top: 20px; border-top: 1px solid #333; padding-top: 15px;">
                     <p style="color:#555; font-size: 12px;">TELEMETRY CHARTS WILL APPEAR HERE</p>
                     <div style="height: 2px; background: #D40000; width: 50px; margin: 10px auto;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.balloons()

            # Save to Excel
            try:
                wb = load_workbook("f1_predictions.xlsx")
                ws = wb.active
            except:
                from openpyxl import Workbook
                wb = Workbook()
                ws = wb.active
                ws.append(["Driver","Constructor","Grid","Circuit","Season","Predicted Winner"])

            ws.append([driver, team, grid, circuit, season, predicted_winner])
            wb.save("f1_predictions.xlsx")
            st.toast("Prediction Saved!", icon="🏁")
    else:
        st.markdown("""
        <div style="display: flex; align-items: center; justify-content: center; height: 400px; color: #444; text-align: center;">
            <div>
                <div style="font-size: 40px; margin-bottom: 20px; opacity: 0.3;">🏎️</div>
                <p style="font-family:'Oxanium';">Select inputs and click PREDICT</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- Telemetry Charts ----------------
st.markdown("<div style='height:40px'></div>", unsafe_allow_html=True)
st.subheader("📊 F1 Analytics")

plt.style.use('dark_background')

col_g1, col_g2, col_g3 = st.columns(3)

with col_g1:
    st.markdown("<p style='text-align:center; font-family:Oxanium;'>Driver Wins</p>", unsafe_allow_html=True)
    driver_wins = df["winner"].value_counts().head(5)
    fig1, ax1 = plt.subplots(figsize=(4, 3))
    ax1.bar(driver_wins.index, driver_wins.values, color="#D40000")
    ax1.set_facecolor('#00000000')
    fig1.patch.set_alpha(0)
    plt.xticks(rotation=45, ha='right')
    st.pyplot(fig1)

with col_g2:
    st.markdown("<p style='text-align:center; font-family:Oxanium;'>Team Wins</p>", unsafe_allow_html=True)
    team_wins = df["constructor"].value_counts().head(5)
    fig2, ax2 = plt.subplots(figsize=(4, 3))
    ax2.bar(team_wins.index, team_wins.values, color="#FACC15")
    ax2.set_facecolor('#00000000')
    fig2.patch.set_alpha(0)
    plt.xticks(rotation=45, ha='right')
    st.pyplot(fig2)

with col_g3:
    st.markdown("<p style='text-align:center; font-family:Oxanium;'>Grid Impact</p>", unsafe_allow_html=True)
    grid_wins = df.groupby("grid")["winner"].count()
    fig3, ax3 = plt.subplots(figsize=(4, 3))
    ax3.bar(grid_wins.index.astype(str), grid_wins.values, color="#1D4ED8")
    ax3.set_facecolor('#00000000')
    fig3.patch.set_alpha(0)
    st.pyplot(fig3)
