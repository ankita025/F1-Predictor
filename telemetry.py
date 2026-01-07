import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

df = pd.read_csv("f1_races.csv")

st.markdown("""
<style>
.telemetry-section {
    background: rgba(255,255,255,0.05);
    border-radius: 14px;
    padding: 30px;
    border-left: 4px solid #D40000;
    margin-bottom: 20px;
    animation: slideUp 0.9s ease-out;
}

.chart-title {
    font-family: 'Oxanium', sans-serif;
    font-style: italic;
    text-transform: uppercase;
    font-size: 20px;
    font-weight: 800;
    color: #fff;
    margin-bottom: 15px;
}
</style>
""", unsafe_allow_html=True)

plt.style.use('dark_background')

col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="telemetry-section"><div class="chart-title">Driver Win Distribution</div></div>', unsafe_allow_html=True)
    driver_wins = df["winner"].value_counts()
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    ax1.bar(driver_wins.index, driver_wins.values, color="#D40000", edgecolor="#fff", linewidth=1.5)
    ax1.set_xlabel("Driver", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Total Wins", fontsize=12, fontweight="bold")
    ax1.tick_params(colors="#fff")
    fig1.patch.set_alpha(0)
    plt.xticks(rotation=45, ha='right')
    st.pyplot(fig1)

with col2:
    st.markdown('<div class="telemetry-section"><div class="chart-title">Constructor Win Distribution</div></div>', unsafe_allow_html=True)
    team_wins = df["constructor"].value_counts()
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.bar(team_wins.index, team_wins.values, color="#FACC15", edgecolor="#fff", linewidth=1.5)
    ax2.set_xlabel("Constructor", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Total Wins", fontsize=12, fontweight="bold")
    ax2.tick_params(colors="#fff")
    fig2.patch.set_alpha(0)
    plt.xticks(rotation=45, ha='right')
    st.pyplot(fig2)

st.markdown('<div class="telemetry-section"><div class="chart-title">Grid Position Impact</div></div>', unsafe_allow_html=True)
grid_wins = df.groupby("grid")["winner"].count()
fig3, ax3 = plt.subplots(figsize=(12, 5))
ax3.bar(grid_wins.index.astype(str), grid_wins.values, color="#1D4ED8", edgecolor="#fff", linewidth=1.5)
ax3.set_xlabel("Grid Position", fontsize=12, fontweight="bold")
ax3.set_ylabel("Win Count", fontsize=12, fontweight="bold")
ax3.tick_params(colors="#fff")
fig3.patch.set_alpha(0)
st.pyplot(fig3)
