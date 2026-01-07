import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load model and dataset
model = joblib.load("model.pkl")
df = pd.read_csv("f1_races.csv")

# Encode columns
driver_encoder = LabelEncoder().fit(df["driver"])
constructor_encoder = LabelEncoder().fit(df["constructor"])
circuit_encoder = LabelEncoder().fit(df["circuit"])
season_encoder = LabelEncoder().fit(df["season"])
winner_encoder = LabelEncoder().fit(df["winner"])

# Prepare ML input
X = df[["driver", "constructor", "grid", "circuit", "season"]].copy()

X.loc[:, "driver"] = X["driver"].apply(lambda d: driver_encoder.transform([d])[0])
X.loc[:, "constructor"] = X["constructor"].apply(lambda d: constructor_encoder.transform([d])[0])
X.loc[:, "circuit"] = X["circuit"].apply(lambda d: circuit_encoder.transform([d])[0])
X.loc[:, "season"] = X["season"].apply(lambda d: season_encoder.transform([d])[0])

y = winner_encoder.transform(df["winner"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Accuracy
accuracy = model.score(X_test, y_test)

# ------------- Donut Chart -------------
st.subheader("🎯 Model Accuracy")

fig, ax = plt.subplots(figsize=(1.3, 1.3))  # very small size
ax.pie([accuracy, 1 - accuracy], labels=["", ""], radius=1, wedgeprops={"width": 0.42})
ax.set_title(f"{round(accuracy*100, 1)}%", fontsize=9, fontweight="bold")

st.pyplot(fig)

# Show accuracy value below chart
st.caption(f"Accuracy Score: {round(accuracy*100,2)}%")

# ------------- Mini Telemetry Line Graph -------------
st.subheader("📡 Telemetry Preview")
fig2, ax2 = plt.subplots(figsize=(2.2, 0.7))
ax2.plot(df["season"].astype(str).head(10), np.random.randint(20,100,10)/1.5, linewidth=1)
ax2.set_xticks([])
ax2.set_yticks([])
st.pyplot(fig2)

# ------------- Mini Scatter Graph -------------
st.subheader("🚦 Grid vs Winner Pattern")
fig3, ax3 = plt.subplots(figsize=(1.8, 1))
ax3.scatter(df["grid"].head(15), df["winner"].head(15), s=18)
ax3.set_xticks([])
ax3.set_yticks([])
st.pyplot(fig3)

# ------------- Mini Team Win Pie -------------
st.subheader("🏎 Team Wins")
team_wins = df["constructor"].value_counts().head(4)
fig4, ax4 = plt.subplots(figsize=(1.3, 1.3))
ax4.pie(team_wins.values, labels=[""]*len(team_wins))
st.pyplot(fig4)

st.divider()
st.caption("🏁 F1 Analytics Dashboard")
