import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

df = pd.read_csv("f1_races.csv")
df = df.dropna()

encoder = LabelEncoder()
for col in ["driver", "constructor", "circuit", "season", "winner"]:
    df[col] = encoder.fit_transform(df[col])

X = df[["driver", "constructor", "grid", "circuit", "season"]]
y = df["winner"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()
model.fit(X_train, y_train)

print("Accuracy:", round(model.score(X_test, y_test)*100, 2), "%")
joblib.dump(model, "model.pkl")
print("Model saved as model.pkl")
