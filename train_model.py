import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# ── 1. Load Dataset ──────────────────────────────────────────────────────────
# Using Pima Indians Diabetes dataset (built-in via URL)
columns = ['Pregnancies','Glucose','BloodPressure','SkinThickness',
           'Insulin','BMI','DiabetesPedigreeFunction','Age','Outcome']
df = pd.read_csv('../data/diabetes.csv')
df.to_csv("data/diabetes.csv", index=False)
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ── 2. Prepare Features ──────────────────────────────────────────────────────
X = df.drop("Outcome", axis=1).values
y = df["Outcome"].values
feature_names = list(df.drop("Outcome", axis=1).columns)

# ── 3. Train / Test Split ────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ── 4. Scale Features ────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 5. Build ANN Model ───────────────────────────────────────────────────────
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])

# ── 6. Compile ───────────────────────────────────────────────────────────────
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ── 7. Train ─────────────────────────────────────────────────────────────────
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# ── 8. Evaluate ──────────────────────────────────────────────────────────────
loss, accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
y_pred_prob = model.predict(X_test_scaled)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

print(f"\n{'='*40}")
print(f"  Test Accuracy  : {accuracy:.4f}")
print(f"  Test Loss      : {loss:.4f}")
print(f"{'='*40}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))

# ── 9. Save Artifacts ────────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)
model.save("models/ann_model.keras")
with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("models/feature_names.pkl", "wb") as f:
    pickle.dump(feature_names, f)

print("\nModel and scaler saved to models/")
