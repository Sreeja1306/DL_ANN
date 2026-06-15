import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
<<<<<<< HEAD
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ── 1. Load from local data folder ──────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "diabetes.csv")
df = pd.read_csv(DATA_PATH)
print(f"Dataset loaded from local folder: {df.shape[0]} rows, {df.shape[1]} columns")

# ── 2. Fix Zero Values (missing data masquerading as 0) ─────────────────────
# Glucose, BloodPressure, SkinThickness, Insulin, BMI cannot be 0 biologically
zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in zero_cols:
    median_val = df.loc[df[col] != 0, col].median()
    df[col] = df[col].replace(0, median_val)
    print(f"  {col}: zeros replaced with median {median_val:.2f}")

# ── 3. Prepare Features ──────────────────────────────────────────────────────
=======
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
>>>>>>> 0381d57d41acffb180edfdcbee7d06f86eea2017
X = df.drop("Outcome", axis=1).values
y = df["Outcome"].values
feature_names = list(df.drop("Outcome", axis=1).columns)

<<<<<<< HEAD
# ── 4. Train / Test Split ────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ── 5. Scale Features ────────────────────────────────────────────────────────
=======
# ── 3. Train / Test Split ────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ── 4. Scale Features ────────────────────────────────────────────────────────
>>>>>>> 0381d57d41acffb180edfdcbee7d06f86eea2017
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

<<<<<<< HEAD
# ── 6. Build ANN ─────────────────────────────────────────────────────────────
model = Sequential([
    Dense(128, activation="relu", input_shape=(X_train.shape[1],)),
    BatchNormalization(),
    Dropout(0.3),
    Dense(64, activation="relu"),
    BatchNormalization(),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dropout(0.1),
    Dense(1, activation="sigmoid"),
])

# ── 7. Compile ───────────────────────────────────────────────────────────────
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ── 8. Train ─────────────────────────────────────────────────────────────────
callbacks = [
    EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=1),
]

history = model.fit(
    X_train_scaled, y_train,
    epochs=150,
    batch_size=32,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1,
)

# ── 9. Evaluate ──────────────────────────────────────────────────────────────
loss, accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
y_pred_prob = model.predict(X_test_scaled, verbose=0)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

print(f"\n{'='*42}")
print(f"  Test Accuracy  : {accuracy:.4f}")
print(f"  Test Loss      : {loss:.4f}")
print(f"{'='*42}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))

# ── 10. Save Artifacts ───────────────────────────────────────────────────────
os.makedirs(os.path.join(os.path.dirname(__file__), "models"), exist_ok=True)
model.save(os.path.join(os.path.dirname(__file__), "models", "ann_model.keras"))
with open(os.path.join(os.path.dirname(__file__), "models", "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)
with open(os.path.join(os.path.dirname(__file__), "models", "feature_names.pkl"), "wb") as f:
    pickle.dump(feature_names, f)

meta = {
    "test_accuracy": float(accuracy),
    "test_loss": float(loss),
    "train_samples": X_train.shape[0],
    "test_samples": X_test.shape[0],
    "epochs_run": len(history.history["loss"]),
    "feature_names": feature_names,
}
with open(os.path.join(os.path.dirname(__file__), "models", "meta.pkl"), "wb") as f:
    pickle.dump(meta, f)

print(f"\nSaved. Epochs actually run: {len(history.history['loss'])}")
=======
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
>>>>>>> 0381d57d41acffb180edfdcbee7d06f86eea2017
