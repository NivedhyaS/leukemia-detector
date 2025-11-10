# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
import joblib

# Load dataset
data = pd.read_csv("public_leukemia_dataset (1).csv")

# Features and target
X = data.drop("Diagnosis", axis=1)
y = data["Diagnosis"]

# Encode target labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.25, random_state=42, stratify=y_encoded
)

# Handle imbalance with SMOTE
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

# Scale features
scaler = StandardScaler()
X_train_bal = scaler.fit_transform(X_train_bal)
X_test = scaler.transform(X_test)

# Train model
model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(X_train_bal, y_train_bal)

# Evaluate model
y_pred = model.predict(X_test)
print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

# Save model and preprocessing tools
joblib.dump(model, "public_leukemia_model.pkl")
joblib.dump(scaler, "public_scaler.pkl")
joblib.dump(encoder, "public_encoder.pkl")

print("\n💾 Model, Scaler, and Encoder saved successfully!")
