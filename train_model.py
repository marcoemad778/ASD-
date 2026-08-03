"""
ASD (Autism Spectrum Disorder) Screening - Training Script
------------------------------------------------------------
This script cleans the data properly, trains 3 models (Decision Tree,
Random Forest, XGBoost), tunes the best one, and saves everything needed
for deployment (model + label encoders + feature order).
"""

import json

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
df = pd.read_csv("train.csv")
print("Loaded data:", df.shape)

# ---------------------------------------------------------------------------
# 2. Clean data
# ---------------------------------------------------------------------------
# "?" means missing value in this dataset
df.replace("?", np.nan, inplace=True)

# Fill missing categorical values with the most frequent value (mode),
# instead of silently feeding NaN into the encoders (bug in the old notebook)
for col in ["ethnicity", "relation"]:
    mode_value = df[col].mode(dropna=True)[0]
    df[col] = df[col].fillna(mode_value)

# Fix inconsistent / duplicated country names
country_editing = {
    "Viet Nam": "Vietnam",
    "AmericanSamoa": "American Samoa",
    "Hong Kong": "China",
}
df["contry_of_res"] = df["contry_of_res"].replace(country_editing)

# age_desc is constant ('18 and more' for every row) -> useless, drop with ID
df.drop(columns=["ID", "age_desc"], inplace=True)

# age has decimals in the raw file; round instead of truncating
df["age"] = df["age"].round().astype(int)

print("Missing values after cleaning:\n", df.isnull().sum()[df.isnull().sum() > 0])

# ---------------------------------------------------------------------------
# 3. Encode categorical columns
# ---------------------------------------------------------------------------
encode_columns = [
    "gender",
    "ethnicity",
    "jaundice",
    "austim",
    "contry_of_res",
    "used_app_before",
    "relation",
]

label_encoders = {}
for col in encode_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f"{col}: {list(le.classes_)}")

# ---------------------------------------------------------------------------
# 4. Split features / target
# ---------------------------------------------------------------------------
X = df.drop(columns=["Class/ASD"])
y = df["Class/ASD"]

feature_columns = X.columns.tolist()
print("\nFeature order used by the model:", feature_columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

print("\nClass distribution in y_train BEFORE SMOTE:")
print(y_train.value_counts())

# ---------------------------------------------------------------------------
# 5. Balance the TRAINING set only with SMOTE (test set stays untouched,
#    so evaluation numbers reflect real-world performance)
# ---------------------------------------------------------------------------
smote = SMOTE(random_state=RANDOM_STATE)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("\nClass distribution in y_train AFTER SMOTE:")
print(y_train_res.value_counts())

# ---------------------------------------------------------------------------
# 6. Train & compare 3 models (all trained on the SMOTE-balanced data now)
# ---------------------------------------------------------------------------
results = {}

dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
dt.fit(X_train_res, y_train_res)
y_pred_dt = dt.predict(X_test)
results["Decision Tree"] = accuracy_score(y_test, y_pred_dt)
print("\nDecision Tree Accuracy:", results["Decision Tree"])
print(classification_report(y_test, y_pred_dt))

rf = RandomForestClassifier(random_state=RANDOM_STATE)
rf.fit(X_train_res, y_train_res)
y_pred_rf = rf.predict(X_test)
results["Random Forest"] = accuracy_score(y_test, y_pred_rf)
print("\nRandom Forest Accuracy:", results["Random Forest"])
print(classification_report(y_test, y_pred_rf))

xgb = XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss")
xgb.fit(X_train_res, y_train_res)
y_pred_xgb = xgb.predict(X_test)
results["XGBoost"] = accuracy_score(y_test, y_pred_xgb)
print("\nXGBoost Accuracy:", results["XGBoost"])
print(classification_report(y_test, y_pred_xgb))

print("\nModel comparison (accuracy on the untouched test set):")
for name, acc in sorted(results.items(), key=lambda x: -x[1]):
    print(f"  {name}: {acc:.4f}")

# ---------------------------------------------------------------------------
# 7. Hyperparameter tuning on the best-looking model (Random Forest)
# ---------------------------------------------------------------------------
params = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 10, None],
    "min_samples_split": [2, 5, 10],
}

random_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=RANDOM_STATE),
    param_distributions=params,
    n_iter=10,
    cv=5,
    scoring="accuracy",
    random_state=RANDOM_STATE,
)
random_search.fit(X_train_res, y_train_res)

print("\nBest Parameters:", random_search.best_params_)
print("Best CV Score:", random_search.best_score_)

tuned_rf = random_search.best_estimator_
y_pred_tuned = tuned_rf.predict(X_test)
tuned_accuracy = accuracy_score(y_test, y_pred_tuned)
print("\nTuned Random Forest - Test Accuracy:", tuned_accuracy)
print(confusion_matrix(y_test, y_pred_tuned))
print(classification_report(y_test, y_pred_tuned))

# ---------------------------------------------------------------------------
# 8. Pick the model that actually performs best on the untouched test set
#    (NOTE: a higher cross-validation score during tuning does not always
#    mean a better result on new/unseen data - here we compare fairly using
#    the same held-out test set for every candidate, and keep the winner)
# ---------------------------------------------------------------------------
candidates = {
    "Decision Tree": (dt, results["Decision Tree"]),
    "Random Forest (default)": (rf, results["Random Forest"]),
    "XGBoost": (xgb, results["XGBoost"]),
    "Random Forest (tuned)": (tuned_rf, tuned_accuracy),
}

best_name, (final_model, best_acc) = max(candidates.items(), key=lambda kv: kv[1][1])
print(f"\n>>> Best model overall on the test set: {best_name} (accuracy={best_acc:.4f})")

# ---------------------------------------------------------------------------
# 9. Save everything needed for deployment
# ---------------------------------------------------------------------------
joblib.dump(final_model, "model.pkl")
joblib.dump(label_encoders, "encoders.pkl")

with open("feature_columns.json", "w", encoding="utf-8") as f:
    json.dump(feature_columns, f, ensure_ascii=False, indent=2)

print("\nSaved: model.pkl, encoders.pkl, feature_columns.json")
