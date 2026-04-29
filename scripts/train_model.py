"""
Model Trainer for Job Suggestion System
========================================
Trains and saves:
  - model_full.pkl      → Mode 1 (psychometric + hobbies + CV)
  - model_hobbies.pkl   → Mode 2 (hobbies only)
  - encoders.pkl        → all label encoders / vectorizers
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────────
# QUESTION COLUMNS
# ─────────────────────────────────────────────
PSYCH_QUESTIONS = [
    "q1_public_speaking", "q2_communication_style",
    "q3_team_approach", "q4_team_disagreement",
    "q5_complex_problem", "q6_problem_reaction",
    "q7_change_routine", "q8_unexpected_challenge",
    "q9_decision_making", "q10_managing_people",
    "q11_handle_criticism", "q12_handle_stress",
    "q13_prioritize_tasks", "q14_attention_to_detail",
    "q15_colleague_upset", "q16_networking",
]
ANSWER_SCORE = {"a": 4, "b": 3, "c": 2, "d": 1}

# ─────────────────────────────────────────────
# HELPER: encode psychometric questions to scores
# ─────────────────────────────────────────────
def encode_psychometric(df, cols):
    out = pd.DataFrame(index=df.index)
    for col in cols:
        out[col + "_score"] = df[col].map(ANSWER_SCORE).fillna(2)
    return out

# ─────────────────────────────────────────────
# HELPER: encode hobbies via MultiLabelBinarizer
# ─────────────────────────────────────────────
def split_hobbies(series):
    return series.fillna("").str.split("|").apply(lambda x: [h.strip() for h in x if h.strip()])

# ─────────────────────────────────────────────
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MODE 2 — HOBBIES ONLY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 50)
print("Training Mode 2 Model (Hobbies Only)...")
import os
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "..", "data")
MODELS_DIR = os.path.join(BASE, "..", "models")
df_hobby = pd.read_csv(os.path.join(DATA_DIR, "dataset_hobbies.csv"))

mlb2 = MultiLabelBinarizer()
hobby_lists2 = split_hobbies(df_hobby["hobbies"])
X_hobby = pd.DataFrame(mlb2.fit_transform(hobby_lists2), columns=mlb2.classes_)

le_job2 = LabelEncoder()
y_hobby = le_job2.fit_transform(df_hobby["job"])

X_train2, X_test2, y_train2, y_test2 = train_test_split(X_hobby, y_hobby, test_size=0.2, random_state=42)

model2 = RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1)
model2.fit(X_train2, y_train2)

y_pred2 = model2.predict(X_test2)
acc2 = accuracy_score(y_test2, y_pred2)
print(f"  Mode 2 Accuracy: {acc2:.4f}")

# ─────────────────────────────────────────────
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MODE 1 — FULL MODEL (Psychometric + Hobbies + CV)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 50)
print("Training Mode 1 Model (Full)...")
df = pd.read_csv(os.path.join(DATA_DIR, "dataset_full.csv"))

# --- Psychometric scores ---
psych_features = encode_psychometric(df, PSYCH_QUESTIONS)

# --- Hobbies ---
mlb1 = MultiLabelBinarizer()
hobby_lists1 = split_hobbies(df["hobbies"])
hobby_features = pd.DataFrame(mlb1.fit_transform(hobby_lists1),
                               columns=["hobby_" + c for c in mlb1.classes_],
                               index=df.index)

# --- CV features ---
le_edu   = LabelEncoder()
le_field = LabelEncoder()
le_skill = MultiLabelBinarizer()

edu_enc   = le_edu.fit_transform(df["education_level"].fillna("Bachelor's"))
field_enc = le_field.fit_transform(df["field_of_study"].fillna("Computer Science"))
yoe       = df["years_of_experience"].fillna(0).values

skill_lists = df["skills"].fillna("").str.split("|").apply(lambda x: [s.strip() for s in x if s.strip()])
skill_features = pd.DataFrame(le_skill.fit_transform(skill_lists),
                               columns=["skill_" + c for c in le_skill.classes_],
                               index=df.index)

cv_features = pd.DataFrame({
    "education_level_enc": edu_enc,
    "field_of_study_enc":  field_enc,
    "years_of_experience": yoe,
}, index=df.index)

# --- Combine all features ---
X_full = pd.concat([psych_features, hobby_features, cv_features, skill_features], axis=1)

le_job1 = LabelEncoder()
y_full  = le_job1.fit_transform(df["job"])

X_train1, X_test1, y_train1, y_test1 = train_test_split(X_full, y_full, test_size=0.2, random_state=42)

model1 = GradientBoostingClassifier(n_estimators=300, learning_rate=0.1, max_depth=5, random_state=42)
model1.fit(X_train1, y_train1)

y_pred1 = model1.predict(X_test1)
acc1 = accuracy_score(y_test1, y_pred1)
print(f"  Mode 1 Accuracy: {acc1:.4f}")

# ─────────────────────────────────────────────
# SAVE EVERYTHING
# ─────────────────────────────────────────────
joblib.dump(model1, os.path.join(MODELS_DIR, "model_full.pkl"))
joblib.dump(model2, os.path.join(MODELS_DIR, "model_hobbies.pkl"))
joblib.dump({
    # Mode 1 encoders
    "mlb1": mlb1,
    "le_edu": le_edu,
    "le_field": le_field,
    "le_skill": le_skill,
    "le_job1": le_job1,
    "psych_questions": PSYCH_QUESTIONS,
    "answer_score": ANSWER_SCORE,
    "feature_columns_full": list(X_full.columns),
    # Mode 2 encoders
    "mlb2": mlb2,
    "le_job2": le_job2,
    "feature_columns_hobby": list(X_hobby.columns),
}, os.path.join(MODELS_DIR, "encoders.pkl"))

print("\n✓ Saved: model_full.pkl, model_hobbies.pkl, encoders.pkl")
print(f"\nMode 1 Feature count: {X_full.shape[1]}")
print(f"Mode 2 Feature count: {X_hobby.shape[1]}")
print(f"\nMode 1 Accuracy: {acc1:.4f}")
print(f"Mode 2 Accuracy: {acc2:.4f}")
