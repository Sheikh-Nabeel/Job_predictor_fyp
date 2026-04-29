"""
test_api.py — Unit tests for both prediction modes
Run: python test_api.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib, pandas as pd
import numpy as np

# ── Load models ──────────────────────────────
BASE          = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR    = os.path.join(BASE, "..", "models")
model_full    = joblib.load(os.path.join(MODELS_DIR, "model_full.pkl"))
model_hobbies = joblib.load(os.path.join(MODELS_DIR, "model_hobbies.pkl"))
enc           = joblib.load(os.path.join(MODELS_DIR, "encoders.pkl"))

PSYCH_QUESTIONS = enc["psych_questions"]
ANSWER_SCORE    = enc["answer_score"]
FEAT_FULL       = enc["feat_full"]
FEAT_HOBBY      = enc["feat_hobby"]

def split_text(text):
    sep = "|" if "|" in text else ","
    return [h.strip().lower() for h in text.split(sep) if h.strip()]

def build_full_features(answers, hobbies_list, edu, field, yoe, skills):
    row = {}
    for q in PSYCH_QUESTIONS:
        row[q + "_score"] = ANSWER_SCORE.get(answers.get(q, "b").lower(), 3)
    mlb1 = enc["mlb1"]
    for col, val in zip(["h_" + c for c in mlb1.classes_], mlb1.transform([hobbies_list])[0]):
        row[col] = val
    try:    row["edu"] = enc["le_edu"].transform([edu])[0]
    except: row["edu"] = 0
    try:    row["fld"] = enc["le_fld"].transform([field])[0]
    except: row["fld"] = 0
    row["yoe"] = int(yoe)
    for col, val in zip(["sk_" + c for c in enc["le_sk"].classes_], enc["le_sk"].transform([skills])[0]):
        row[col] = val
    df = pd.DataFrame([row])
    for col in FEAT_FULL:
        if col not in df.columns: df[col] = 0
    return df[FEAT_FULL]

def build_hobby_features(hobbies_list):
    mlb2 = enc["mlb2"]
    df = pd.DataFrame([dict(zip(mlb2.classes_, mlb2.transform([hobbies_list])[0]))])
    for col in FEAT_HOBBY:
        if col not in df.columns: df[col] = 0
    return df[FEAT_HOBBY]

def top_n(model, X, le, n=3):
    proba = model.predict_proba(X)[0]
    idx   = proba.argsort()[::-1][:n]
    return [{"job": le.classes_[i], "confidence": round(float(proba[i]) * 100, 1)} for i in idx]

PASS = "✅ PASS"
FAIL = "❌ FAIL"
results = []

# ──────────────────────────────────────────────
print("\n" + "="*60)
print("  JOB SUGGESTION MODEL — TEST SUITE")
print("="*60)

# ── TEST 1: Mode 2 — Software Engineer via hobbies ──
print("\n[1] Mode 2 — coding/robotics/hackathons → Software Engineer?")
X = build_hobby_features(["coding", "robotics", "hackathons"])
preds = top_n(model_hobbies, X, enc["le_job2"])
top_job = preds[0]["job"]
expected = "Software Engineer"
status = PASS if top_job == expected else FAIL
print(f"    Top prediction: {top_job} ({preds[0]['confidence']}%)")
print(f"    Expected: {expected} → {status}")
results.append(status == PASS)

# ── TEST 2: Mode 2 — creative hobbies → Designer/Writer ──
print("\n[2] Mode 2 — drawing/painting/photography → creative role?")
X = build_hobby_features(["drawing", "painting", "photography"])
preds = top_n(model_hobbies, X, enc["le_job2"])
top_job = preds[0]["job"]
creative_roles = {"Graphic Designer", "UX/UI Designer", "Content Writer", "Social Media Manager"}
status = PASS if top_job in creative_roles else FAIL
print(f"    Top prediction: {top_job} ({preds[0]['confidence']}%)")
print(f"    Expected one of: {creative_roles} → {status}")
results.append(status == PASS)

# ── TEST 3: Mode 1 — Strong psychometric for leadership + PM skills ──
print("\n[3] Mode 1 — leadership answers + PM skills → Project Manager?")
answers = {q: "a" for q in PSYCH_QUESTIONS}   # All 'a' = max scores
answers["q9_decision_making"] = "a"
answers["q10_managing_people"] = "a"
X = build_full_features(
    answers,
    ["event planning", "chess", "public speaking"],
    "Master's", "Business Administration", 6,
    ["Project Management", "Leadership", "Communication"]
)
preds = top_n(model_full, X, enc["le_job1"])
top_job = preds[0]["job"]
print(f"    Top predictions: {[(p['job'], p['confidence']) for p in preds]}")
status = PASS if top_job == "Project Manager" else FAIL
print(f"    Expected: Project Manager → {status}")
results.append(status == PASS)

# ── TEST 4: Mode 1 — Technical profile → Data Scientist ──
print("\n[4] Mode 1 — technical answers + data skills → Data Scientist?")
answers = {q: "b" for q in PSYCH_QUESTIONS}
answers["q5_complex_problem"]  = "a"   # analytical
answers["q6_problem_reaction"] = "a"
answers["q13_prioritize_tasks"] = "a"  # work ethic
X = build_full_features(
    answers,
    ["coding", "data analysis", "chess", "astronomy"],
    "Master's", "Computer Science", 3,
    ["Python", "Machine Learning", "SQL", "Data Analysis"]
)
preds = top_n(model_full, X, enc["le_job1"])
top_job = preds[0]["job"]
data_roles = {"Data Scientist", "Software Engineer", "Business Analyst", "Cybersecurity Analyst"}
print(f"    Top predictions: {[(p['job'], p['confidence']) for p in preds]}")
status = PASS if top_job in data_roles else FAIL
print(f"    Expected a data/tech role → {status}")
results.append(status == PASS)

# ── TEST 5: Mode 1 — People-oriented → HR Manager ──
print("\n[5] Mode 1 — people/EQ answers + HR skills → HR Manager?")
answers = {q: "a" for q in PSYCH_QUESTIONS}
answers["q11_handle_criticism"] = "a"
answers["q12_handle_stress"]    = "a"
answers["q15_colleague_upset"]  = "a"
answers["q16_networking"]       = "a"
X = build_full_features(
    answers,
    ["volunteering", "yoga", "public speaking", "teaching"],
    "Master's", "Psychology", 5,
    ["Leadership", "Communication", "Teaching", "Research"]
)
preds = top_n(model_full, X, enc["le_job1"])
top_job = preds[0]["job"]
people_roles = {"HR Manager", "Teacher/Educator", "Healthcare Administrator", "Social Media Manager"}
print(f"    Top predictions: {[(p['job'], p['confidence']) for p in preds]}")
status = PASS if top_job in people_roles else FAIL
print(f"    Expected a people-oriented role → {status}")
results.append(status == PASS)

# ── TEST 6: Mode 2 — Legal hobbies → Lawyer ──
print("\n[6] Mode 2 — debating/reading/writing → Lawyer?")
X = build_hobby_features(["debating", "reading", "writing", "chess"])
preds = top_n(model_hobbies, X, enc["le_job2"])
top_job = preds[0]["job"]
print(f"    Top predictions: {[(p['job'], p['confidence']) for p in preds]}")
status = PASS if top_job == "Lawyer/Legal Advisor" else FAIL
print(f"    Expected: Lawyer/Legal Advisor → {status}")
results.append(status == PASS)

# ── SUMMARY ──
print("\n" + "="*60)
passed = sum(results)
total  = len(results)
print(f"  RESULTS: {passed}/{total} tests passed")
print("="*60 + "\n")
sys.exit(0 if passed == total else 1)
