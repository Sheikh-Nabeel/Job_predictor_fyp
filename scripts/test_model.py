import joblib, pandas as pd, os
from sklearn.preprocessing import MultiLabelBinarizer
BASE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, "..", "models")
enc = joblib.load(os.path.join(MODELS_DIR, 'encoders.pkl'))
model = joblib.load(os.path.join(MODELS_DIR, 'model_full.pkl'))

PSYCH_QUESTIONS = enc['psych_questions']
ANSWER_SCORE = enc['answer_score']
FEAT_FULL = enc['feat_full']

answers = {'q1_public_speaking': 'b', 'q2_communication_style': 'b', 'q3_team_approach': 'b', 'q4_team_disagreement': 'a', 'q5_complex_problem': 'a', 'q6_problem_reaction': 'a', 'q7_change_routine': 'a', 'q8_unexpected_challenge': 'a', 'q9_decision_making': 'b', 'q10_managing_people': 'b', 'q11_handle_criticism': 'a', 'q12_handle_stress': 'a', 'q13_prioritize_tasks': 'a', 'q14_attention_to_detail': 'a', 'q15_colleague_upset': 'b'}

hobbies_list = ['coding', 'robotics', '3D printing']
skills_list = ['Python', 'Java', 'SQL']
education_level = "Bachelor's"
field_of_study = 'Computer Science'
years_of_experience = 2

row = {}
for q in PSYCH_QUESTIONS:
    ans = answers.get(q, 'b')
    row[q + '_score'] = ANSWER_SCORE.get(ans.lower(), 3)

mlb1 = enc['mlb1']
hobby_vec = mlb1.transform([hobbies_list])[0]
for col, val in zip(['h_' + c for c in mlb1.classes_], hobby_vec):
    row[col] = val

le_edu = enc['le_edu']
le_fld = enc['le_fld']
le_sk  = enc['le_sk']

row['edu'] = le_edu.transform([education_level])[0]
row['fld'] = le_fld.transform([field_of_study])[0]
row['yoe'] = int(years_of_experience)

skill_vec = le_sk.transform([skills_list])[0]
for col, val in zip(['sk_' + c for c in le_sk.classes_], skill_vec):
    row[col] = val

df_row = pd.DataFrame([row])
for col in FEAT_FULL:
    if col not in df_row.columns:
        df_row[col] = 0

X = df_row[FEAT_FULL]

proba = model.predict_proba(X)[0]
le_job1 = enc['le_job1']
top_idx = proba.argsort()[::-1][:3]
for i in top_idx:
    print(f"{le_job1.classes_[i]}: {proba[i]*100:.1f}%")
