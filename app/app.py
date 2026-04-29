"""
Job Suggestion API — Flask Server
===================================
Endpoints:
  POST /predict/full    → Mode 1: psychometric answers + hobbies + CV (PDF or fields)
  POST /predict/hobbies → Mode 2: hobbies only
  GET  /health          → Health check

Run:
  python app.py
"""

from flask import Flask, request, jsonify
import joblib, pdfplumber, numpy as np, pandas as pd, os, io

app = Flask(__name__)

# ─────────────────────────────────────────────
# Load models and encoders
# ─────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, "..", "models")

model_full    = joblib.load(os.path.join(MODELS_DIR, "model_full.pkl"))
model_hobbies = joblib.load(os.path.join(MODELS_DIR, "model_hobbies.pkl"))
enc           = joblib.load(os.path.join(MODELS_DIR, "encoders.pkl"))

PSYCH_QUESTIONS = enc["psych_questions"]
ANSWER_SCORE    = enc["answer_score"]
FEAT_FULL       = enc["feat_full"]
FEAT_HOBBY      = enc["feat_hobby"]

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
HOBBY_LABELS = {str(c).lower(): str(c) for c in enc["mlb1"].classes_}
SKILL_LABELS = {str(c).lower(): str(c) for c in enc["le_sk"].classes_}

def split_and_normalize(text_or_list, labels_map):
    """Normalize comma/pipe separated text or list to exact case."""
    if isinstance(text_or_list, list):
        items = [str(i).strip().lower() for i in text_or_list if str(i).strip()]
    else:
        sep = "|" if "|" in text_or_list else ","
        items = [i.strip().lower() for i in text_or_list.split(sep) if i.strip()]
    return [labels_map.get(i, i) for i in items]


def extract_cv_text(pdf_bytes):
    """Extract all text from a PDF file bytes."""
    text = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text.append(t)
    return "\n".join(text)


def parse_cv_from_text(cv_text):
    """
    Heuristic CV parser.
    Returns dict: education_level, field_of_study, years_of_experience, skills (list)
    Fallback to defaults if not found.
    """
    text_lower = cv_text.lower()

    # Education level
    edu = "Bachelor's"
    if "phd" in text_lower or "doctorate" in text_lower or "ph.d" in text_lower:
        edu = "PhD"
    elif "master" in text_lower or "msc" in text_lower or "m.sc" in text_lower or "mba" in text_lower:
        edu = "Master's"
    elif "bachelor" in text_lower or "b.sc" in text_lower or "bsc" in text_lower or "b.e" in text_lower:
        edu = "Bachelor's"
    elif "diploma" in text_lower or "vocational" in text_lower or "certificate" in text_lower:
        edu = "Diploma/Vocational"
    elif "high school" in text_lower or "secondary" in text_lower or "matric" in text_lower:
        edu = "High School"

    # Field of study - scan for keywords
    FIELD_KEYWORDS = {
        "Computer Science": ["computer science", "software", "information technology", "it ", "cs "],
        "Business Administration": ["business", "mba", "administration", "management"],
        "Engineering": ["engineering", "mechanical", "civil", "electrical", "chemical"],
        "Psychology": ["psychology", "psycholog"],
        "Marketing": ["marketing", "market research"],
        "Finance": ["finance", "financial", "accounting", "economics"],
        "Law": ["law", "legal", "llb", "jurisprudence"],
        "Medicine": ["medicine", "medical", "mbbs", "clinical", "nursing"],
        "Education": ["education", "teaching", "pedagogy"],
        "Design": ["design", "ux", "ui", "graphic", "creative"],
        "Mathematics": ["mathematics", "math", "statistics"],
        "Social Sciences": ["social science", "sociology", "anthropology"],
        "Communications": ["communication", "journalism", "media"],
        "Architecture": ["architecture"],
        "Biology": ["biology", "bioscience", "life science"],
    }
    field = "Computer Science"
    for f, kws in FIELD_KEYWORDS.items():
        if any(kw in text_lower for kw in kws):
            field = f
            break

    # Years of experience - look for patterns like "5 years" or "2+ years"
    import re
    yoe = 2
    yoe_matches = re.findall(r"(\d+)\s*\+?\s*year", text_lower)
    if yoe_matches:
        yoe = int(yoe_matches[0])

    # Skills - match against known skills pool
    SKILLS_POOL = [
        "python", "java", "sql", "excel", "powerpoint", "photoshop", "autocad",
        "machine learning", "data analysis", "project management", "leadership",
        "communication", "research", "content writing", "social media marketing",
        "negotiation", "financial modeling", "legal research", "teaching", "ux design",
        "cybersecurity", "networking", "cloud computing", "video editing", "seo",
    ]
    SKILL_LABELS = {
        "python": "Python", "java": "Java", "sql": "SQL", "excel": "Excel",
        "powerpoint": "PowerPoint", "photoshop": "Photoshop", "autocad": "AutoCAD",
        "machine learning": "Machine Learning", "data analysis": "Data Analysis",
        "project management": "Project Management", "leadership": "Leadership",
        "communication": "Communication", "research": "Research",
        "content writing": "Content Writing", "social media marketing": "Social Media Marketing",
        "negotiation": "Negotiation", "financial modeling": "Financial Modeling",
        "legal research": "Legal Research", "teaching": "Teaching", "ux design": "UX Design",
        "cybersecurity": "Cybersecurity", "networking": "Networking",
        "cloud computing": "Cloud Computing", "video editing": "Video Editing", "seo": "SEO",
    }
    found_skills = [SKILL_LABELS[s] for s in SKILLS_POOL if s in text_lower]
    if not found_skills:
        found_skills = ["Communication"]

    return {
        "education_level": edu,
        "field_of_study": field,
        "years_of_experience": yoe,
        "skills": found_skills,
    }


def build_full_features(answers, hobbies_list, education_level, field_of_study, years_of_experience, skills_list):
    """Build feature vector for Mode 1 prediction."""
    row = {}

    # Psychometric scores
    for q in PSYCH_QUESTIONS:
        ans = answers.get(q, "b")
        row[q + "_score"] = ANSWER_SCORE.get(ans.lower(), 3)

    # Hobbies (MLB)
    mlb1 = enc["mlb1"]
    hobby_vec = mlb1.transform([hobbies_list])[0]
    for col, val in zip(["h_" + c for c in mlb1.classes_], hobby_vec):
        row[col] = val

    # CV features
    le_edu = enc["le_edu"]
    le_fld = enc["le_fld"]
    le_sk  = enc["le_sk"]

    # Handle unseen categories gracefully
    try:
        edu_enc = le_edu.transform([education_level])[0]
    except ValueError:
        edu_enc = 0
    try:
        fld_enc = le_fld.transform([field_of_study])[0]
    except ValueError:
        fld_enc = 0

    row["edu"] = edu_enc
    row["fld"] = fld_enc
    row["yoe"] = int(years_of_experience)

    skill_vec = le_sk.transform([skills_list])[0]
    for col, val in zip(["sk_" + c for c in le_sk.classes_], skill_vec):
        row[col] = val

    # Build in correct column order
    df_row = pd.DataFrame([row])
    for col in FEAT_FULL:
        if col not in df_row.columns:
            df_row[col] = 0
    return df_row[FEAT_FULL]


def build_hobby_features(hobbies_list):
    """Build feature vector for Mode 2 prediction."""
    mlb2 = enc["mlb2"]
    vec  = mlb2.transform([hobbies_list])[0]
    df_row = pd.DataFrame([dict(zip(mlb2.classes_, vec))])
    for col in FEAT_HOBBY:
        if col not in df_row.columns:
            df_row[col] = 0
    return df_row[FEAT_HOBBY]


def top_predictions(model, X, label_encoder, top_n=3):
    """Return top N predictions with confidence %."""
    proba = model.predict_proba(X)[0]
    top_idx = proba.argsort()[::-1][:top_n]
    return [
        {
            "job": label_encoder.classes_[i],
            "confidence": round(float(proba[i]) * 100, 1),
        }
        for i in top_idx
    ]


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "models": ["full", "hobbies"]})


@app.route("/predict/hobbies", methods=["POST"])
def predict_hobbies():
    """
    Mode 2 — Hobbies only.
    Body (JSON): { "hobbies": "coding, chess, gaming" }
    """
    data = request.get_json(force=True)
    if not data or "hobbies" not in data:
        return jsonify({"error": "Missing 'hobbies' field"}), 400

    hobbies_list = split_and_normalize(data["hobbies"], HOBBY_LABELS)
    if not hobbies_list:
        return jsonify({"error": "Empty hobbies list"}), 400

    X = build_hobby_features(hobbies_list)
    results = top_predictions(model_hobbies, X, enc["le_job2"])

    return jsonify({
        "mode": "hobbies_only",
        "input_hobbies": hobbies_list,
        "predictions": results,
    })


@app.route("/predict/full", methods=["POST"])
def predict_full():
    """
    Mode 1 — Full prediction.

    Option A — JSON body:
    {
      "answers": {
        "q1_public_speaking": "a",
        "q2_communication_style": "b",
        ... (all 16 questions)
      },
      "hobbies": "coding, chess",
      "education_level": "Master's",
      "field_of_study": "Computer Science",
      "years_of_experience": 3,
      "skills": "Python|SQL|Machine Learning"
    }

    Option B — multipart/form-data:
    - answers: JSON string of answers dict
    - hobbies: string
    - cv_pdf: PDF file upload (overrides manual CV fields)
    - education_level, field_of_study, years_of_experience, skills (used if no PDF)
    """
    # ── Detect content type ──
    if request.content_type and "multipart" in request.content_type:
        # Multipart form
        answers_raw = request.form.get("answers", "{}")
        try:
            import json
            answers = json.loads(answers_raw)
        except Exception:
            answers = {}

        hobbies_raw = request.form.get("hobbies", "")

        if "cv_pdf" in request.files and request.files["cv_pdf"].filename:
            print(f"--> Received file: {request.files['cv_pdf'].filename}")
            pdf_bytes = request.files["cv_pdf"].read()
            cv_text   = extract_cv_text(pdf_bytes)
            print(f"--> Extracted CV Text Length: {len(cv_text)}")
            print(f"--> Extracted CV Text Preview: {cv_text[:200]}...")
            cv        = parse_cv_from_text(cv_text)
        else:
            cv = {
                "education_level":    request.form.get("education_level", "Bachelor's"),
                "field_of_study":     request.form.get("field_of_study", "Computer Science"),
                "years_of_experience": int(request.form.get("years_of_experience", 2)),
                "skills":             split_and_normalize(request.form.get("skills", "Communication"), SKILL_LABELS),
            }
    else:
        # JSON body
        data = request.get_json(force=True) or {}
        answers     = data.get("answers", {})
        hobbies_raw = data.get("hobbies", "")

        if "cv_pdf_base64" in data:
            import base64
            pdf_bytes = base64.b64decode(data["cv_pdf_base64"])
            cv_text   = extract_cv_text(pdf_bytes)
            cv        = parse_cv_from_text(cv_text)
        else:
            skills_raw = data.get("skills", "Communication")
            cv = {
                "education_level":     data.get("education_level", "Bachelor's"),
                "field_of_study":      data.get("field_of_study", "Computer Science"),
                "years_of_experience": int(data.get("years_of_experience", 2)),
                "skills":              split_and_normalize(skills_raw, SKILL_LABELS),
            }

    hobbies_list = split_and_normalize(hobbies_raw, HOBBY_LABELS)
    if not hobbies_list:
        hobbies_list = ["reading"]

    X = build_full_features(
        answers,
        hobbies_list,
        cv["education_level"],
        cv["field_of_study"],
        cv["years_of_experience"],
        cv["skills"],
    )

    results = top_predictions(model_full, X, enc["le_job1"])

    return jsonify({
        "mode": "full",
        "parsed_cv": {
            "education_level":     cv["education_level"],
            "field_of_study":      cv["field_of_study"],
            "years_of_experience": cv["years_of_experience"],
            "skills":              cv["skills"],
        },
        "input_hobbies": hobbies_list,
        "predictions": results,
    })


# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("Starting Job Suggestion API...")
    print("  POST /predict/full    → Mode 1")
    print("  POST /predict/hobbies → Mode 2")
    print("  GET  /health          → Health check")
    app.run(debug=True, host="0.0.0.0", port=5000)
