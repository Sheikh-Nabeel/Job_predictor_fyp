# Job Suggestion Model — Integration Guide

## Project Structure

```text
job-suggestion-api/
├── app/                  ← Application code
│   ├── app.py            ← Flask API server (main file)
│   └── test_api.py       ← API unit tests
├── data/                 ← Datasets
│   ├── dataset_full.csv  ← 5,000-row Mode 1 training data
│   └── dataset_hobbies.csv ← 3,000-row Mode 2 training data
├── models/               ← Trained models and encoders
│   ├── encoders.pkl      ← All label encoders & MLB objects
│   ├── model_full.pkl    ← Trained Mode 1 model
│   └── model_hobbies.pkl ← Trained Mode 2 model
├── scripts/              ← Training & generation scripts
│   ├── generate_dataset.py
│   ├── test_model.py
│   └── train_model.py
├── README.md
├── requirements.txt      ← Python dependencies
└── venv/                 ← Virtual environment
```

---

## Setup

```bash
pip install -r requirements.txt
python app/app.py          # Starts server on http://localhost:5000
```

---

## API Reference

### Health Check
```
GET /health
```
```json
{ "status": "ok", "models": ["full", "hobbies"] }
```

---

### Mode 1 — Full Prediction (Psychometric + Hobbies + CV)
```
POST /predict/full
Content-Type: application/json
```

**Request Body:**
```json
{
  "answers": {
    "q1_public_speaking":     "a",
    "q2_communication_style": "b",
    "q3_team_approach":       "a",
    "q4_team_disagreement":   "a",
    "q5_complex_problem":     "a",
    "q6_problem_reaction":    "a",
    "q7_change_routine":      "b",
    "q8_unexpected_challenge":"a",
    "q9_decision_making":     "a",
    "q10_managing_people":    "b",
    "q11_handle_criticism":   "a",
    "q12_handle_stress":      "a",
    "q13_prioritize_tasks":   "a",
    "q14_attention_to_detail":"b",
    "q15_colleague_upset":    "a",
    "q16_networking":         "b"
  },
  "hobbies": "coding, chess, data analysis",
  "education_level": "Master's",
  "field_of_study": "Computer Science",
  "years_of_experience": 4,
  "skills": "Python|SQL|Machine Learning"
}
```

**Answer values:** `a` (best/most confident) → `b` → `c` → `d` (avoidant/struggling)

**Education levels (exact strings):**
- `"High School"` | `"Diploma/Vocational"` | `"Bachelor's"` | `"Master's"` | `"PhD"`

**Fields of study (exact strings):**
- `"Computer Science"` | `"Business Administration"` | `"Engineering"` | `"Psychology"`
- `"Marketing"` | `"Finance"` | `"Law"` | `"Medicine"` | `"Education"` | `"Design"`
- `"Mathematics"` | `"Social Sciences"` | `"Communications"` | `"Architecture"` | `"Biology"`

**Skills (pipe-separated):**
`Python` | `Java` | `SQL` | `Excel` | `PowerPoint` | `Photoshop` | `AutoCAD`
`Machine Learning` | `Data Analysis` | `Project Management` | `Leadership`
`Communication` | `Research` | `Content Writing` | `Social Media Marketing`
`Negotiation` | `Financial Modeling` | `Legal Research` | `Teaching` | `UX Design`
`Cybersecurity` | `Networking` | `Cloud Computing` | `Video Editing` | `SEO`

**Response:**
```json
{
  "mode": "full",
  "parsed_cv": {
    "education_level": "Master's",
    "field_of_study": "Computer Science",
    "years_of_experience": 4,
    "skills": ["Python", "SQL", "Machine Learning"]
  },
  "input_hobbies": ["coding", "chess", "data analysis"],
  "predictions": [
    { "job": "Data Scientist",    "confidence": 82.5 },
    { "job": "Software Engineer", "confidence": 11.5 },
    { "job": "Financial Analyst", "confidence": 5.0  }
  ]
}
```

---

### Mode 1 — With PDF CV Upload (multipart/form-data)
```
POST /predict/full
Content-Type: multipart/form-data
```

| Field     | Type   | Description                            |
|-----------|--------|----------------------------------------|
| `answers` | string | JSON string of answers dict            |
| `hobbies` | string | Comma-separated hobbies                |
| `cv_pdf`  | file   | PDF file — model auto-parses education, skills, experience |

The CV parser extracts: education level, field of study, years of experience, and skills automatically from the PDF text.

---

### Mode 2 — Hobbies Only
```
POST /predict/hobbies
Content-Type: application/json
```

**Request Body:**
```json
{ "hobbies": "coding, chess, gaming, robotics" }
```

**Response:**
```json
{
  "mode": "hobbies_only",
  "input_hobbies": ["coding", "chess", "gaming", "robotics"],
  "predictions": [
    { "job": "Software Engineer",  "confidence": 44.5 },
    { "job": "Data Scientist",     "confidence": 27.1 },
    { "job": "Financial Analyst",  "confidence": 14.9 }
  ]
}
```

---

## Frontend Integration Examples

### JavaScript (fetch) — Mode 2
```javascript
async function predictFromHobbies(hobbiesArray) {
  const res = await fetch("http://localhost:5000/predict/hobbies", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ hobbies: hobbiesArray.join(", ") }),
  });
  const data = await res.json();
  return data.predictions; // [{ job, confidence }, ...]
}
```

### JavaScript (fetch) — Mode 1 (JSON)
```javascript
async function predictFull(answers, hobbies, cvFields) {
  const res = await fetch("http://localhost:5000/predict/full", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      answers,                          // { q1_public_speaking: "a", ... }
      hobbies: hobbies.join(", "),
      education_level:    cvFields.education,
      field_of_study:     cvFields.field,
      years_of_experience: cvFields.years,
      skills: cvFields.skills.join("|"),
    }),
  });
  const data = await res.json();
  return data.predictions;
}
```

### JavaScript — Mode 1 with PDF Upload
```javascript
async function predictWithPDF(answers, hobbies, pdfFile) {
  const form = new FormData();
  form.append("answers", JSON.stringify(answers));
  form.append("hobbies", hobbies.join(", "));
  form.append("cv_pdf", pdfFile);           // File object from <input type="file">

  const res = await fetch("http://localhost:5000/predict/full", {
    method: "POST",
    body: form,
  });
  const data = await res.json();
  return data;  // includes parsed_cv + predictions
}
```

### React example — File input handler
```jsx
const handleCVUpload = async (e) => {
  const file = e.target.files[0];
  if (!file) return;

  const result = await predictWithPDF(answers, hobbies, file);
  setTopJob(result.predictions[0].job);
  setParsedCV(result.parsed_cv);
};

// In JSX:
// <input type="file" accept=".pdf" onChange={handleCVUpload} />
```

---

## Psychometric Question Reference

| Key                      | Question Summary                          |
|--------------------------|-------------------------------------------|
| `q1_public_speaking`     | Comfort speaking to large groups          |
| `q2_communication_style` | Preferred communication approach          |
| `q3_team_approach`       | Approach to team projects                 |
| `q4_team_disagreement`   | Reaction when teammate disagrees          |
| `q5_complex_problem`     | Approach to complex problems              |
| `q6_problem_reaction`    | Reaction when facing a problem            |
| `q7_change_routine`      | Feeling about routine changes             |
| `q8_unexpected_challenge`| Response to unexpected challenges         |
| `q9_decision_making`     | Preferred decision-making style           |
| `q10_managing_people`    | Approach to managing people/teams         |
| `q11_handle_criticism`   | Handling criticism/feedback               |
| `q12_handle_stress`      | Reaction when stressed                    |
| `q13_prioritize_tasks`   | Prioritizing multiple deadlines           |
| `q14_attention_to_detail`| Feeling about detail-oriented tasks       |
| `q15_colleague_upset`    | Response when a colleague is upset        |
| `q16_networking`         | Feeling about networking at work events   |

---

## Supported Jobs (20 categories)

| Job                      | Job                      |
|--------------------------|--------------------------|
| Software Engineer        | Data Scientist           |
| Product Manager          | UX/UI Designer           |
| Marketing Specialist     | HR Manager               |
| Project Manager          | Financial Analyst        |
| Sales Executive          | Operations Manager       |
| Graphic Designer         | Content Writer           |
| Business Analyst         | Cybersecurity Analyst    |
| Teacher/Educator         | Healthcare Administrator |
| Mechanical Engineer      | Civil Engineer           |
| Lawyer/Legal Advisor     | Social Media Manager     |

---

## Model Performance

| Model  | Algorithm           | Training Samples | Test Accuracy |
|--------|---------------------|-----------------|---------------|
| Mode 1 | GradientBoosting    | 5,000           | **98.2%**     |
| Mode 2 | RandomForest        | 3,000           | **54.2%**     |

> Mode 2 accuracy is intentionally lower — hobbies alone are inherently ambiguous. The model returns top-3 predictions with confidence scores so users can make an informed choice.

---

## Re-training the Model

If you want to retrain (e.g., after adding more job categories):

```bash
python scripts/generate_dataset.py   # regenerates both CSVs
python scripts/train_model.py        # retrains and saves .pkl files
python app/test_api.py               # verifies everything works
```
#   J o b _ p r e d i c t o r _ f y p  
 