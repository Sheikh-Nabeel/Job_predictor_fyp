"""
Dataset Generator for Job Suggestion Model
==========================================
Generates two CSV files:
  1. dataset_full.csv  - Mode 1: psychometric answers + hobbies + CV features → job
  2. dataset_hobbies.csv - Mode 2: hobbies only → job
"""

import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# JOB CATEGORIES  (20 diverse roles)
# ─────────────────────────────────────────────
JOBS = [
    "Software Engineer",
    "Data Scientist",
    "Product Manager",
    "UX/UI Designer",
    "Marketing Specialist",
    "HR Manager",
    "Project Manager",
    "Financial Analyst",
    "Sales Executive",
    "Operations Manager",
    "Graphic Designer",
    "Content Writer",
    "Business Analyst",
    "Cybersecurity Analyst",
    "Teacher/Educator",
    "Healthcare Administrator",
    "Mechanical Engineer",
    "Civil Engineer",
    "Lawyer/Legal Advisor",
    "Social Media Manager",
]

# ─────────────────────────────────────────────
# HOBBIES  (pool of 40)
# ─────────────────────────────────────────────
HOBBIES_POOL = [
    "coding", "reading", "writing", "gaming", "photography",
    "painting", "music", "hiking", "cooking", "traveling",
    "blogging", "volunteering", "yoga", "football", "cricket",
    "chess", "gardening", "cycling", "drawing", "public speaking",
    "debating", "investing", "podcasting", "teaching", "dancing",
    "swimming", "robotics", "3D printing", "video editing", "filmmaking",
    "calligraphy", "board games", "astronomy", "DIY projects", "knitting",
    "martial arts", "rock climbing", "social media", "event planning", "data analysis",
]

# ─────────────────────────────────────────────
# CV FEATURE POOLS
# ─────────────────────────────────────────────
EDUCATION_LEVELS = ["High School", "Bachelor's", "Master's", "PhD", "Diploma/Vocational"]
FIELDS_OF_STUDY = [
    "Computer Science", "Business Administration", "Engineering", "Psychology",
    "Marketing", "Finance", "Law", "Medicine", "Education", "Design",
    "Mathematics", "Social Sciences", "Communications", "Architecture", "Biology",
]
SKILLS_POOL = [
    "Python", "Java", "SQL", "Excel", "PowerPoint", "Photoshop", "AutoCAD",
    "Machine Learning", "Data Analysis", "Project Management", "Leadership",
    "Communication", "Research", "Content Writing", "Social Media Marketing",
    "Negotiation", "Financial Modeling", "Legal Research", "Teaching", "UX Design",
    "Cybersecurity", "Networking", "Cloud Computing", "Video Editing", "SEO",
]

# ─────────────────────────────────────────────
# PSYCHOMETRIC QUESTION MAPPING
# Q score: a=4, b=3, c=2, d=1
# ─────────────────────────────────────────────
ANSWER_CHOICES = ["a", "b", "c", "d"]
ANSWER_SCORE   = {"a": 4, "b": 3, "c": 2, "d": 1}

QUESTIONS = [
    # Communication
    "q1_public_speaking",        # Q1
    "q2_communication_style",    # Q2
    # Teamwork
    "q3_team_approach",          # Q3
    "q4_team_disagreement",      # Q4
    # Problem Solving
    "q5_complex_problem",        # Q5
    "q6_problem_reaction",       # Q6
    # Adaptability
    "q7_change_routine",         # Q7
    "q8_unexpected_challenge",   # Q8
    # Leadership
    "q9_decision_making",        # Q9
    "q10_managing_people",       # Q10
    # Emotional Intelligence
    "q11_handle_criticism",      # Q11
    "q12_handle_stress",         # Q12
    # Work Ethic
    "q13_prioritize_tasks",      # Q13
    "q14_attention_to_detail",   # Q14
    # Interpersonal
    "q15_colleague_upset",       # Q15
    "q16_networking",            # Q16
]

# ─────────────────────────────────────────────
# TRAIT → JOB PROFILE WEIGHTS
# Each job has a preferred psychometric profile
# (score ranges per trait category)
# ─────────────────────────────────────────────
# Trait indices:
#  communication = mean(q1,q2)
#  teamwork       = mean(q3,q4)
#  problem_solving= mean(q5,q6)
#  adaptability   = mean(q7,q8)
#  leadership     = mean(q9,q10)
#  emotional_iq   = mean(q11,q12)
#  work_ethic     = mean(q13,q14)
#  interpersonal  = mean(q15,q16)

def job_profile_weights(job):
    """
    Returns a dict of trait → preferred mean score (1-4)
    used to bias answer generation per job.
    """
    profiles = {
        "Software Engineer":       dict(communication=2.5, teamwork=3.0, problem_solving=4.0, adaptability=3.5, leadership=2.5, emotional_iq=2.5, work_ethic=4.0, interpersonal=2.5),
        "Data Scientist":          dict(communication=2.5, teamwork=3.0, problem_solving=4.0, adaptability=3.5, leadership=2.5, emotional_iq=3.0, work_ethic=4.0, interpersonal=2.5),
        "Product Manager":         dict(communication=3.5, teamwork=3.5, problem_solving=3.5, adaptability=4.0, leadership=4.0, emotional_iq=3.5, work_ethic=3.5, interpersonal=3.5),
        "UX/UI Designer":          dict(communication=3.0, teamwork=3.5, problem_solving=3.5, adaptability=3.5, leadership=2.5, emotional_iq=3.5, work_ethic=3.5, interpersonal=3.5),
        "Marketing Specialist":    dict(communication=4.0, teamwork=3.5, problem_solving=3.0, adaptability=3.5, leadership=3.0, emotional_iq=3.5, work_ethic=3.5, interpersonal=4.0),
        "HR Manager":              dict(communication=4.0, teamwork=4.0, problem_solving=3.0, adaptability=3.5, leadership=3.5, emotional_iq=4.0, work_ethic=3.5, interpersonal=4.0),
        "Project Manager":         dict(communication=3.5, teamwork=4.0, problem_solving=3.5, adaptability=4.0, leadership=4.0, emotional_iq=3.5, work_ethic=4.0, interpersonal=3.5),
        "Financial Analyst":       dict(communication=3.0, teamwork=2.5, problem_solving=4.0, adaptability=3.0, leadership=2.5, emotional_iq=3.0, work_ethic=4.0, interpersonal=2.5),
        "Sales Executive":         dict(communication=4.0, teamwork=3.0, problem_solving=3.0, adaptability=4.0, leadership=3.5, emotional_iq=4.0, work_ethic=3.5, interpersonal=4.0),
        "Operations Manager":      dict(communication=3.5, teamwork=3.5, problem_solving=3.5, adaptability=3.5, leadership=4.0, emotional_iq=3.0, work_ethic=4.0, interpersonal=3.0),
        "Graphic Designer":        dict(communication=2.5, teamwork=3.0, problem_solving=3.5, adaptability=3.5, leadership=2.0, emotional_iq=3.0, work_ethic=3.5, interpersonal=2.5),
        "Content Writer":          dict(communication=4.0, teamwork=2.5, problem_solving=3.0, adaptability=3.0, leadership=2.0, emotional_iq=3.5, work_ethic=3.5, interpersonal=3.0),
        "Business Analyst":        dict(communication=3.5, teamwork=3.5, problem_solving=4.0, adaptability=3.5, leadership=3.0, emotional_iq=3.0, work_ethic=4.0, interpersonal=3.0),
        "Cybersecurity Analyst":   dict(communication=2.5, teamwork=3.0, problem_solving=4.0, adaptability=3.5, leadership=2.5, emotional_iq=2.5, work_ethic=4.0, interpersonal=2.5),
        "Teacher/Educator":        dict(communication=4.0, teamwork=3.5, problem_solving=3.0, adaptability=3.5, leadership=3.5, emotional_iq=4.0, work_ethic=3.5, interpersonal=4.0),
        "Healthcare Administrator":dict(communication=3.5, teamwork=4.0, problem_solving=3.5, adaptability=3.5, leadership=3.5, emotional_iq=4.0, work_ethic=4.0, interpersonal=3.5),
        "Mechanical Engineer":     dict(communication=2.5, teamwork=3.0, problem_solving=4.0, adaptability=3.0, leadership=2.5, emotional_iq=2.5, work_ethic=4.0, interpersonal=2.5),
        "Civil Engineer":          dict(communication=3.0, teamwork=3.5, problem_solving=4.0, adaptability=3.0, leadership=3.0, emotional_iq=2.5, work_ethic=4.0, interpersonal=3.0),
        "Lawyer/Legal Advisor":    dict(communication=4.0, teamwork=3.0, problem_solving=4.0, adaptability=3.0, leadership=3.5, emotional_iq=3.5, work_ethic=4.0, interpersonal=3.5),
        "Social Media Manager":    dict(communication=4.0, teamwork=3.5, problem_solving=3.0, adaptability=4.0, leadership=3.0, emotional_iq=4.0, work_ethic=3.5, interpersonal=4.0),
    }
    return profiles[job]

def score_to_answer(preferred_score, noise=0.8):
    """Convert a float preferred score to an a/b/c/d answer with noise."""
    noisy = preferred_score + random.uniform(-noise, noise)
    noisy = max(1.0, min(4.0, noisy))
    idx = round(noisy) - 1
    idx = max(0, min(3, idx))
    return ANSWER_CHOICES[idx]

def generate_answers(job):
    """Generate psychometric answers biased toward a job's profile."""
    profile = job_profile_weights(job)
    trait_scores = [
        profile["communication"],  profile["communication"],
        profile["teamwork"],        profile["teamwork"],
        profile["problem_solving"], profile["problem_solving"],
        profile["adaptability"],    profile["adaptability"],
        profile["leadership"],      profile["leadership"],
        profile["emotional_iq"],    profile["emotional_iq"],
        profile["work_ethic"],      profile["work_ethic"],
        profile["interpersonal"],   profile["interpersonal"],
    ]
    return {q: score_to_answer(s) for q, s in zip(QUESTIONS, trait_scores)}

# ─────────────────────────────────────────────
# HOBBIES → JOB MAPPING
# ─────────────────────────────────────────────
# Exclusive primary hobbies per job — minimal overlap for high model accuracy
JOB_HOBBIES = {
    "Software Engineer":        ["coding", "robotics", "3D printing", "gaming", "open source", "hackathons", "linux"],
    "Data Scientist":           ["data analysis", "machine learning", "statistics", "coding", "kaggle", "data visualization", "AI research"],
    "Product Manager":          ["product design", "user research", "roadmapping", "reading", "strategy games", "startup culture", "agile"],
    "UX/UI Designer":           ["drawing", "sketching", "typography", "UX prototyping", "color theory", "wireframing", "design thinking"],
    "Marketing Specialist":     ["content creation", "SEO", "branding", "market research", "advertising", "email marketing", "campaign planning"],
    "HR Manager":               ["counseling", "conflict resolution", "people management", "volunteering", "mentoring", "organizational behavior", "talent acquisition"],
    "Project Manager":          ["event planning", "scrum", "scheduling", "leadership training", "chess", "risk management", "stakeholder management"],
    "Financial Analyst":        ["investing", "stock trading", "financial modeling", "accounting", "economics", "portfolio management", "risk assessment"],
    "Sales Executive":          ["networking", "negotiation", "public speaking", "cold calling", "persuasion", "client relations", "sales strategy"],
    "Operations Manager":       ["process optimization", "supply chain", "logistics", "lean management", "efficiency", "operations research", "workflow automation"],
    "Graphic Designer":         ["illustration", "digital painting", "typography design", "photography", "calligraphy", "visual art", "Adobe tools"],
    "Content Writer":           ["writing", "blogging", "storytelling", "poetry", "copywriting", "creative writing", "journalism"],
    "Business Analyst":         ["data visualization", "business strategy", "market analysis", "SQL", "reporting", "requirements gathering", "process mapping"],
    "Cybersecurity Analyst":    ["ethical hacking", "CTF challenges", "penetration testing", "network security", "encryption", "malware analysis", "bug bounty"],
    "Teacher/Educator":         ["teaching", "tutoring", "curriculum design", "educational psychology", "classroom management", "lesson planning", "mentoring students"],
    "Healthcare Administrator": ["medical management", "healthcare policy", "patient advocacy", "clinical operations", "health informatics", "public health", "hospital administration"],
    "Mechanical Engineer":      ["CAD design", "mechanical design", "3D modeling", "robotics engineering", "manufacturing", "thermodynamics", "machine shop"],
    "Civil Engineer":           ["structural design", "AutoCAD", "construction planning", "surveying", "urban planning", "geotechnical engineering", "bridge design"],
    "Lawyer/Legal Advisor":     ["debating", "legal research", "case analysis", "mock trials", "constitutional law", "contract law", "litigation"],
    "Social Media Manager":     ["social media", "Instagram", "TikTok", "influencer marketing", "viral content", "community management", "content scheduling"],
}

# Small generic pool added occasionally (25% chance) — does NOT pollute job signal
GENERIC_HOBBIES_POOL = ["reading", "music", "traveling", "cooking", "hiking", "yoga", "swimming", "cycling", "photography", "chess"]

def generate_hobbies(job, n=3):
    """Pick 2-4 exclusive job-specific hobbies, optionally add 1 generic hobby."""
    preferred = JOB_HOBBIES.get(job, [])
    n_pick = random.randint(2, min(4, len(preferred)))
    chosen = random.sample(preferred, n_pick)
    if random.random() < 0.25:
        g = random.choice(GENERIC_HOBBIES_POOL)
        if g not in chosen:
            chosen.append(g)
    random.shuffle(chosen)
    return "|".join(chosen)

# ─────────────────────────────────────────────
# CV FEATURE GENERATION
# ─────────────────────────────────────────────
JOB_EDUCATION = {
    "Software Engineer":       ["Bachelor's", "Master's"],
    "Data Scientist":          ["Master's", "PhD", "Bachelor's"],
    "Product Manager":         ["Bachelor's", "Master's"],
    "UX/UI Designer":          ["Bachelor's", "Diploma/Vocational"],
    "Marketing Specialist":    ["Bachelor's", "Master's"],
    "HR Manager":              ["Bachelor's", "Master's"],
    "Project Manager":         ["Bachelor's", "Master's"],
    "Financial Analyst":       ["Bachelor's", "Master's"],
    "Sales Executive":         ["Bachelor's", "High School"],
    "Operations Manager":      ["Bachelor's", "Master's"],
    "Graphic Designer":        ["Bachelor's", "Diploma/Vocational"],
    "Content Writer":          ["Bachelor's", "High School"],
    "Business Analyst":        ["Bachelor's", "Master's"],
    "Cybersecurity Analyst":   ["Bachelor's", "Master's"],
    "Teacher/Educator":        ["Bachelor's", "Master's"],
    "Healthcare Administrator":["Bachelor's", "Master's"],
    "Mechanical Engineer":     ["Bachelor's", "Master's"],
    "Civil Engineer":          ["Bachelor's", "Master's"],
    "Lawyer/Legal Advisor":    ["Master's", "PhD"],
    "Social Media Manager":    ["Bachelor's", "Diploma/Vocational", "High School"],
}

JOB_FIELDS = {
    "Software Engineer":       ["Computer Science", "Mathematics", "Engineering"],
    "Data Scientist":          ["Computer Science", "Mathematics", "Statistics"],
    "Product Manager":         ["Business Administration", "Computer Science", "Engineering"],
    "UX/UI Designer":          ["Design", "Psychology", "Computer Science"],
    "Marketing Specialist":    ["Marketing", "Business Administration", "Communications"],
    "HR Manager":              ["Psychology", "Business Administration", "Social Sciences"],
    "Project Manager":         ["Business Administration", "Engineering", "Computer Science"],
    "Financial Analyst":       ["Finance", "Mathematics", "Business Administration"],
    "Sales Executive":         ["Business Administration", "Marketing", "Communications"],
    "Operations Manager":      ["Business Administration", "Engineering", "Mathematics"],
    "Graphic Designer":        ["Design", "Architecture", "Communications"],
    "Content Writer":          ["Communications", "Social Sciences", "Education"],
    "Business Analyst":        ["Business Administration", "Computer Science", "Finance"],
    "Cybersecurity Analyst":   ["Computer Science", "Mathematics", "Engineering"],
    "Teacher/Educator":        ["Education", "Psychology", "Social Sciences"],
    "Healthcare Administrator":["Medicine", "Biology", "Business Administration"],
    "Mechanical Engineer":     ["Engineering", "Mathematics", "Physics"],
    "Civil Engineer":          ["Engineering", "Architecture", "Mathematics"],
    "Lawyer/Legal Advisor":    ["Law", "Social Sciences", "Business Administration"],
    "Social Media Manager":    ["Marketing", "Communications", "Design"],
}

JOB_SKILLS = {
    "Software Engineer":       ["Python", "Java", "SQL", "Machine Learning", "Cloud Computing"],
    "Data Scientist":          ["Python", "SQL", "Machine Learning", "Data Analysis", "Research"],
    "Product Manager":         ["Project Management", "Leadership", "Communication", "Research", "Excel"],
    "UX/UI Designer":          ["UX Design", "Photoshop", "Research", "Communication", "Video Editing"],
    "Marketing Specialist":    ["Social Media Marketing", "SEO", "Content Writing", "Excel", "Communication"],
    "HR Manager":              ["Leadership", "Communication", "Research", "Excel", "Negotiation"],
    "Project Manager":         ["Project Management", "Leadership", "Excel", "Communication", "Negotiation"],
    "Financial Analyst":       ["Financial Modeling", "Excel", "SQL", "Data Analysis", "Research"],
    "Sales Executive":         ["Negotiation", "Communication", "Social Media Marketing", "Excel", "Leadership"],
    "Operations Manager":      ["Project Management", "Leadership", "Excel", "Data Analysis", "Negotiation"],
    "Graphic Designer":        ["Photoshop", "UX Design", "Video Editing", "Communication", "SEO"],
    "Content Writer":          ["Content Writing", "SEO", "Research", "Social Media Marketing", "Communication"],
    "Business Analyst":        ["Data Analysis", "SQL", "Excel", "Research", "Communication"],
    "Cybersecurity Analyst":   ["Networking", "Cybersecurity", "Python", "Cloud Computing", "Research"],
    "Teacher/Educator":        ["Teaching", "Communication", "Research", "Content Writing", "Leadership"],
    "Healthcare Administrator":["Leadership", "Communication", "Research", "Excel", "Project Management"],
    "Mechanical Engineer":     ["AutoCAD", "Research", "Data Analysis", "Excel", "Project Management"],
    "Civil Engineer":          ["AutoCAD", "Project Management", "Data Analysis", "Research", "Excel"],
    "Lawyer/Legal Advisor":    ["Legal Research", "Negotiation", "Research", "Communication", "Leadership"],
    "Social Media Manager":    ["Social Media Marketing", "SEO", "Content Writing", "Photoshop", "Communication"],
}

def generate_cv_features(job):
    edu   = random.choice(JOB_EDUCATION.get(job, EDUCATION_LEVELS))
    field = random.choice(JOB_FIELDS.get(job, FIELDS_OF_STUDY))
    yoe   = max(0, int(np.random.normal(loc=5, scale=3)))  # years of experience
    skill_pool = JOB_SKILLS.get(job, SKILLS_POOL)
    n_skills = random.randint(3, 5)
    selected = random.sample(skill_pool, min(n_skills, len(skill_pool)))
    return {
        "education_level": edu,
        "field_of_study": field,
        "years_of_experience": yoe,
        "skills": "|".join(selected),
    }

# ─────────────────────────────────────────────
# GENERATE DATASETS
# ─────────────────────────────────────────────
N_SAMPLES = 5000   # Full dataset
N_HOBBY   = 3000   # Hobbies-only dataset

print("Generating full dataset (Mode 1)...")
full_rows = []
for _ in range(N_SAMPLES):
    job = random.choice(JOBS)
    row = {"job": job}
    row.update(generate_answers(job))
    row["hobbies"] = generate_hobbies(job, n=random.randint(2, 5))
    row.update(generate_cv_features(job))
    full_rows.append(row)

df_full = pd.DataFrame(full_rows)
col_order = ["job"] + QUESTIONS + ["hobbies", "education_level", "field_of_study", "years_of_experience", "skills"]
df_full = df_full[col_order]
import os
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
df_full.to_csv(os.path.join(DATA_DIR, "dataset_full.csv"), index=False)
print(f"  ✓ dataset_full.csv  — {len(df_full)} rows, {len(df_full.columns)} columns")

print("Generating hobbies-only dataset (Mode 2)...")
hobby_rows = []
for _ in range(N_HOBBY):
    job = random.choice(JOBS)
    hobby_rows.append({
        "job": job,
        "hobbies": generate_hobbies(job, n=random.randint(2, 5)),
    })

df_hobby = pd.DataFrame(hobby_rows)
df_hobby.to_csv(os.path.join(DATA_DIR, "dataset_hobbies.csv"), index=False)
print(f"  ✓ dataset_hobbies.csv — {len(df_hobby)} rows")

print("\nSample row (Full):")
print(df_full.iloc[0].to_dict())
print("\nSample row (Hobbies):")
print(df_hobby.iloc[0].to_dict())
