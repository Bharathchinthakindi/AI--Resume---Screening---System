import streamlit as st
import pickle
import re

from PyPDF2 import PdfReader

# loading trained model
model = pickle.load(open("model.pkl", "rb"))

st.set_page_config(
    page_title="Resume Role Predictor",
    page_icon="📄",
    layout="centered"
)

st.title("AI Resume Screening & Skill Match System")

st.write("Upload your resume PDF to predict suitable job category")

# extracting text from pdf
def extract_text(pdf_file):

    text = ""

    reader = PdfReader(pdf_file)

    for page in reader.pages:

        content = page.extract_text()

        if content:
            text += content

    return text

# cleaning text
def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z ]', ' ', text)

    return text

# detecting skills
def detect_skills(text):

    skills = [
        "python",
        "machine learning",
        "sql",
        "java",
        "deep learning",
        "pandas",
        "numpy",
        "tensorflow",
        "data analysis",
        "communication",
        "react",
        "html",
        "css",
        "javascript",
        "figma",
        "ui",
        "ux",
        "langchain",
        "openai",
        "pytorch"
    ]

    found = []

    for skill in skills:

        if skill in text:
            found.append(skill)

    return found

# recommending improvements
def suggest_improvements(skills):

    recommendations = {

        "ML Engineer": [
            "tensorflow",
            "pytorch",
            "deep learning"
        ],

        "Data Scientist": [
            "statistics",
            "power bi",
            "tableau"
        ],

        "Web Developer": [
            "react",
            "javascript",
            "node"
        ],

        "UI/UX Designer": [
            "figma",
            "wireframing",
            "prototyping"
        ]
    }

    return recommendations

# upload file
uploaded_file = st.file_uploader(
    "Upload Resume",
    type=["pdf"]
)

if uploaded_file is not None:

    # extracting text
    resume_text = extract_text(uploaded_file)

    # cleaning text
    cleaned_text = clean_text(resume_text)

    # preview
    st.subheader("Resume Preview")

    st.write(resume_text[:1200])

    # predicting role
    predicted_role = model.predict([cleaned_text])[0]

    st.subheader("Predicted Job Category")

    st.success(predicted_role)

    # detecting skills
    st.subheader("Detected Skills")

    skills = detect_skills(cleaned_text)

    if len(skills) > 0:

        for skill in skills:
            st.write("•", skill)

    else:
        st.write("No major skills detected")

    # recommendations
    st.subheader("Recommended Skills To Learn")

    recommendations = suggest_improvements(skills)

    if predicted_role in recommendations:

        for item in recommendations[predicted_role]:

            if item not in skills:
                st.write("•", item)