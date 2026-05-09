# AI Resume Screening & Skill Match System

This is a simple machine learning project that predicts suitable job categories from resumes.

The project takes resume PDFs as input, extracts the text, and predicts the most relevant role using NLP and machine learning techniques.

I built this project to learn:
- NLP basics
- TF-IDF vectorization
- Machine learning pipelines
- Resume text analysis
- Streamlit deployment

## Features

- Upload resume PDF
- Extract resume text using PyPDF2
- Predict job category
- Detect important skills from resume
- Recommend additional skills to learn
- Simple Streamlit UI

## Predicted Categories

Currently the model predicts:
- ML Engineer
- Data Scientist
- Web Developer
- UI/UX Designer

## Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- PyPDF2

## ML Concepts Used

- TF-IDF Vectorization
- Logistic Regression
- Text Classification
- Pipeline
- NLP Preprocessing

## Project Structure

```text
res_project/
│
├── app.py
├── train_model.py
├── dataset.csv
├── model.pkl
├── requirements.txt
└── README.md


How To Run

Install libraries:

pip install -r requirements.txt

Train model:

python train_model.py

Run app:

streamlit run app.py
Future Improvements
Better dataset
More job categories
Resume ranking system
Better UI design
Deep learning models
Learning Outcome

This project helped me understand how machine learning can be used for real-world resume analysis systems.