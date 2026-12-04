[README.md](https://github.com/user-attachments/files/35882524/README.md)
# Fake Job Posting Detection using Machine Learning

A beginner-friendly NLP and machine-learning project that classifies job advertisements as **real** or **fraudulent**.

## Features
- Text preprocessing with TF-IDF
- Logistic Regression classification
- Train/test split with stratification
- Accuracy, classification report, and confusion matrix
- Predicts a label for a custom job description

## Project structure
```text
fake_job_detection/
├── data/
│   └── fake_job_postings.csv
├── models/
├── src/
│   └── train.py
├── predict.py
├── requirements.txt
└── README.md
```

## Dataset
Download the Kaggle **Real or Fake Job Posting Prediction** dataset and place the CSV at:
`data/fake_job_postings.csv`

Expected columns:
- `title`
- `company_profile`
- `description`
- `requirements`
- `benefits`
- `fraudulent` (0 = real, 1 = fraudulent)

Dataset source: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction

## Setup (Windows)
```bash
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Train the model
```bash
python src/train.py
```
The trained model is saved in `models/fake_job_model.joblib`.

## Make a prediction
```bash
python predict.py
```
Edit the sample job text in `predict.py` to test another advertisement.

## Important
This is an educational project. Predictions are not proof that a job posting is fraudulent. Verify employers and offers independently.
