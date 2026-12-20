
# Student Performance Prediction System

## Project Overview

The Student Performance Prediction System is a Machine Learning-based web application that predicts students' academic performance based on relevant input features.

The project aims to analyze student-related factors and estimate their performance using a trained Machine Learning model.

An interactive Streamlit web application allows users to enter student information and receive predicted performance instantly.

## Objectives

- Predict student academic performance using Machine Learning.
- Analyze the relationship between student-related factors and performance.
- Build a predictive model using Python and Scikit-learn.
- Deploy the trained model through an interactive Streamlit application.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Machine Learning

## Machine Learning Model

The project follows these steps:

1. Data Collection
2. Data Preprocessing
3. Exploratory Data Analysis
4. Feature Selection
5. Model Training
6. Model Evaluation
7. Model Deployment using Streamlit

## Model Performance

The trained model achieved the following evaluation results:

| Evaluation Metric | Score |
|---|---:|
| MAE | 1.647 |
| MSE | 5.657 |
| RMSE | 2.378 |
| R² Score | 0.724 |

The R² score of 0.724 indicates that the model explains approximately 72.4% of the variation in the target variable on the evaluated dataset.

## Project Structure

Student-Performance-Prediction/
│
├── app.py
├── model/
│   └── student_performance_model.pkl
├── dataset/
│   └── student_data.csv
├── requirements.txt
├── .gitignore
└── README.md

Note: Update the filenames above to match your actual project structure.

## Installation and Setup

### 1. Clone the Repository

git clone YOUR_GITHUB_REPOSITORY_URL

### 2. Navigate to Project Folder

cd Student-Performance-Prediction

### 3. Install Dependencies

pip install -r requirements.txt

### 4. Run the Application

streamlit run app.py

## Application Features

- Interactive user interface.
- Student performance prediction.
- Machine Learning-based prediction.
- Trained model integration.
- Real-time prediction through Streamlit.

## Future Improvements

- Improve prediction accuracy through hyperparameter tuning.
- Experiment with advanced Machine Learning algorithms.
- Add visual analytics and performance reports.
- Integrate additional student-related features.

## Author

Harshal P. Meshram

B.Tech - Artificial Intelligence and Data Science

GitHub: https://github.com/harshalmeshram200-cell

LinkedIn: https://www.linkedin.com/in/harshal-meshram-993394348/

---

If you find this project useful, feel free to star the repository!
