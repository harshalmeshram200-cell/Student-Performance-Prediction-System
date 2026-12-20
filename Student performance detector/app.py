
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓"
)

@st.cache_resource
def load_model():
    return joblib.load("student_performance_model.pkl")

model = load_model()

st.title("🎓 Student Performance Prediction")
st.write("Enter student details to predict the final grade (G3).")

@st.cache_data
def load_dataset():
    return pd.read_csv("data/student-mat.csv", sep=";")

df = load_dataset()
X = df.drop(columns=["G3"])

st.info("Fill in the student's details below.")

student = {}

for column in X.columns:
    if pd.api.types.is_numeric_dtype(X[column]):
        minimum = int(X[column].min())
        maximum = int(X[column].max())
        default = int(X[column].median())

        student[column] = st.number_input(
            column,
            min_value=minimum,
            max_value=maximum,
            value=default,
            step=1
        )
    else:
        options = sorted(X[column].dropna().unique().tolist())

        student[column] = st.selectbox(
            column,
            options=options
        )

if st.button("Predict Final Grade"):
    input_df = pd.DataFrame([student], columns=X.columns)
    prediction = float(model.predict(input_df)[0])
    prediction = max(0, min(20, prediction))

    st.success(f"Predicted Final Grade: {prediction:.2f} / 20")
    st.caption("This is an estimate, not a guaranteed exam result.")



# command to ruun the student performance predector app
# python -m streamlit run app.py