# import numpy as np
# import pandas as pd 
# data = {
#     "Name": ["Harshal","Rahul","Priya","Harsha","Neha"],
#     "study_hours": [2,4,3,np.nan,2],
#     "Marks": [55,85,70,90,55]
# }
# df = pd.DataFrame(data)
# print(df.head())
# print(df.info())
# print(df.describe())
# print("Missing values : \n",df.isnull().sum())
# print("Duplicate rows : ",df.duplicated().sum())

# df = df.drop_duplicates()
# df["study_hours"] = df["study_hours"].fillna(df["study_hours"].median())
# print(df)



# import numpy as np 
# import pandas as pd 
# import sklearn
# import matplotlib as mat
# print("Numpy version :",np.__version__)
# print("pandas version :",pd.__version__)
# print("skleanr :",sklearn.__version__)
# print("Matplotlib version:",mat.__version__)
# print("ML seetup successfull...")


import pandas as pd

# Load the student dataset
df = pd.read_csv("data/student-mat.csv", sep=";")

# Understand the dataset
print("\n--- Dataset Shape ---")
print(df.shape)

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Column Names ---")
print(df.columns.tolist())

print("\n--- Dataset Information ---")
df.info()

print("\n--- Statistical Summary ---")
print(df.describe())

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Duplicate Rows ---")
print(df.duplicated().sum())

print("\n--- Final Grade (G3) ---")
print(df["G3"].describe())


# Check missing values
print("\n... Missing values ...")
print(df.isnull().sum().sum())

#check duplicate rows
print("\n... Duplicate values ...")
print(df.duplicated().sum())

# Check final grade distribution
print("n... Final grade counts ...")
print(df["G3"].value_counts().sort_index())

# Check target statistics
print("\n... Final Grade Statistics ...")
print(df["G3"].describe())


# cd "C:\Users\Saurabh\Desktop\ML - Projects"
# python ML.py
# python -m streamlit run app.py
# --------------------------------
# Machine Learning Model
# Student Performance Prediction
# --------------------------------

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import numpy as np
import joblib

# Select input features and target

# Separate features and target
X = df.drop(columns=["G3"])
y = df["G3"]

# Identify numerical and categorical columns
numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

# Preprocess both types of data
preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), numeric_features),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_features)
    ]
)

# Build complete ML pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n--- Model Performance ---")
print("MAE:", round(mae, 3))
print("MSE:", round(mse, 3))
print("RMSE:", round(rmse, 3))
print("R2 Score:", round(r2, 3))

# Save complete pipeline
joblib.dump(model, "student_performance_model.pkl")
print("Model and preprocessing saved successfully!")


print("Model saved successfully!")

# Test prediction for a new studentZ
sample_student = X_test.iloc[[0]]
predicted_grade = model.predict(sample_student)
predicted_grade = model.predict(sample_student)

print("\n... New student prediction ,,, ")
print("Predicted final grade(G3):",round(predicted_grade[0],2))

