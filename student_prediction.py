import pandas as pd
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import joblib
import streamlit as st

data={
    'Study Hours':[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Student_Score':[20, 25, 35, 40, 50, 55, 65, 70, 85, 95] 
}
df= pd.DataFrame(data)
print(df)
print(df.head())
print(df.shape)
print(df.info)
print(df.describe())

X =df[['Study Hours']]
y = df['Student_Score']
print("Feature(x):")
print(X)
print("Target)(y):")
print(y)

X_train,X_test,y_train,y_test=train_test_split(
    X,y, test_size=0.2, random_state=42
)
print("X_tarin shape:",X_train.shape)
print("X_test shape:",X_test.shape)
print("y_train shape:",y_train.shape)
print("y_test shape:",y_test.shape)

model =LinearRegression()
print("Model created successfully!")
model.fit(X_train, y_train)
print("Model trained successfully!")
print("Coefficient:",model.coef_)
print("Intercept:",model.intercept_)
y_pred =model.predict(X_test)
print("Actual Student Scores:")
print(y_test.values)
print("Predicted student Scores:")
print(y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test,y_pred)
rmse = mse ** 0.5
r2= r2_score(y_test,y_pred)
print("Model PERFORMENCE")
print("Mean Absolute Error:",mae)
print("Mean squared  Error:",mse)
print("Root mean squared Error:",rmse)
print("R2 Score:",r2)

plt.scatter(X, y, label="Actual Student Scores")

plt.plot(X, model.predict(X), label="Regression Line")

plt.xlabel("Study Hours")
plt.ylabel("Student Score")

plt.title("Student Score Prediction")

plt.legend()

plt.savefig("student_score_plot.png", dpi=300)

plt.close()

print("Graph saved successfully!")
joblib.dump(model,"student_model.pkl")
print("Model saved successfullly!")  
model=joblib.load("student_model.pkl")
st.set_page_config(
    page_title="Student score prediction",
    page_icon="🎓"
)  
study_hours = st.number_input(
    "Enter Study Hours",
    min_value=0.0,
    max_value=24.0,
    value=5.0,
    step=0.5
)
