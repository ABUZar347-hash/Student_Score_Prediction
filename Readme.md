# Student Score Prediction Using Linear Regression

## Project Overview
This project predicts a student's expected examination score based on the number of study hours using a Machine Learning algorithm called Linear Regression.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit

## Project Features
- Dataset creation and exploration
- Data preprocessing and train-test splitting
- Linear Regression model training
- Model evaluation using MAE, MSE, RMSE and R²
- Regression line visualization
- Saving the trained model using Joblib
- Interactive prediction application using Streamlit

## Project Structure
- `student_prediction.py` — Model training and evaluation
- `student_model.pkl` — Saved trained model
- `student_score_plot.png` — Regression visualization
- `app.py` — Streamlit application
- `requirements.txt` — Project dependencies

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the training script:

```bash
python student_prediction.py
```

Launch the web application:

```bash
streamlit run app.py
```

## Dataset Note
This is an educational project using a small, manually created dataset of 10 records. Its performance metrics are illustrative and should not be interpreted as evidence of real-world predictive accuracy.

## Author
Mohammad Abuzar