
# Import Flask tools for creating routes and handling form submissions
from flask import Flask, render_template, request

# Import pandas to organize patient information
import pandas as pd

# Import joblib to load the trained machine learning model
import joblib

# Create the Flask application
app = Flask(__name__)

# Load the saved heart disease prediction pipeline
model = joblib.load("heart_disease_model.pkl")


# Create the homepage route
@app.route("/")
def home():
    # Display the patient information form
    return render_template("index.html")


# Create a route to process patient information
@app.route("/predict", methods=["POST"])
def predict():

    # Collect patient information submitted through the form
    patient_data = {
        "age": int(request.form["age"]),
        "sex": request.form["sex"],
        "blood_pressure": int(request.form["blood_pressure"]),
        "cholesterol": int(request.form["cholesterol"]),
        "bmi": float(request.form["bmi"]),
        "smoker": request.form["smoker"],
        "diabetes": request.form["diabetes"],
        "physical_activity": int(request.form["physical_activity"]),
        "family_history": request.form["family_history"],
        "stress_level": int(request.form["stress_level"])
    }

    # Convert the patient information into a DataFrame
    patient_df = pd.DataFrame([patient_data])

    # Generate a prediction using the trained model
    prediction = model.predict(patient_df)[0]

    # Convert the numerical prediction into readable text
    if prediction == 1:
        result = "Heart Disease"
    else:
        result = "No Heart Disease"

    # Display the prediction result on the styled HTML page
    return render_template("index.html", result=result)
    
# Run the Flask application
if __name__ == "__main__":
    app.run(debug=True)
