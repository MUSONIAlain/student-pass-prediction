from flask import Flask, render_template, request
import pandas as pd
import joblib

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
model = joblib.load("student_pass_model.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None

    if request.method == "POST":
        # Get form values
        study_hours = float(request.form["study_hours"])
        attendance = float(request.form["attendance"])
        previous_scores = float(request.form["previous_scores"])
        extracurricular = int(request.form["extracurricular"])
        participation = float(request.form["participation"])
        course_difficulty = float(request.form["course_difficulty"])

        # Create DataFrame for the model
        student_data = pd.DataFrame([{
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_scores": previous_scores,
            "extracurricular": extracurricular,
            "participation": participation,
            "course_difficulty": course_difficulty
        }])

        # Make prediction
        pred = model.predict(student_data)[0]
        probs = model.predict_proba(student_data)[0]

        if pred == 1:
            prediction = "Pass"
            confidence = round(probs[1] * 100, 2)
        else:
            prediction = "Fail"
            confidence = round(probs[0] * 100, 2)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence
    )


if __name__ == "__main__":
    app.run(debug=True)
