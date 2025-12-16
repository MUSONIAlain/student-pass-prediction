import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Number of students
num_students = 200

# Create the dataset
data = {
    "study_hours": np.random.randint(1, 20, num_students),
    "attendance": np.random.randint(50, 100, num_students),
    "previous_scores": np.random.randint(40, 100, num_students),
    "extracurricular": np.random.randint(0, 2, num_students),
    "participation": np.random.randint(0, 11, num_students),
    "course_difficulty": np.random.randint(1, 11, num_students),
}

df = pd.DataFrame(data)




# Simple rule to create pass/fail outcome
df["pass"] = (
    (df["study_hours"] > 8) &
    (df["attendance"] > 70) &
    (df["previous_scores"] > 60)
).astype(int)

print(df.head())
from sklearn.model_selection import train_test_split

# Features (X) and Target (y)
X = df.drop("pass", axis=1)
y = df["pass"]

# Save all students to a CSV file
df.to_csv("students_dataset.csv", index=False)

print("Dataset saved as students_dataset.csv")

print("Features shape:", X.shape)
print("Target shape:", y.shape)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training set size:", X_train.shape)
print("Testing set size:", X_test.shape)

from sklearn.linear_model import LogisticRegression

# Create the model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train, y_train)

print("Model training completed.")

# Predict on test data
y_pred = model.predict(X_test)

print("First 10 predictions:", y_pred[:10])

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)
print("Model accuracy:", accuracy)

# Probability of pass/fail
y_prob = model.predict_proba(X_test)

print("First student probabilities:", y_prob[0])

# Show feature importance
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_[0]
})

print(feature_importance.sort_values(by="Coefficient", ascending=False))

# Example: one student entered by a teacher
new_student = pd.DataFrame([{
    "study_hours": 12,
    "attendance": 85,
    "previous_scores": 70,
    "extracurricular": 1,
    "participation": 6,
    "course_difficulty": 7
}])

prediction = model.predict(new_student)
probability = model.predict_proba(new_student)

print("Prediction:", "Pass" if prediction[0] == 1 else "Fail")
print("Confidence:", probability[0][1] * 100, "%")

import joblib

joblib.dump(model, "student_pass_model.pkl")
print("Model saved successfully.")

loaded_model = joblib.load("student_pass_model.pkl")

test_prediction = loaded_model.predict(new_student)
print("Loaded model prediction:", "Pass" if test_prediction[0] == 1 else "Fail")

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Display it
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fail", "Pass"])
disp.plot()

plt.title("Confusion Matrix - Student Pass Prediction")
plt.show()
from sklearn.metrics import roc_curve, auc

# Get probabilities for the positive class (Pass)
y_probs = model.predict_proba(X_test)[:, 1]

# ROC values
fpr, tpr, thresholds = roc_curve(y_test, y_probs)
roc_auc = auc(fpr, tpr)

# Plot ROC curve
plt.figure()
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Student Pass Prediction")
plt.legend()
plt.show()











