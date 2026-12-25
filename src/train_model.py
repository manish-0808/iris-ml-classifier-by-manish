
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay

import matplotlib.pyplot as plt

# Load Dataset

df = pd.read_csv("data/iris.csv")

print("Dataset Loaded Successfully!")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

# Separate Features and Target

X = df.drop(columns=["target", "species"])

y = df["target"]

print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())

# Split Dataset into Training and Testing Data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Create Machine Learning Models

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# Train and Evaluate Models

results = {}

for name, model in models.items():

    print("\nTraining:", name)

    # Train Model
    model.fit(X_train, y_train)

    # Make Predictions
    y_pred = model.predict(X_test)

    # Calculate Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    results[name] = accuracy

    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=[
                "Setosa",
                "Versicolor",
                "Virginica"
            ],
            zero_division=0
        )
    )

# Compare Model Accuracy

print("\nModel Comparison:")

for name, accuracy in results.items():
    print(name, ":", round(accuracy * 100, 2), "%")


# Select Best Model

best_model_name = max(results, key=results.get)

best_model = models[best_model_name]

print("\nBest Model:", best_model_name)


# Save Best Model

joblib.dump(best_model, "models/best_iris_model.pkl")

print("\nBest Model Saved Successfully!")

# Generate Confusion Matrix

ConfusionMatrixDisplay.from_estimator(
    best_model,
    X_test,
    y_test,
    display_labels=[
        "Setosa",
        "Versicolor",
        "Virginica"
    ],
    cmap="Blues"
)

plt.title("Confusion Matrix - Best Iris Model")
plt.tight_layout()

plt.savefig(
    "visualizations/confusion_matrix.png"
)

plt.show()
