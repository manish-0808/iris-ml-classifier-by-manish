
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/best_iris_model.pkl")

# Flower species names
species_names = [
    "Setosa",
    "Versicolor",
    "Virginica"
]

# Page configuration
st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="centered"
)

# Application title
st.title("🌸 Iris Flower Classification")
st.write(
    "Enter flower measurements below to predict its species."
)

st.divider()

# Input measurements
st.subheader("Enter Flower Measurements")

sepal_length = st.slider(
    "Sepal Length (cm)",
    4.0, 8.0, 5.1, 0.1
)

sepal_width = st.slider(
    "Sepal Width (cm)",
    2.0, 4.5, 3.5, 0.1
)

petal_length = st.slider(
    "Petal Length (cm)",
    1.0, 7.0, 1.4, 0.1
)

petal_width = st.slider(
    "Petal Width (cm)",
    0.1, 2.5, 0.2, 0.1
)

# Prepare input data
input_data = pd.DataFrame({
    "sepal length (cm)": [sepal_length],
    "sepal width (cm)": [sepal_width],
    "petal length (cm)": [petal_length],
    "petal width (cm)": [petal_width]
})

st.divider()

# Prediction button
if st.button("Predict Flower Species"):

    prediction = model.predict(input_data)[0]

    predicted_species = species_names[int(prediction)]

    st.success(
        f"Predicted Flower Species: {predicted_species}"
    )

    # Prediction probabilities
    probabilities = model.predict_proba(input_data)[0]

    probability_df = pd.DataFrame({
        "Species": species_names,
        "Probability": probabilities
    })

    st.subheader("Prediction Probabilities")

    st.bar_chart(
        probability_df.set_index("Species")
    )

    st.caption(
        "Probabilities are model estimates, not guarantees."
    )
