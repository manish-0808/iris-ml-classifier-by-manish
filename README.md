# 🌸 Iris Flower Classification

## Project Overview
This project uses Machine Learning to classify Iris flowers into three species based on their physical measurements.

The application predicts the flower species using a trained Machine Learning model and provides an interactive web interface built with Streamlit.

## 🎯 Project Objectives
- Understand and analyse the Iris dataset.
- Perform Exploratory Data Analysis (EDA).
- Visualize relationships between flower features.
- Train and compare multiple Machine Learning algorithms.
- Evaluate model performance.
- Build an interactive flower prediction application.

## 📊 Dataset Information
The Iris dataset contains 150 records and 4 input features.

**Input Features:**
1. Sepal Length (cm)
2. Sepal Width (cm)
3. Petal Length (cm)
4. Petal Width (cm)

**Target Classes:**
- Setosa
- Versicolor
- Virginica

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## 🤖 Machine Learning Algorithms
Three classification algorithms were trained and compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest

The best-performing model was selected based on test accuracy.

**Best Model:** [Logistic Regression]

**Test Accuracy:** [93.33%]

## 📈 Project Visualizations
- Species Count Plot
- Feature Relationship Pair Plot
- Petal Length Box Plot
- Confusion Matrix

## 🚀 How to Run This Project

### 1. Clone the repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder
```bash
cd 01-Iris-Flower-Classification
```

### 3. Create a virtual environment
```bash
python -m venv venv
```

### 4. Activate virtual environment (Windows)
```bash
venv\Scripts\activate
```

### 5. Install dependencies
```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application
```bash
streamlit run app.py
```

## 💻 Application Features
- Interactive flower measurement inputs.
- Real-time species prediction.
- Prediction probability visualization.
- User-friendly Streamlit interface.

## 📁 Project Structure
```text
01-Iris-Flower-Classification/
│
├── app.py
├── README.md
├── requirements.txt
│
├── data/
│   └── iris.csv
│
├── models/
│   └── best_iris_model.pkl
│
├── src/
│   ├── eda.py
│   └── train_model.py
│
└── visualizations/
    ├── species_count.png
    ├── feature_relationship.png
    ├── petal_boxplot.png
    └── confusion_matrix.png
```

## 📚 Learning Outcomes
Through this project, I learned:
- Data cleaning and exploration.
- Data visualization.
- Feature and target separation.
- Training and testing ML datasets.
- Classification algorithms.
- Model evaluation.
- Building an ML web application using Streamlit.

## 👨‍💻 Author
Manish Kumar

Computer Science Engineering Student

GitHub: https://github.com/manish-0808

---

**Project Status:** Completed locally; GitHub publication and deployment in progress.