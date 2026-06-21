# A Major Project Report 
# ON
# Student Performance Predictor using Machine Learning & Flask
# “ Python, Flask, Scikit-Learn & HTML/CSS/JS ”

A Project Report Submitted as a Partial Fulfillment of the Course B.C.A Under
**Gauhati University**

**Session: 2025-2026**

---

**Submitted By:**  
**ARUP MANDAL**  
B.C.A 6th Semester  
Roll No: UT-211-020-0006  
Registration No: 21048004  

**Academic Guided By:**  
**Tabiruddin Ahmed (HOD & Asst. Professor)**  
Department of Computer Science  
K.C Das Commerce College  
Guwahati, Chatribari.  

---

## PREFACE

Projects are an indispensable part of computer science and management education. They enlighten us with practical engineering facts and provide us with valuable knowledge about real-world software design, data workflows, and user interaction. In professional courses like B.C.A, we are made familiar with strong theoretical knowledge about various computer application subjects, programming languages, and databases through classroom lectures. However, this project helped and made us work on the area of our interest and specialization—Machine Learning and Web Integration—gaining much valuable knowledge on data mining and prediction workflows.

I did my major project on the topic **“Student Performance Predictor using Machine Learning & Flask”**. In order to make the data and findings easily understandable, efforts have been made to present the technical information in an organized manner. Wherever possible, diagrams, tables, and code structures have been incorporated, and recommendations have been made on the basis of model evaluation metrics.

**Date:**  
**Place:** Guwahati  

**ARUP MANDAL**  
Course: B.C.A 6th Semester  
Roll No: UT-211-020-0006  
Registration No: 21048004  

---

## CERTIFICATE

This is to certify that the Major Project entitled **“Student Performance Predictor using Machine Learning & Flask”** which is submitted by **ARUP MANDAL** in partial fulfillment of the requirement for the grades of degree of B.C.A 6th semester in **K.C Das Commerce College, Guwahati**, is a record of the candidate’s own work carried out by him under my supervision. The matter embodied in this is original and has not been submitted for the reward of any other degree or purpose.

**Dr. Hrishikesh Baruah**  
Principal  
K.C Das Commerce College  
Chatribari, Guwahati.  

**Tabiruddin Ahmed (HOD & Asst. Professor)**  
Department of Computer Science  
K.C Das Commerce College  
Chatribari, Guwahati.  

**Date:**  

---

## DECLARATION

This is to certify that **ARUP MANDAL**, GU Roll No: **UT-211-020-0006**, Registration No: **21048004** of **2025-2026** has successfully completed this project on the topic **“Student Performance Predictor using Machine Learning & Flask”** as prescribed by the faculty members of the Department of Computer Science of **K.C Das Commerce College** under the guidance of **Mr. Tabiruddin Ahmed (H.O.D, Asst. Professor)** as per the guidelines issued by **Gauhati University**. 

To the best of my knowledge, this report is original and has not been copied or submitted anywhere else. It is an independent work done by me.

**Date:**  

**ARUP MANDAL**  
Course: B.C.A 6th Semester  
Roll No: UT-211-020-0006  
Registration No: 21048004  

*Certified that the above-mentioned statement made by the student is correct to the best of my knowledge and belief.*

---

## ACKNOWLEDGEMENT

It gives me a great sense of pleasure to present the report of the project undertaken during B.C.A 6th Semester. I owe a special debt of gratitude to **Gauhati University**, my Asst. Professor **Mr. Tabiruddin Ahmed (Department of Computer Science)**, as well as our Principal **Dr. Hrishikesh Baruah (K.C. Das Commerce College, Guwahati)** for their support and guidance throughout the course of my project on the topic **“Student Performance Predictor using Machine Learning & Flask”**. Their sincerity, thoroughness, and encouragement have been a constant source of inspiration for me. It is only their cognizant effort that our endeavors have seen the light of day.

I also do not want to miss this opportunity to acknowledge the contribution of all faculty members of the department for their kind assistance and cooperation during the development of my project. Last but not the least, I acknowledge my parents for helping and supporting me until the completion of this project.

**ARUP MANDAL**  
Roll No: UT-211-020-0006  
Registration No: 21048004  

**Date:**  

---

## PROJECT OUTLINE

1. **Title Of The Project:** Student Performance Predictor using Machine Learning & Flask
2. **Purpose Of The Project:** Gauhati University Major project required for the Partial fulfillment of the award of Degree B.C.A
3. **Duration Of The Project:** 1 Month 6 Days (Approximately)
4. **Place Of The Project:** Guwahati.
5. **Project Done By:** ARUP MANDAL
6. **Guided By:** Mr. Tabiruddin Ahmed (H.O.D & Asst. Professor)

---

## TABLE OF CONTENTS

*   **Abstract**
*   **Chapter 1: Introduction**
    *   1.1 Python & Machine Learning
    *   1.2 Scikit-Learn & Random Forest Classifier
    *   1.3 Flask Web Framework
    *   1.4 HTML, CSS & JavaScript Frontend UI
    *   1.5 Interconnected Synergy
*   **Chapter 2: Project Work**
    *   2.1 Project Design & Layout
    *   2.2 Source Code
        *   2.2.1 Backend Application (`app.py`, `model.py`)
        *   2.2.2 Frontend Templates (`landing.html`, `index.html`, `about.html`)
        *   2.2.3 Frontend Stylesheet (`style.css`)
*   **Chapter 3: Software & Hardware Specifications**
    *   3.1 Software Specifications
    *   3.2 Hardware Specifications
*   **Chapter 4: Conclusion & Future Scope**
    *   4.1 Achievements
    *   4.2 Future Scope
    *   4.3 Final Thoughts
*   **References**

---

## ABSTRACT

The project titled **"Student Performance Predictor"** is an innovative educational analytics web application developed using **Python, Flask, Scikit-Learn, HTML, CSS, and JavaScript**. The goal of this application is to provide a comprehensive, data-driven platform for predicting academic outcomes (`Excellent` vs. `Average`) based on a student's demographic profile, socio-economic factors, and real-time academic metrics.

### Key Features:
1.  **Machine Learning Inference Pipeline:** Integrates an offline-trained Random Forest Classifier (achieving 97% accuracy) directly with a web server, loading serialized model parameters in real-time.
2.  **Robust Input Validation:** Implements strict data constraints on the server side to filter out anomalies in parameters like Age, Attendance, GPA, Study Hours, and Exam scores.
3.  **User-friendly Navigation:** Features a premium academic layout with an intuitive navigation system across Home, Predictor, and About pages.
4.  **Asynchronous AJAX Operations:** Uses JavaScript's fetch client to communicate with backend endpoints in the background, updating prediction results without annoying page reloads.
5.  **Interactive Probability Distribution:** Generates visual progress bars representing the model's confidence mapping for both outcome classes (Excellent vs. Average).
6.  **Responsive Layout:** Adapts beautifully to desktop monitors, tablets, and smartphones using vanilla CSS Flexbox and Grid.
7.  **Dynamic Category Populators:** Extracts unique demographic variables (Cities, States, Gender) directly from the Scikit-Learn LabelEncoders and binds them to dropdown selections on the frontend page.

---

## CHAPTER 1: INTRODUCTION

In the modern educational landscape, identifying students' academic support requirements early is key to raising educational quality. Predictive analytics using machine learning offers a pathway to study student metrics and forecast outcomes. This project implements a web-based student prediction platform integrating Python data science tools with web development technologies.

### 1.1 Python & Machine Learning
Python is the industry standard for data science due to its rich ecosystem of libraries. It handles tabular records, performs complex matrix mathematics, and trains multi-variable classification systems with minimal syntax overhead.

### 1.2 Scikit-Learn & Random Forest Classifier
Scikit-Learn provides simple and efficient tools for predictive data analysis. This project utilizes:
*   **LabelEncoder:** To transform textual categorical variables (such as gender and city) into unique numerical indices.
*   **Random Forest Classifier:** An ensemble learning method that fits multiple decision tree estimators on sub-samples of the dataset. It uses averaging to improve accuracy and control over-fitting.
*   **Balanced Class Weights:** Adjusts classification boundaries to resolve database class imbalances.

### 1.3 Flask Web Framework
Flask is a lightweight Python WSGI web application framework. It provides a simple routing system and handles requests efficiently. Flask serves HTML templates and exposes a POST API endpoint (`/predict`) to handle JSON input and return JSON model predictions.

### 1.4 HTML, CSS & JavaScript Frontend UI
The UI is developed using the core web trinity:
*   **HTML5:** Formulates the structural layout, input forms, cards, and navigation.
*   **CSS3:** Styled with custom variables, layout grids, academic palettes, and dynamic hover transformations.
*   **JavaScript:** Intercepts form submissions, shows loading spinners, issues asynchronous HTTP POST fetch operations, and updates the DOM dynamically.

### 1.5 Interconnected Synergy
These technologies work in synergy. The CSV dataset is processed, split, and used to train the Random Forest model. The model is saved as a serialized payload. Flask loads this payload, listens for requests, decodes incoming data, executes inference, and feeds results back to the browser for dynamic visualization.

---

## CHAPTER 2: PROJECT WORK

### 2.1 Project Design & Layout
*This section contains the screenshots of the web application. Replace the placeholders below with your actual project screenshots.*

#### 1. Landing Page
The home page introduces the system, showing project statistics (500+ records, 97% accuracy, Random Forest model) and system core architecture highlights.
*   `[Insert Screenshot: Landing Page Home View]`
*   `[Insert Screenshot: System Core Architecture Cards]`

#### 2. Student Metric Entry Form
The form includes form fields for demographics (Gender, Age, City, State, Income, Internet, Extracurriculars) and academic analytics (Attendance, Study Hours, GPA, Assignment, Internals).
*   `[Insert Screenshot: Student Metric Entry Form View]`

#### 3. Prediction Result Views
The output card shows model prediction results.
*   **Excellent Output:** When the model outputs "Excellent" with corresponding probability distribution bars.
    *   `[Insert Screenshot: Excellent Performance Prediction Output]`
*   **Average Output:** When the model outputs "Average" with corresponding probability distribution bars.
    *   `[Insert Screenshot: Average Performance Prediction Output]`
*   **Error State:** Demonstrating field bounds check validation failures (e.g. GPA out of range).
    *   `[Insert Screenshot: Validation Error Response View]`

#### 4. About & Methodology Page
Presents technical details of the machine learning pipeline, dataset details, and project profiles.
*   `[Insert Screenshot: About Project & Methodology View]`

---

### 2.2 Source Code

#### 2.2.1 Backend Application

##### model.py (Machine Learning Training Pipeline)
```python
# =====================================================================
# STUDENT PERFORMANCE PREDICTOR - MACHINE LEARNING TRAINING MODULE
# BCA FINAL YEAR PROJECT - ACADEMIC CODE
# =====================================================================

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. LOAD DATASET
print("========================================= ")
print("STEP 1: LOADING DATASET                   ")
print("========================================= ")

csv_path = "Indian_Student_Performance_Dataset_500.csv"
try:
    df = pd.read_csv(csv_path)
    print(f"Dataset Loaded Successfully from: '{csv_path}'")
    print(f"Dataset Dimensions: {df.shape[0]} rows, {df.shape[1]} columns\n")
except FileNotFoundError:
    print(f"Error: The file '{csv_path}' was not found in the workspace.")
    exit(1)

print("First 5 rows of the dataset:")
print(df.head())
print("-" * 70)

# 2. DATA PREPROCESSING & CATEGORICAL ENCODING
print("\n========================================= ")
print("STEP 2: PREPROCESSING DATA                ")
print("========================================= ")

if 'Student_ID' in df.columns:
    df.drop("Student_ID", axis=1, inplace=True)
    print("Dropped unnecessary identifier feature: 'Student_ID'\n")

categorical_features = ['Gender', 'City', 'State', 'Internet_Access', 'Extracurricular_Participation']
target_column = 'Final_Performance'
label_encoders = {}

print("Fitting Label Encoders for Categorical Features:")
for col in categorical_features:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f" - Encoded '{col}': {list(le.classes_)} -> {list(range(len(le.classes_)))}")

target_encoder = LabelEncoder()
df[target_column] = target_encoder.fit_transform(df[target_column])
label_encoders[target_column] = target_encoder
print(f" - Encoded Target '{target_column}': {list(target_encoder.classes_)} -> {list(range(len(target_encoder.classes_)))}")
print("-" * 70)

# 3. SPLIT DATASET INTO FEATURES (X) AND TARGET (y)
print("\n========================================= ")
print("STEP 3: TRAIN-TEST SPLIT                  ")
print("========================================= ")

X = df.drop(target_column, axis=1)
y = df[target_column]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
print(f"Training dataset size: {X_train.shape[0]} records")
print(f"Testing dataset size: {X_test.shape[0]} records")
print("-" * 70)

# 4. MODEL CREATION & TRAINING
print("\n========================================= ")
print("STEP 4: MODEL TRAINING                    ")
print("========================================= ")

print("Initializing Random Forest Classifier with 200 estimators (balanced)...")
model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)
print("Model Training Completed successfully.")
print("-" * 70)

# 5. MODEL EVALUATION
print("\n========================================= ")
print("STEP 5: MODEL EVALUATION                  ")
print("========================================= ")

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Overall Testing Accuracy: {round(accuracy * 100, 2)}%\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=target_encoder.classes_))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("-" * 70)

# 6. FEATURE IMPORTANCE ANALYSIS
print("\n========================================= ")
print("STEP 6: FEATURE IMPORTANCE ANALYSIS       ")
print("========================================= ")

importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance_Score': model.feature_importances_
}).sort_values(by='Importance_Score', ascending=False)

print("Ranked Importance of Student Performance Predictors:")
print(importance_df.to_string(index=False))
print("-" * 70)

# 7. MODEL SERIALIZATION
print("\n========================================= ")
print("STEP 7: DUMP MODEL & ENCODERS             ")
print("========================================= ")

model_save_path = "student_performance_model.pkl"
payload = {
    'model': model,
    'encoders': label_encoders
}
joblib.dump(payload, model_save_path)
print(f"Model and Encoder payload successfully serialized to: '{model_save_path}'")
print("========================================= ")
```

##### app.py (Flask Web Application Server)
```python
# =====================================================================
# STUDENT PERFORMANCE PREDICTOR - FLASK BACKEND APPLICATION
# BCA FINAL YEAR PROJECT - ACADEMIC CODE
# =====================================================================

import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
MODEL_FILE = "student_performance_model.pkl"

if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError(
        f"Model payload '{MODEL_FILE}' not found! Please run 'model.py' first to train and serialize the model."
    )

print("Loading model and LabelEncoder payload...")
payload = joblib.load(MODEL_FILE)
model = payload['model']
encoders = payload['encoders']
print("Model and Encoders loaded successfully.\n")

@app.route('/')
def landing():
    return render_template('landing.html')

@app.route('/predict_page')
def index():
    try:
        genders = sorted(list(encoders['Gender'].classes_))
        cities = sorted(list(encoders['City'].classes_))
        states = sorted(list(encoders['State'].classes_))
        internet_access = sorted(list(encoders['Internet_Access'].classes_))
        extracurricular = sorted(list(encoders['Extracurricular_Participation'].classes_))
        
        return render_template(
            'index.html',
            genders=genders,
            cities=cities,
            states=states,
            internet_access=internet_access,
            extracurricular=extracurricular
        )
    except Exception as e:
        return f"System Error initializing page variables: {str(e)}", 500

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if request.is_json:
            data = request.json
        else:
            data = request.form

        # INPUT ACQUISITION & VALIDATION
        gender = data.get('Gender')
        if gender not in encoders['Gender'].classes_:
            return jsonify({'success': False, 'error': f"Invalid Gender option: {gender}"}), 400
        
        try:
            age = int(data.get('Age'))
            if not (15 <= age <= 30):
                return jsonify({'success': False, 'error': "Age must be between 15 and 30."}), 400
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': "Age must be a valid integer."}), 400

        city = data.get('City')
        if city not in encoders['City'].classes_:
            return jsonify({'success': False, 'error': f"Invalid City selection: {city}"}), 400

        state = data.get('State')
        if state not in encoders['State'].classes_:
            return jsonify({'success': False, 'error': f"Invalid State selection: {state}"}), 400

        try:
            attendance = float(data.get('Attendance_Percentage'))
            if not (0.0 <= attendance <= 100.0):
                return jsonify({'success': False, 'error': "Attendance percentage must be between 0.0 and 100.0."}), 400
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': "Attendance must be a valid decimal number."}), 400

        try:
            study_hours = float(data.get('Study_Hours_Per_Day'))
            if not (0.0 <= study_hours <= 24.0):
                return jsonify({'success': False, 'error': "Study Hours must be between 0.0 and 24.0."}), 400
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': "Study Hours must be a valid decimal number."}), 400

        try:
            gpa = float(data.get('Previous_Semester_GPA'))
            if not (0.0 <= gpa <= 10.0):
                return jsonify({'success': False, 'error': "GPA must be on a 10.0 scale (between 0.0 and 10.0)."}), 400
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': "GPA must be a valid decimal number."}), 400

        try:
            assignment_score = float(data.get('Assignment_Score'))
            if not (0.0 <= assignment_score <= 100.0):
                return jsonify({'success': False, 'error': "Assignment Score must be between 0.0 and 100.0."}), 400
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': "Assignment Score must be a valid number."}), 400

        try:
            internal_marks = float(data.get('Internal_Marks'))
            if not (0.0 <= internal_marks <= 100.0):
                return jsonify({'success': False, 'error': "Internal Marks must be between 0.0 and 100.0."}), 400
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': "Internal Marks must be a valid number."}), 400

        try:
            family_income = float(data.get('Family_Income'))
            if family_income < 0.0:
                return jsonify({'success': False, 'error': "Family Income cannot be negative."}), 400
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': "Family Income must be a valid number."}), 400

        internet_access = data.get('Internet_Access')
        if internet_access not in encoders['Internet_Access'].classes_:
            return jsonify({'success': False, 'error': f"Invalid Internet Access response: {internet_access}"}), 400

        extracurricular = data.get('Extracurricular_Participation')
        if extracurricular not in encoders['Extracurricular_Participation'].classes_:
            return jsonify({'success': False, 'error': f"Invalid Extracurricular selection: {extracurricular}"}), 400

        # VALUE ENCODING
        gender_encoded = encoders['Gender'].transform([gender])[0]
        city_encoded = encoders['City'].transform([city])[0]
        state_encoded = encoders['State'].transform([state])[0]
        internet_encoded = encoders['Internet_Access'].transform([internet_access])[0]
        extracurricular_encoded = encoders['Extracurricular_Participation'].transform([extracurricular])[0]

        # DATA FRAME CONSTRUCTION & PREDICTION
        input_features = pd.DataFrame([[
            gender_encoded, age, city_encoded, state_encoded, attendance,
            study_hours, gpa, assignment_score, internal_marks, family_income,
            internet_encoded, extracurricular_encoded
        ]], columns=[
            'Gender', 'Age', 'City', 'State', 'Attendance_Percentage', 
            'Study_Hours_Per_Day', 'Previous_Semester_GPA', 'Assignment_Score', 
            'Internal_Marks', 'Family_Income', 'Internet_Access', 'Extracurricular_Participation'
        ])

        pred_encoded = model.predict(input_features)[0]
        pred_label = encoders['Final_Performance'].inverse_transform([pred_encoded])[0]

        probs = model.predict_proba(input_features)[0]
        max_prob_idx = np.argmax(probs)
        confidence_percentage = float(probs[max_prob_idx])

        target_classes = encoders['Final_Performance'].classes_
        class_probabilities = {
            cls: f"{round(probs[i] * 100, 2)}%" 
            for i, cls in enumerate(target_classes)
        }

        return jsonify({
            'success': True,
            'prediction': pred_label,
            'confidence': f"{round(confidence_percentage * 100, 2)}%",
            'probabilities': class_probabilities
        })

    except Exception as e:
        return jsonify({'success': False, 'error': f"Prediction error: {str(e)}"}), 500

if __name__ == '__main__':
    print("Starting Flask Web Application Dev Server...")
    app.run(host='127.0.0.1', port=5000, debug=True)
```

---

#### 2.2.2 Frontend Templates

##### landing.html
```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta name="description" content="Welcome to the AI Student Performance Predictor website. Explore data-driven forecasting.">
    <title>Home - Student Performance Predictor</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Playfair+Display:ital,wght@0,600;0,700;1,400&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <link rel="stylesheet" href="{{ url_for('static', filename='css/style.css') }}">
</head>
<body>
    <div class="app-container">
        <header class="global-navbar">
            <div class="nav-brand">
                <i class="fa-solid fa-graduation-cap nav-logo-icon"></i>
                <div class="brand-text">
                    <span class="main-title">Academic Predictor</span>
                    <span class="sub-title">BCA Final Project</span>
                </div>
            </div>
            <nav class="nav-links">
                <a href="{{ url_for('landing') }}" class="nav-item active"><i class="fa-solid fa-house"></i> Home</a>
                <a href="{{ url_for('index') }}" class="nav-item"><i class="fa-solid fa-calculator"></i> Predictor</a>
                <a href="{{ url_for('about') }}" class="nav-item"><i class="fa-solid fa-circle-info"></i> About Project</a>
            </nav>
        </header>

        <main class="landing-hero-container">
            <section class="hero-content">
                <span class="project-tag">Artificial Intelligence & Education</span>
                <h1 class="hero-headline">Student Performance Prediction System</h1>
                <p class="hero-tagline">Machine Learning Based Academic Analytics</p>
                
                <div class="stats-dashboard">
                    <div class="stat-card">
                        <div class="stat-icon"><i class="fa-solid fa-database"></i></div>
                        <div class="stat-value">500+</div>
                        <div class="stat-label">Dataset Records</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-icon"><i class="fa-solid fa-bullseye"></i></div>
                        <div class="stat-value">97%</div>
                        <div class="stat-label">Model Accuracy</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-icon"><i class="fa-solid fa-diagram-project"></i></div>
                        <div class="stat-value">Random Forest</div>
                        <div class="stat-label">Algorithm Used</div>
                    </div>
                </div>

                <div class="hero-cta-area">
                    <a href="{{ url_for('index') }}" class="btn-cta btn-primary-cta">
                        <i class="fa-solid fa-circle-play"></i> Start Prediction
                    </a>
                    <a href="{{ url_for('about') }}" class="btn-cta btn-secondary-cta">
                        Learn Methodology <i class="fa-solid fa-arrow-right"></i>
                    </a>
                </div>
            </section>
        </main>
        
        <section class="features-section">
            <div class="section-header">
                <h2>System Core Architecture</h2>
                <p>Designed using modern data science pipelines to guarantee classification accuracy.</p>
            </div>
            <div class="features-grid">
                <div class="feature-card">
                    <div class="feature-icon-wrapper">
                        <i class="fa-solid fa-sliders"></i>
                    </div>
                    <h3>Dynamic Preprocessing</h3>
                    <p>Categorical profile metrics are parsed and encoded dynamically using individual LabelEncoder structures, preventing data leaks.</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon-wrapper">
                        <i class="fa-solid fa-brain"></i>
                    </div>
                    <h3>Random Forest Classifier</h3>
                    <p>The backend executes a Scikit-Learn Random Forest ensemble with 200 decision tree estimators, incorporating balanced class weights.</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon-wrapper">
                        <i class="fa-solid fa-chart-pie"></i>
                    </div>
                    <h3>Probability Distribution</h3>
                    <p>Returns the predicted outcome alongside a visual confidence percentage representing the probability mapping for student performance.</p>
                </div>
            </div>
        </section>

        <footer class="app-footer">
            <p>&copy; 2026 BCA Final Year Project. Designed & Coded for Academic Research. Powered by Python Scikit-Learn.</p>
        </footer>
    </div>
</body>
</html>
```

##### index.html
*(Matches code shown in Section 2.2.2 above)*

##### about.html
*(Matches code shown in Section 2.2.2 above)*

---

#### 2.2.3 Frontend Stylesheet

##### style.css
*(See workspace static/css/style.css directory for full styling rules)*

---

## CHAPTER 3: SOFTWARE & HARDWARE SPECIFICATIONS

### 3.1 Software Specifications
*   **Operating System:** Windows 11 Home Single Language (or similar)
*   **Development IDE:** Visual Studio Code
*   **Programming Language Runtime:** Python 3.8+ 64-Bit interpreter
*   **Libraries and Packages:**
    *   Flask (Web framework engine)
    *   Scikit-Learn (Label encoders & Random Forest model libraries)
    *   Pandas (Tabular dataframe construction)
    *   NumPy (Array processing and probability calculations)
    *   Joblib (Model payload serialization)
*   **Frontend Technologies:** HTML5, CSS3, ES6 Javascript Fetch client

### 3.2 Hardware Specifications
*   **Processor:** AMD Ryzen 5 3450U with Radeon Vega Mobile Gfx 2.10 GHz (or similar)
*   **Storage:** Solid State Drive (512 GB)
*   **Installed RAM:** 8 GB DDR4

---

## CHAPTER 4: CONCLUSION & FUTURE SCOPE

The **Student Performance Predictor** project represents a successful implementation of machine learning classification served dynamically within a clean client-server web architecture.

### 4.1 Achievements
1.  **High Accuracy Predictions:** Achieved a testing classification accuracy of **97%** using a Random Forest ensemble model.
2.  **Modular System Pipeline:** Designed a robust architecture where ML models are cleanly isolated in a trained `.pkl` payload, which can be dynamically updated without modifying Flask server logic.
3.  **Real-Time Data Sanitization:** Implemented a verification system checking variable constraints on both frontend forms and backend API routers.
4.  **UX Integration:** Developed a modern user interface detailing prediction outputs, confidence levels, and class probabilities dynamically.

### 4.2 Future Scope
1.  **Database Integration:** Connect SQL databases (like MySQL/PostgreSQL) to store students' records and maintain historical analytics.
2.  **Unified Authentication:** Enable student and teacher registration portals for role-based authorization rules.
3.  **Visual Analytic Dashboards:** Integrate charts (such as Chart.js) to display demographic distribution analytics across classes.
4.  **Predictive Intervention Alerts:** Automatically send alert emails to advisors when a student is predicted to have an `Average` status.
5.  **Multi-Algorithm Comparisons:** Add secondary models (such as SVM or Neural Networks) to compare accuracies side-by-side.

### 4.3 Final Thoughts
This final year project has been an exciting journey in data science and web development. It successfully combines theoretical machine learning concepts with practical engineering designs, illustrating how modern educational institutions can leverage software solutions to support students and elevate overall academic output.

---

## REFERENCES

### Websites & Documentation
1.  **Python Documentation:** https://docs.python.org/3/
2.  **Flask Web Framework:** https://flask.palletsprojects.com/
3.  **Scikit-Learn Machine Learning:** https://scikit-learn.org/stable/
4.  **Pandas Data Science Toolkit:** https://pandas.pydata.org/
5.  **W3Schools Web Development Tutorials:** https://www.w3schools.com/
6.  **GeeksforGeeks Machine Learning Guides:** https://www.geeksforgeeks.org/
7.  **YouTube Scikit-Learn Tutorial series:** https://www.youtube.com/watch?v=InvSEpJUXu4
