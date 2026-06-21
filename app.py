# =====================================================================
# STUDENT PERFORMANCE PREDICTOR - FLASK BACKEND APPLICATION
# BCA FINAL YEAR PROJECT - ACADEMIC CODE
# =====================================================================
# Description: This backend script utilizes Flask to handle incoming
#              HTTP requests. It loads the pre-trained Random Forest 
#              Classifier and LabelEncoder mappings, serves the web page, 
#              and exposes a prediction API route `/predict` which 
#              validates inputs and returns classification results as JSON.
# =====================================================================

import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

# Initialize the Flask application
app = Flask(__name__)

# Define the path to the pre-trained model file
MODEL_FILE = "student_performance_model.pkl"

# Check if model exists before starting the web server
if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError(
        f"Model payload '{MODEL_FILE}' not found! "
        f"Please run 'model.py' first to train and serialize the model."
    )

# Load the model and fitted LabelEncoders
print("Loading model and LabelEncoder payload...")
payload = joblib.load(MODEL_FILE)
model = payload['model']
encoders = payload['encoders']
print("Model and Encoders loaded successfully.\n")


# ---------------------------------------------------------------------
# ROUTE 1: LANDING PAGE
# ---------------------------------------------------------------------
@app.route('/')
def landing():
    """
    Renders the landing.html page.
    """
    return render_template('landing.html')


# ---------------------------------------------------------------------
# ROUTE 2: PREDICTOR FORM PAGE
# ---------------------------------------------------------------------
@app.route('/predict_page')
def index():
    """
    Renders the index.html predictor form page. Passes lists of unique categories
    retrieved from the fit LabelEncoders directly to populate select
    dropdowns dynamically on the UI frontend.
    """
    try:
        # Extract unique classes for categorical inputs from LabelEncoders
        genders = sorted(list(encoders['Gender'].classes_))
        cities = sorted(list(encoders['City'].classes_))
        states = sorted(list(encoders['State'].classes_))
        internet_access = sorted(list(encoders['Internet_Access'].classes_))
        extracurricular = sorted(list(encoders['Extracurricular_Participation'].classes_))
        
        # Render the frontend template with these dynamic categories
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


# ---------------------------------------------------------------------
# ROUTE 3: ABOUT & METHODOLOGY PAGE
# ---------------------------------------------------------------------
@app.route('/about')
def about():
    """
    Renders the about.html page detailing methodology, model features,
    and student project specifications.
    """
    return render_template('about.html')


# ---------------------------------------------------------------------
# ROUTE 2: API ENDPOINT FOR RUNNING INFERENCE
# ---------------------------------------------------------------------
@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint that accepts student metrics as JSON or form data,
    validates the inputs against academic constraints, processes 
    and encodes the parameters, and returns model prediction details.
    """
    try:
        # Accept requests in either JSON format or Form submission format
        if request.is_json:
            data = request.json
        else:
            data = request.form

        # -------------------------------------------------------------
        # A. INPUT ACQUISITION & VALIDATION
        # -------------------------------------------------------------
        
        # 1. Gender validation
        gender = data.get('Gender')
        if gender not in encoders['Gender'].classes_:
            return jsonify({'success': False, 'error': f"Invalid Gender option: {gender}"}), 400
        
        # 2. Age validation
        try:
            age = int(data.get('Age'))
            if not (15 <= age <= 30):
                return jsonify({'success': False, 'error': "Age must be between 15 and 30."}), 400
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': "Age must be a valid integer."}), 400

        # 3. City validation
        city = data.get('City')
        if city not in encoders['City'].classes_:
            return jsonify({'success': False, 'error': f"Invalid City selection: {city}"}), 400

        # 4. State validation
        state = data.get('State')
        if state not in encoders['State'].classes_:
            return jsonify({'success': False, 'error': f"Invalid State selection: {state}"}), 400

        # 5. Attendance Percentage validation
        try:
            attendance = float(data.get('Attendance_Percentage'))
            if not (0.0 <= attendance <= 100.0):
                return jsonify({'success': False, 'error': "Attendance percentage must be between 0.0 and 100.0."}), 400
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': "Attendance must be a valid decimal number."}), 400

        # 6. Study Hours Per Day validation
        try:
            study_hours = float(data.get('Study_Hours_Per_Day'))
            if not (0.0 <= study_hours <= 24.0):
                return jsonify({'success': False, 'error': "Study Hours must be between 0.0 and 24.0."}), 400
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': "Study Hours must be a valid decimal number."}), 400

        # 7. Previous Semester GPA validation
        try:
            gpa = float(data.get('Previous_Semester_GPA'))
            if not (0.0 <= gpa <= 10.0):
                return jsonify({'success': False, 'error': "GPA must be on a 10.0 scale (between 0.0 and 10.0)."}), 400
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': "GPA must be a valid decimal number."}), 400

        # 8. Assignment Score validation
        try:
            assignment_score = float(data.get('Assignment_Score'))
            if not (0.0 <= assignment_score <= 100.0):
                return jsonify({'success': False, 'error': "Assignment Score must be between 0.0 and 100.0."}), 400
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': "Assignment Score must be a valid number."}), 400

        # 9. Internal Marks validation
        try:
            internal_marks = float(data.get('Internal_Marks'))
            if not (0.0 <= internal_marks <= 100.0):
                return jsonify({'success': False, 'error': "Internal Marks must be between 0.0 and 100.0."}), 400
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': "Internal Marks must be a valid number."}), 400

        # 10. Family Income validation
        try:
            family_income = float(data.get('Family_Income'))
            if family_income < 0.0:
                return jsonify({'success': False, 'error': "Family Income cannot be negative."}), 400
        except (ValueError, TypeError):
            return jsonify({'success': False, 'error': "Family Income must be a valid number."}), 400

        # 11. Internet Access validation
        internet_access = data.get('Internet_Access')
        if internet_access not in encoders['Internet_Access'].classes_:
            return jsonify({'success': False, 'error': f"Invalid Internet Access response: {internet_access}"}), 400

        # 12. Extracurricular Participation validation
        extracurricular = data.get('Extracurricular_Participation')
        if extracurricular not in encoders['Extracurricular_Participation'].classes_:
            return jsonify({'success': False, 'error': f"Invalid Extracurricular selection: {extracurricular}"}), 400

        # -------------------------------------------------------------
        # B. PREPROCESSING & VALUE ENCODING
        # -------------------------------------------------------------
        # Map textual inputs into encoded indices using LabelEncoders
        gender_encoded = encoders['Gender'].transform([gender])[0]
        city_encoded = encoders['City'].transform([city])[0]
        state_encoded = encoders['State'].transform([state])[0]
        internet_encoded = encoders['Internet_Access'].transform([internet_access])[0]
        extracurricular_encoded = encoders['Extracurricular_Participation'].transform([extracurricular])[0]

        # -------------------------------------------------------------
        # C. DATA FRAME CONSTRUCTION & PREDICTION
        # -------------------------------------------------------------
        # Build pandas dataframe matching the training features layout
        input_features = pd.DataFrame([[
            gender_encoded,
            age,
            city_encoded,
            state_encoded,
            attendance,
            study_hours,
            gpa,
            assignment_score,
            internal_marks,
            family_income,
            internet_encoded,
            extracurricular_encoded
        ]], columns=[
            'Gender', 'Age', 'City', 'State', 'Attendance_Percentage', 
            'Study_Hours_Per_Day', 'Previous_Semester_GPA', 'Assignment_Score', 
            'Internal_Marks', 'Family_Income', 'Internet_Access', 
            'Extracurricular_Participation'
        ])

        # Execute classification
        pred_encoded = model.predict(input_features)[0]
        
        # Decode the predicted class index back to class name (e.g. Excellent/Average)
        pred_label = encoders['Final_Performance'].inverse_transform([pred_encoded])[0]

        # Get confidence scores using probability predictions
        probs = model.predict_proba(input_features)[0]
        max_prob_idx = np.argmax(probs)
        confidence_percentage = float(probs[max_prob_idx])

        # Create detailed confidence breakdown for each class
        target_classes = encoders['Final_Performance'].classes_
        class_probabilities = {
            cls: f"{round(probs[i] * 100, 2)}%" 
            for i, cls in enumerate(target_classes)
        }

        # -------------------------------------------------------------
        # D. RETURN RESULTS
        # -------------------------------------------------------------
        return jsonify({
            'success': True,
            'prediction': pred_label,
            'confidence': f"{round(confidence_percentage * 100, 2)}%",
            'probabilities': class_probabilities
        })

    except Exception as e:
        # Catch unexpected errors to prevent server crash and return error feedback
        return jsonify({'success': False, 'error': f"Prediction error: {str(e)}"}), 500


# ---------------------------------------------------------------------
# MAIN SERVER INVOCATION
# ---------------------------------------------------------------------
if __name__ == '__main__':
    # Start the Flask web application in debug mode for development ease
    print("Starting Flask Web Application Dev Server...")
    app.run(host='127.0.0.1', port=5000, debug=True)
