from flask import Flask, render_template, request, jsonify, flash, url_for,redirect,session
import pickle
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.preprocessing import LabelEncoder
import os
from werkzeug.utils import secure_filename
import mysql.connector
from werkzeug.security import generate_password_hash
from werkzeug.security import check_password_hash
from db import get_db_connection  # your db connection function

app = Flask(__name__)
app.secret_key = 'my_super_secret_key_1234'

# Load the saved CatBoost model
try:
    with open('model/best_catboost_model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
except FileNotFoundError:
    print("Error: 'model/best_catboost_model.pkl' not found. Ensure the model file exists.")
    model = None
except Exception as e:
    print(f"Error loading the model: {e}")
    model = None

def safe_float_conversion(value):
    """
    Safely attempts to convert a string to a float.
    Handles range strings by taking the average.
    Returns None if conversion is still not possible.
    """
    try:
        return float(value)
    except ValueError:
        if '-' in value:
            try:
                low, high = map(float, value.split('-'))
                return (low + high) / 2
            except ValueError:
                return None
        else:
            return None

def preprocess(df):
    """
    Preprocesses the input DataFrame by applying label encoding to categorical features
    and creating new engineered features.
    """
    categorical_features = ['Gender', 'University', 'Department', 'Academic_Year']
    label_encoders = {}
    for column in categorical_features:
        if column in df.columns:
            le = LabelEncoder()
            # It's crucial to fit the encoder on the training data and save it
            # for consistent encoding during prediction. For this example, we'll
            # fit on the current data, but this is NOT recommended for production.
            df[column] = le.fit_transform(df[column])
            label_encoders[column] = le
        elif column == 'Gender':
            # Handle potential errors if 'Gender' is missing
            df['Gender'] = 0 # Or some default encoding

    # Feature Engineering (following the order in the training data)
    if all(col in df.columns for col in ['Upset_Academic', 'No_Control_Academic', 'Anger_LowGrades']):
        df['Academic_Stress'] = df['Upset_Academic'] + df['No_Control_Academic'] + df['Anger_LowGrades']
    else:
        df['Academic_Stress'] = 0

    if 'Current_CGPA' in df.columns and 'Academic_Stress' in df.columns:
        df['CGPA_Stress_Interaction'] = df['Current_CGPA'] * df['Academic_Stress']
    else:
        df['CGPA_Stress_Interaction'] = 0

    if all(col in df.columns for col in ['Appetite_Issue', 'Sleep_Issue', 'Nervous_Anxiety']):
        df['Stress_Behavior'] = df['Appetite_Issue'] + df['Sleep_Issue'] + df['Nervous_Anxiety']
    else:
        df['Stress_Behavior'] = 0

    if 'Gender' in df.columns and 'Stress_Behavior' in df.columns:
        df['Gender_Stress_Interaction'] = df['Gender'] * df['Stress_Behavior']
    else:
        df['Gender_Stress_Interaction'] = 0

    # Ensure the output DataFrame has the features in the correct order
    feature_order = [
        'Gender', 'University', 'Department', 'Academic_Year', 'Current_CGPA',
        'Upset_Academic', 'No_Control_Academic', 'Nervous_Stress_Academic', 'Cope_Academic',
        'Confident_Academic', 'Academic_Going_Well', 'Irritation_Control', 'Top_Performance', 'Anger_LowGrades',
        'Overwhelmed_Difficulties', 'Worry_Academic', 'Relax_Trouble', 'Irritated_Academic', 'Excessive_Worry',
        'Restless_Academic', 'Afraid_Academic', 'Low_Interest', 'Depressed', 'Sleep_Issue', 'Low_Energy',
        'Appetite_Issue', 'Low_SelfEsteem', 'Concentration_Issue', 'Motor_Change', 'Suicidal_Thoughts',
        'Academic_Stress', 'CGPA_Stress_Interaction', 'Stress_Behavior', 'Gender_Stress_Interaction'
    ]
    df = df.reindex(columns=feature_order, fill_value=0) # Fill missing with 0

    return df
def categorize_stress(score):
    if score < 4:
        return "Low Stress"
    elif 4 <= score <= 7:
        return "Medium Stress"
    else:
        return "High Stress"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST', 'GET'])
def predict():
    if 'user' not in session:
        flash('Fadlan marka hore soo gal', 'warning')
        return redirect(url_for('login'))
    if request.method == 'POST':
        if model is None:
            return render_template('error.html', message="Model not loaded. Cannot make predictions.")

        # Extract values from form, handling potential missing keys
        gender = request.form.get('Gender')
        university = request.form.get('University')
        department = request.form.get('Department')
        academic_year = request.form.get('Academic_Year')
        current_cgpa_str = request.form.get('Current_CGPA')
        upset_academic_str = request.form.get('Upset_Academic')
        no_control_str = request.form.get('No_Control_Academic')
        nervous_stress_academic_str = request.form.get('Nervous_Stress_Academic')
        cope_academic_str = request.form.get('Cope_Academic')
        confident_academic_str = request.form.get('Confident_Academic')
        academic_going_well_str = request.form.get('Academic_Going_Well')
        irritation_control_str = request.form.get('Irritation_Control')
        top_perf_str = request.form.get('Top_Performance')
        anger_lowgrades_str = request.form.get('Anger_LowGrades')
        overwhelmed_difficulties_str = request.form.get('Overwhelmed_Difficulties')
        worry_academic_str = request.form.get('Worry_Academic')
        relax_trouble_str = request.form.get('Relax_Trouble')
        irritated_academic_str = request.form.get('Irritated_Academic')
        excessive_worry_str = request.form.get('Excessive_Worry')
        restless_academic_str = request.form.get('Restless_Academic')
        afraid_academic_str = request.form.get('Afraid_Academic')
        low_interest_str = request.form.get('Low_Interest')
        depressed_str = request.form.get('Depressed')
        sleep_issue_str = request.form.get('Sleep_Issue')
        low_energy_str = request.form.get('Low_Energy')
        appetite_issue_str = request.form.get('Appetite_Issue')
        low_selfesteem_str = request.form.get('Low_SelfEsteem')
        concentration_issue_str = request.form.get('Concentration_Issue')
        motor_change_str = request.form.get('Motor_Change')
        suicidal_thoughts_str = request.form.get('Suicidal_Thoughts')

        # Safe float conversion for CGPA
        current_cgpa = safe_float_conversion(current_cgpa_str)
        if current_cgpa is None:
            return render_template('index.html', error="Invalid format for Current CGPA")

        # Convert other numerical inputs to integers, handling missing or invalid values
        try:
            upset_academic = int(upset_academic_str) if upset_academic_str else 0
            no_control_academic = int(no_control_str) if no_control_str else 0
            nervous_stress_academic = int(nervous_stress_academic_str) if nervous_stress_academic_str else 0
            cope_academic = int(cope_academic_str) if cope_academic_str else 0
            confident_academic = int(confident_academic_str) if confident_academic_str else 0
            academic_going_well = int(academic_going_well_str) if academic_going_well_str else 0
            irritation_control = int(irritation_control_str) if irritation_control_str else 0
            top_performance = int(top_perf_str) if top_perf_str else 0
            anger_lowgrades = int(anger_lowgrades_str) if anger_lowgrades_str else 0
            overwhelmed_difficulties = int(overwhelmed_difficulties_str) if overwhelmed_difficulties_str else 0
            worry_academic = int(worry_academic_str) if worry_academic_str else 0
            relax_trouble = int(relax_trouble_str) if relax_trouble_str else 0
            irritated_academic = int(irritated_academic_str) if irritated_academic_str else 0
            excessive_worry = int(excessive_worry_str) if excessive_worry_str else 0
            restless_academic = int(restless_academic_str) if restless_academic_str else 0
            afraid_academic = int(afraid_academic_str) if afraid_academic_str else 0
            low_interest = int(low_interest_str) if low_interest_str else 0
            depressed = int(depressed_str) if depressed_str else 0
            sleep_issue = int(sleep_issue_str) if sleep_issue_str else 0
            low_energy = int(low_energy_str) if low_energy_str else 0
            appetite_issue = int(appetite_issue_str) if appetite_issue_str else 0
            low_selfesteem = int(low_selfesteem_str) if low_selfesteem_str else 0
            concentration_issue = int(concentration_issue_str) if concentration_issue_str else 0
            motor_change = int(motor_change_str) if motor_change_str else 0
            suicidal_thoughts = int(suicidal_thoughts_str) if suicidal_thoughts_str else 0
        except ValueError:
            return render_template('index.html', error="Invalid format for numerical inputs")

         # Create input for the model with the correct feature order
        input_data = pd.DataFrame([[
            gender, university, department, academic_year, current_cgpa,
            upset_academic, no_control_academic, nervous_stress_academic, cope_academic,
            confident_academic, academic_going_well, irritation_control, top_performance, anger_lowgrades,
            overwhelmed_difficulties, worry_academic, relax_trouble, irritated_academic, excessive_worry,
            restless_academic, afraid_academic, low_interest, depressed, sleep_issue, low_energy,
            appetite_issue, low_selfesteem, concentration_issue, motor_change, suicidal_thoughts
        ]], columns=[
            'Gender', 'University', 'Department', 'Academic_Year', 'Current_CGPA',
            'Upset_Academic', 'No_Control_Academic', 'Nervous_Stress_Academic', 'Cope_Academic',
            'Confident_Academic', 'Academic_Going_Well', 'Irritation_Control', 'Top_Performance', 'Anger_LowGrades',
            'Overwhelmed_Difficulties', 'Worry_Academic', 'Relax_Trouble', 'Irritated_Academic', 'Excessive_Worry',
            'Restless_Academic', 'Afraid_Academic', 'Low_Interest', 'Depressed', 'Sleep_Issue', 'Low_Energy',
            'Appetite_Issue', 'Low_SelfEsteem', 'Concentration_Issue', 'Motor_Change', 'Suicidal_Thoughts'
        ])

        # Apply preprocessing (including feature engineering and ensuring correct order)
        try:
            processed_data = preprocess(input_data.copy())

            # Make prediction
            if model is not None:
                prediction = model.predict(processed_data)[0]
                rounded_prediction = round(prediction, 2)
                category = categorize_stress(rounded_prediction)
                return render_template('result.html', prediction=rounded_prediction, category=category)
            else:
                return render_template('error.html', message="Model not loaded. Cannot make predictions.")

        except Exception as e:
            print(f"Error during preprocessing or prediction: {e}")
            return render_template('error.html', message=f"Error during prediction: {e}")

    return render_template('predict.html') # Handle GET request for /predict

# Configure upload folder and allowed extensions
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'csv'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the saved CatBoost model
model = None
try:
    with open('model/best_catboost_model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
except FileNotFoundError:
    print("Error: 'model/best_catboost_model.pkl' not found. Ensure the model file exists.")
except Exception as e:
    print(f"Error loading the model: {e}")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def safe_float_conversion(value):
    """
    Safely attempts to convert a string to a float.
    Handles range strings by taking the average.
    Returns None if conversion is still not possible.
    """
    try:
        return float(value)
    except ValueError:
        if '-' in value:
            try:
                low, high = map(float, value.split('-'))
                return (low + high) / 2
            except ValueError:
                return None
        else:
            return None

def preprocess_dataframe(df):
    """Preprocesses the input DataFrame for prediction."""
    categorical_features = ['Gender', 'University', 'Department', 'Academic_Year']
    numerical_features = [
        'Current_CGPA', 'Upset_Academic', 'No_Control_Academic',
        'Nervous_Stress_Academic', 'Cope_Academic', 'Confident_Academic',
        'Academic_Going_Well', 'Irritation_Control', 'Top_Performance',
        'Anger_LowGrades', 'Overwhelmed_Difficulties', 'Worry_Academic',
        'Relax_Trouble', 'Irritated_Academic', 'Excessive_Worry',
        'Restless_Academic', 'Afraid_Academic', 'Low_Interest', 'Depressed',
        'Sleep_Issue', 'Low_Energy', 'Appetite_Issue', 'Low_SelfEsteem',
        'Concentration_Issue', 'Motor_Change', 'Suicidal_Thoughts'
    ]
    feature_order = [
        'Gender', 'University', 'Department', 'Academic_Year', 'Current_CGPA',
        'Upset_Academic', 'No_Control_Academic', 'Nervous_Stress_Academic', 'Cope_Academic',
        'Confident_Academic', 'Academic_Going_Well', 'Irritation_Control', 'Top_Performance', 'Anger_LowGrades',
        'Overwhelmed_Difficulties', 'Worry_Academic', 'Relax_Trouble', 'Irritated_Academic', 'Excessive_Worry',
        'Restless_Academic', 'Afraid_Academic', 'Low_Interest', 'Depressed', 'Sleep_Issue', 'Low_Energy',
        'Appetite_Issue', 'Low_SelfEsteem', 'Concentration_Issue', 'Motor_Change', 'Suicidal_Thoughts',
        'Academic_Stress', 'CGPA_Stress_Interaction', 'Stress_Behavior', 'Gender_Stress_Interaction'
    ]

    encoded_data = {}
    for column in categorical_features:
        if column in df.columns:
            unique_values = df[column].unique()
            mapping = {val: i for i, val in enumerate(unique_values)}
            encoded_data[column] = df[column].map(mapping).astype('float64')
        else:
            encoded_data[column] = pd.Series([0.0] * len(df), dtype='float64')

    numerical_data = {}
    for column in numerical_features:
        if column in df.columns:
            numerical_data[column] = df[column].apply(safe_float_conversion).astype('float64')
        else:
            numerical_data[column] = pd.Series([0.0] * len(df), dtype='float64')

    processed_df = pd.DataFrame({**encoded_data, **numerical_data})

    if all(col in processed_df.columns for col in ['Upset_Academic', 'No_Control_Academic', 'Anger_LowGrades']):
        processed_df['Academic_Stress'] = processed_df['Upset_Academic'] + processed_df['No_Control_Academic'] + processed_df['Anger_LowGrades']
    else:
        processed_df['Academic_Stress'] = 0.0

    if 'Current_CGPA' in processed_df.columns and 'Academic_Stress' in processed_df.columns:
        processed_df['CGPA_Stress_Interaction'] = processed_df['Current_CGPA'] * processed_df['Academic_Stress']
    else:
        processed_df['CGPA_Stress_Interaction'] = 0.0

    if all(col in processed_df.columns for col in ['Appetite_Issue', 'Sleep_Issue', 'Nervous_Anxiety']):
        processed_df['Stress_Behavior'] = processed_df['Appetite_Issue'] + processed_df['Sleep_Issue'] + processed_df['Nervous_Anxiety']
    else:
        processed_df['Stress_Behavior'] = 0.0

    if 'Gender' in processed_df.columns and 'Stress_Behavior' in processed_df.columns:
        processed_df['Gender_Stress_Interaction'] = processed_df['Gender'] * processed_df['Stress_Behavior']
    else:
        processed_df['Gender_Stress_Interaction'] = 0.0

    processed_df = processed_df.reindex(columns=feature_order, fill_value=0)
    return processed_df

def predict_from_dataframe(df):
    """Makes predictions on a preprocessed DataFrame."""
    if model is None:
        return "Error: Model not loaded."
    try:
        predictions = model.predict(df)
        return predictions.tolist()
    except Exception as e:
        return f"Error during prediction: {e}"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload_form')
def upload_form():
    return render_template('upload_form.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'user' not in session:
        flash('Fadlan marka hore soo gal', 'warning')
        return redirect(url_for('login'))
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        try:
            df = pd.read_csv(filepath)
            processed_df = preprocess_dataframe(df.copy())
            predictions = predict_from_dataframe(processed_df)
            rounded_predictions = [round(p, 2) for p in predictions]
            
            # Categorize stress level
            stress_levels = [categorize_stress(score) for score in rounded_predictions]
            
            # Combine results into rows
            results = [{'score': score, 'level': level} for score, level in zip(rounded_predictions, stress_levels)]

            os.remove(filepath)
            return render_template('fileUploadResult.html', results=results)
        except Exception as e:
            os.remove(filepath)
            return jsonify({'error': f'Error processing CSV file: {e}'})
    return jsonify({'error': 'Invalid file type. Only CSV files are allowed.'})

@app.route('/fileUploadResult')
def file_upload_result():
    pass


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)  # 👈 Tani muhiim
        cursor.execute("SELECT * FROM users WHERE username=%s", (username,))
        user = cursor.fetchone()

        if user and check_password_hash(user['password'], password):
            session['user'] = user['username']  # session la dhigo
            flash('Login successful!', 'success')
            return redirect(url_for('index'))  # ama page kasta
        else:
            flash('Invalid username or password', 'danger')
        cursor.close()
        conn.close()

    return render_template('login.html')


@app.route('/contact')
def contact():
    return render_template('contact.html')
@app.route('/LogOut')
def LogOut():
    session.clear()  # Wax walba oo session ah wuu tirtirayaa (logout)
    flash('You have been logged out.', 'info')  # Optional: fariin digniin ah
    return render_template('LogOut.html')


@app.route('/docs')
def docs():
    return render_template('docs.html')

@app.route('/about')
def about():
    return render_template('about.html')
@app.route('/SignUp', methods=['GET', 'POST'])
def SignUp():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        User_Role = request.form['User_Role']

        # Password hashing
        hashed_password = generate_password_hash(password)

        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("INSERT INTO users (username, email, password,role) VALUES (%s, %s, %s,%s)",
                           (username, email, hashed_password,User_Role))
            conn.commit()
            flash('Signup successful! You can now log in.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            conn.rollback()
            flash('Signup failed: ' + str(e), 'danger')
        finally:
            cursor.close()
            conn.close()

    return render_template('SignUp.html')

def error(message="An unexpected error occurred."):
    return render_template('error.html', message=message)

if __name__ == '__main__':
    app.run(debug=True)