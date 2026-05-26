from flask import Flask, render_template, request, send_file, redirect, url_for, session, flash
import os
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import pickle
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import random
import string
import csv

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['REPORT_FOLDER'] = 'reports'
app.config['USERS_FILE'] = 'users.csv'
app.secret_key = 'your_secret_key_here'  # Change this to a secure random key in production

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['REPORT_FOLDER'], exist_ok=True)

HISTORY_FILE = 'analysis_history.csv'
MODEL_FILE = 'dna_risk_model.pkl'

# Initialize users file if it doesn't exist
if not os.path.exists(app.config['USERS_FILE']):
    with open(app.config['USERS_FILE'], 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['username', 'password', 'name', 'email'])
        # Add a default user
        writer.writerow(['admin', 'password123', 'Admin User', 'admin@example.com'])

# Initialize history
if not os.path.exists(HISTORY_FILE):
    pd.DataFrame(columns=['Filename','A','T','G','C','Mutation Count','Risk Score','Prediction','Date']).to_csv(HISTORY_FILE, index=False)

# ML Model: Train or load
if not os.path.exists(MODEL_FILE):
    np.random.seed(42)
    X_train = np.random.randint(0, 1000, (100, 4))
    y_train = []
    for row in X_train:
        mut = row[0]+row[1]
        if mut > 1200:
            y_train.append(2)
        elif mut > 800:
            y_train.append(1)
        else:
            y_train.append(0)
    y_train = np.array(y_train)

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(clf, f)
else:
    with open(MODEL_FILE, 'rb') as f:
        clf = pickle.load(f)

# Health tips
def get_health_tips(risk_level):
    if risk_level == "High Risk":
        return [
            "Consult a genetic counselor for detailed guidance.",
            "Maintain a balanced diet rich in antioxidants.",
            "Avoid smoking and excessive alcohol.",
            "Regular medical check-ups and screening tests recommended.",
            "Engage in stress-reducing activities like meditation or yoga."
        ]
    elif risk_level == "Moderate Risk":
        return [
            "Monitor your health regularly.",
            "Maintain a healthy lifestyle with exercise and diet.",
            "Reduce exposure to environmental toxins.",
            "Consider genetic counseling if concerned.",
            "Stay hydrated and avoid processed foods."
        ]
    else:
        return [
            "Continue a healthy lifestyle.",
            "Maintain regular exercise and diet.",
            "Stay aware of family medical history.",
            "Routine check-ups are sufficient.",
            "Include preventive health screenings annually."
        ]

# DNA Analysis
def analyze_dna(file_path):
    counts = {'A':0, 'T':0, 'G':0, 'C':0}
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip().upper()
            counts['A'] += line.count('A')
            counts['T'] += line.count('T')
            counts['G'] += line.count('G')
            counts['C'] += line.count('C')

    mutation_count = counts['A'] + counts['T']

    # ML Prediction
    features = np.array([[counts['A'], counts['T'], counts['G'], counts['C']]])
    pred_class = clf.predict(features)[0]
    risk_mapping = {0: "Low Risk", 1: "Moderate Risk", 2: "High Risk"}
    risk_score = int(pred_class * 50 + 20)
    prediction = risk_mapping[pred_class]

    tips = get_health_tips(prediction)

    result = {**counts, "mutation_count": mutation_count, "risk_score": risk_score, "prediction": prediction, "tips": tips}

    # Save history
    df = pd.read_csv(HISTORY_FILE)
    df = pd.concat([df, pd.DataFrame([{
        'Filename': os.path.basename(file_path),
        **counts,
        'Mutation Count': mutation_count,
        'Risk Score': risk_score,
        'Prediction': prediction,
        'Date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }])], ignore_index=True)
    df.to_csv(HISTORY_FILE, index=False)

    # Generate chart with random colors
    colors = ["#"+''.join(random.choices('0123456789ABCDEF', k=6)) for _ in range(4)]
    plt.figure(figsize=(4,3))
    plt.bar(counts.keys(), counts.values(), color=colors)
    plt.title('Nucleotide Count')
    random_suffix = ''.join(random.choices(string.ascii_letters + string.digits, k=6))
    chart_path = os.path.join(app.config['REPORT_FOLDER'], f'chart_{random_suffix}.png')
    plt.savefig(chart_path)
    plt.close()
    result['chart'] = chart_path

    # Generate PDF report
    pdf_path = os.path.join(app.config['REPORT_FOLDER'], f'report_{random_suffix}.pdf')
    c = canvas.Canvas(pdf_path, pagesize=letter)
    width, height = letter
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height-50, f"DNA Analysis Report - {os.path.basename(file_path)}")
    c.setFont("Helvetica", 12)
    c.drawString(50, height-80, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    c.drawString(50, height-110, f"Mutation Count (A+T): {mutation_count}")
    c.drawString(50, height-130, f"Health Risk Score: {risk_score}%")
    c.drawString(50, height-150, f"Prediction: {prediction}")
    c.drawString(50, height-180, "Nucleotide Counts:")
    y = height-200
    for k,v in counts.items():
        c.drawString(70, y, f"{k}: {v}")
        y -= 20
    c.drawString(50, y, "Prevention Tips:")
    y -= 20
    for tip in tips:
        c.drawString(70, y, f"- {tip}")
        y -= 20
    c.drawImage(chart_path, 50, y-150, width=300, height=150)
    c.save()
    result['report'] = pdf_path

    return result

# User management functions
def get_users():
    users = {}
    with open(app.config['USERS_FILE'], 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            users[row['username']] = {
                'password': row['password'],
                'name': row['name'],
                'email': row['email']
            }
    return users

def save_user(username, password, name, email):
    with open(app.config['USERS_FILE'], 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([username, password, name, email])

# Login required decorator
def login_required(f):
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            return redirect(url_for('login', next=request.url))
        return f(*args, **kwargs)
    decorated_function.__name__ = f.__name__
    return decorated_function

# Flask Routes
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        name = request.form['name']
        email = request.form['email']
        
        # Basic validation
        if not username or not password or not name or not email:
            return render_template('register.html', error='All fields are required')
        
        if password != confirm_password:
            return render_template('register.html', error='Passwords do not match')
        
        users = get_users()
        if username in users:
            return render_template('register.html', error='Username already exists')
        
        # Save the new user
        save_user(username, password, name, email)
        
        flash('Registration successful! Please log in.')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        users = get_users()
        if username in users and users[username]['password'] == password:
            session['username'] = username
            session['name'] = users[username]['name']
            next_page = request.args.get('next')
            return redirect(next_page or url_for('index'))
        else:
            return render_template('login.html', error='Invalid credentials')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    session.pop('name', None)
    flash('You have been logged out.')
    return redirect(url_for('login'))

@app.route('/')
@login_required
def index():
    return render_template('index.html', name=session.get('name'))

@app.route('/analyze', methods=['POST'])
@login_required
def analyze():
    if 'dna_file' not in request.files:
        return "No file part"
    file = request.files['dna_file']
    if file.filename == '':
        return "No selected file"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)
    analysis_result = analyze_dna(filepath)
    return render_template('result.html', result=analysis_result)

@app.route('/download/<path:filename>')
@login_required
def download_file(filename):
    return send_file(filename, as_attachment=True)

@app.route('/history')
@login_required
def history():
    df = pd.read_csv(HISTORY_FILE)
    return render_template('history.html', tables=[df.to_html(classes='data', index=False)], titles=df.columns.values)

@app.route('/learning')
@login_required
def learning():
    return render_template('learning.html')

if __name__=="__main__":
    app.run(debug=True)