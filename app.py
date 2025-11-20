from datetime import datetime
from flask import Flask, render_template, request, redirect, session, send_from_directory, url_for, jsonify
from flask_sqlalchemy import SQLAlchemy
import bcrypt
import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
import pickle
from functools import wraps
import os
from collections import defaultdict
import warnings
import datetime
import sqlite3
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64
from sqlalchemy.exc import SQLAlchemyError
from flask_migrate import Migrate

# Suppress warnings
warnings.filterwarnings("ignore", category=SyntaxWarning)

app = Flask(__name__)

# Database setup
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///database.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)
app.secret_key = os.urandom(24)  # Better secret key generation
migrate = Migrate(app, db)

l1 = ['Cough', 'Runny nose', 'Congestion', 'Mild fever', 'Throat irritation', 'Fever', 'Chills', 'Joint pain', 'Fatigue', 'Breathlessness', 'Loss of smell', 'Chronic cough', 'Blood in sputum', 'Weight loss', 'Night sweats', 'Phlegm', 'Chest pain', 'Shortness of breath', 'High fever', 'Red spots over body', 'Headache', 'Muscle pain', 'Abdominal pain', 'Toxic look (typhos)', 'Severe joint pain', 'Rash', 'Conjunctivitis', 'Sinus pressure', 'Persistent cough', 'Chest tightness', 'Wheezing', 'Sore throat', 'Swollen tonsils', 'Difficulty swallowing', 'Throat pain', 'Swollen lymph nodes', 'White patches in throat', 'Silver-like dusting', 'Skin peeling', 'Inflammatory nails', 'Itching', 'Red patches', 'Skin rash', 'Dryness', 'Irritation', 'Redness', 'Blisters', 'Red sores around nose', 'Yellow crust ooze', 'Swelling', 'Nodal skin eruptions', 'Peeling skin', 'Stiffness', 'Swelling in joints', 'Reduced mobility', 'Tenderness', 'Nausea', 'Dizziness', 'Visual disturbances', 'Sensitivity to light', 'Seizures', 'Altered sensorium', 'Unconsciousness', 'Confusion', 'Muscle spasms', 'Tremors', 'Muscle weakness', 'Loss of balance', 'Slow movement', 'Weakness of one body side', 'Blurred vision', 'Memory loss', 'Difficulty speaking', 'Mood swings', 'Disorientation', 'Lack of concentration', 'Irritability', 'Weight gain', 'Sadness', 'Palpitations', 'Cold hands', 'Excessive worrying', 'Restlessness', 'Hallucinations', 'Delusions', 'Disorganized speech', 'Social withdrawal', 'Lack of emotion', 'Mania', 'Difficulty sleeping', 'Poor concentration', 'Daytime sleepiness', 'Snoring', 'Interrupted breathing', 'Morning headaches', 'Restlessness', 'Fast heart rate', 'Sweating', 'Anxiety', 'Lethargy', 'Cold hands and feet', 'Depression', 'Increased thirst', 'Frequent urination', 'Blurred vision', 'Excessive hunger', 'Slow-healing wounds', 'Skin darkening', 'Low blood pressure', 'Moon face', 'Muscle weakness', 'High blood pressure', 'Passage of gases', 'Constipation/diarrhea', 'Bloating', 'Loss of appetite', 'Ulcers on tongue', 'Vomiting', 'Acidity', 'Bloody stool', 'Urgency to defecate', 'Yellowing of skin', 'Dark urine', 'Abdominal discomfort', 'Joint pain', 'Jaundice', 'Swelling of stomach', 'Fluid overload', 'Acute liver failure', 'Obesity', 'Pain in upper right abdomen', 'Burning micturition', 'Bladder discomfort', 'Foul-smelling urine', 'Painful urination', 'Blood in urine', 'Lower back pain', 'Puffy face', 'Swelling in legs', 'Rapid heartbeat', 'Weight gain', 'Leg cramps', 'Numbness', 'Cold legs', 'Color changes in skin', 'Tingling', 'Skin thickening', 'Raynaud’s phenomenon', 'Hypermobile joints', 'Fragile skin', 'Tall stature', 'Heart problems', 'Lens dislocation', 'Fragile bones', 'Frequent fractures', 'Short stature', 'Chronic muscle pain', 'Sleep problems', 'Memory issues', 'Brain fog', 'Bull’s eye rash', 'Scaly skin patches', 'Stiff back', 'Hip pain', 'Kidney inflammation', 'Blood in urine', 'High blood pressure', 'Lung and kidney damage', 'Coughing blood', 'Swollen lymph nodes', 'Lung granulomas', 'Skin lesions', 'Cold intolerance', 'Buffalo hump', 'Enlarged hands', 'Facial bones', 'Abnormal height growth', 'Vision problems', 'Bone pain', 'Kidney stones', 'Muscle cramps', 'Seizures', 'Fruity breath odor', 'Dehydration', 'High blood sugar in pregnancy', 'Irregular periods', 'Acne', 'Hair loss', 'Severe menstrual pain', 'Infertility', 'Pain during sex', 'Vaginal discharge', 'Pelvic pain', 'Irregular periods', 'Lump in testicle', 'Pain', 'Swelling', 'Urinary difficulty', 'Bone pain', 'Blood in urine', 'Facial redness', 'Visible blood vessels', 'Acne-like bumps', 'Eye irritation', 'Burning sensation', 'Pimples', 'Blackheads', 'Whiteheads', 'Oily skin', 'Scarring', 'Redness', 'Discharge', 'Tearing', 'Dryness', 'Sensitivity to light', 'Numbness', 'Tingling', 'Weakness in hands', 'Pain around outer elbow', 'Weak grip strength', 'Tenderness', 'Heel pain', 'Stiffness', 'Pain after rest', 'Difficulty walking', 'Bone fractures', 'Back pain', 'Loss of height', 'Stooped posture', 'Uncomfortable leg sensations', 'Urge to move legs', 'Worsened at rest', 'Sleep disturbances', 'Spinning sensation', 'Loss of balance', 'Ringing in ears', 'Hearing loss', 'Irritability', 'Radiating leg pain', 'Numbness', 'Tingling in legs', 'Weakness', 'Sudden joint pain', 'Swelling', 'Redness', 'Warmth', 'Limited range of motion', 'Pain near tendons', 'Worsened with movement', 'Rectal pain', 'Bleeding during bowel movements', 'Discomfort', 'Visible tear in anus', 'Pain near tailbone', 'Pus drainage', 'Pain', 'Redness', 'Infection', 'Itchy rash', 'Blisters', 'Dry or cracked skin', 'Small red bumps', 'Prickling sensation', 'Red, painful skin', 'Blisters', 'Peeling', 'Numbness', 'Tingling', 'Pale or waxy skin', 'Tissue damage', 'Vomiting', 'Sweating', 'Dark urine', 'Heavy sweating', 'Weakness', 'High body temperature', 'Loss of consciousness', 'Shivering', 'Slurred speech', 'Slow breathing', 'Loss of coordination', 'Stomach cramps']

class Checkup(db.Model):
    __tablename__ = 'checkup'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    disease_type = db.Column(db.String(50), nullable=False)
    prediction = db.Column(db.String(20), nullable=False)
    timestamp = db.Column(db.DateTime, default=db.func.current_timestamp())
    user = db.relationship('User', backref=db.backref('checkups', lazy=True))

# Add this in app.py with other models
class CalculatorResult(db.Model):
    __tablename__ = 'calculator_result'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    calculation_type = db.Column(db.String(50), nullable=False)  # BMI/DPF
    value = db.Column(db.Float)
    result = db.Column(db.String(100))
    timestamp = db.Column(db.DateTime, default=db.func.current_timestamp())
    user = db.relationship('User', backref=db.backref('calculations', lazy=True))

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(100), nullable=False)
    last_login = db.Column(db.DateTime)  # Add this line
    age = db.Column(db.Integer)
    gender = db.Column(db.String(10))
    location = db.Column(db.String(100))
    created_at = db.Column(db.DateTime, default=db.func.current_timestamp())

    def __init__(self, email, password, name):
        self.name = name
        self.email = email
        self.password = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    
    # Add this critical method
    def check_password(self, password):
        return bcrypt.checkpw(password.encode("utf-8"), self.password.encode("utf-8"))

class Feedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    rating = db.Column(db.Integer)
    comment = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=db.func.current_timestamp())

with app.app_context():
    db.create_all()

def generate_diabetes_stats():
    """Generate diabetes statistics visualizations"""
    try:
        # Load dataset
        df_diabetes = pd.read_csv('training dataset/diabetes_dataset.csv')
        
        # Create plots
        sns.set_style("whitegrid")
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # 1. Diabetes Outcome Distribution
        sns.countplot(x=df_diabetes["outcome"], palette="coolwarm", ax=axes[0, 0])
        axes[0, 0].set_title("Diabetes Outcome Distribution")
        axes[0, 0].set_xticklabels(["No Diabetes", "Diabetes"])
        
        # 2. Age Distribution
        sns.histplot(df_diabetes["age"], bins=10, kde=True, color="blue", ax=axes[0, 1])
        axes[0, 1].set_title("Age Distribution")
        
        # 3. Glucose Level Distribution
        sns.histplot(df_diabetes["glucose"], bins=10, kde=True, color="green", ax=axes[1, 0])
        axes[1, 0].set_title("Glucose Level Distribution")
        
        # 4. BMI Distribution
        sns.histplot(df_diabetes["bmi"], bins=10, kde=True, color="purple", ax=axes[1, 1])
        axes[1, 1].set_title("BMI Distribution")
        
        plt.tight_layout()
        
        # Save plot to a bytes buffer
        buffer = BytesIO()
        plt.savefig(buffer, format='png')
        plt.close()
        buffer.seek(0)
        
        # Encode as base64
        image_png = buffer.getvalue()
        buffer.close()
        return base64.b64encode(image_png).decode('utf-8')
        
    except Exception as e:
        print(f"Error generating diabetes stats: {str(e)}")
        return None

# Add this after creating the app instance
def datetimeformat(value, format='%d %b %Y'):
    if value is None:
        return ""
    return value.strftime(format)

app.jinja_env.filters['datetimeformat'] = datetimeformat

def log_prediction_to_history(disease, prediction, user_id=None):
    """Log predictions to a separate history table"""
    try:
        conn = sqlite3.connect('instance/database.db')
        cursor = conn.cursor()
        
        # Create table if not exists (using your existing SQLite connection)
        cursor.execute('''CREATE TABLE IF NOT EXISTS prediction_history (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            user_id INTEGER,
                            disease TEXT,
                            prediction INTEGER,
                            timestamp DATETIME,
                            FOREIGN KEY(user_id) REFERENCES user(id))''')
        
        # Insert prediction
        cursor.execute("""INSERT INTO prediction_history 
                          (user_id, disease, prediction, timestamp) 
                          VALUES (?, ?, ?, ?)""",
                      (user_id, disease, prediction, datetime.datetime.now()))
        
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Error logging prediction history: {str(e)}")
        return False

# Load and verify dataset
try:
    df = pd.read_csv(os.path.join("training dataset", "expanded_disease_data_10000.csv"))
    
    
    # Disease mapping (truncated for brevity - keep your original full mapping)
    disease_mapping = {
        'Common Cold': 0, 'Influenza (Flu)': 1, 'COVID-19': 2, 'Tuberculosis (TB)': 3, 'Pneumonia': 4,
    'Dengue': 5, 'Malaria': 6, 'Typhoid Fever': 7, 'Chikungunya': 8, 'Zika Virus': 9,
    'Sinusitis': 10, 'Bronchitis': 11, 'Asthma': 12, 'COPD': 13, 'Tonsillitis': 14,
    'Strep Throat': 15, 'Psoriasis': 16, 'Eczema': 17, 'Impetigo': 18, 'Fungal Infection': 19,
    'Rheumatoid Arthritis': 20, 'Lupus': 21, 'Gout': 22, 'Osteoarthritis': 23, 'Migraine': 24,
    'Cluster Headache': 25, 'Epilepsy': 26, 'Parkinson’s Disease': 27, 'Multiple Sclerosis (MS)': 28,
    'Alzheimer’s Disease': 29, 'Depression': 30, 'Anxiety Disorder': 31, 'Schizophrenia': 32,
    'Bipolar Disorder': 33, 'Insomnia': 34, 'Sleep Apnea': 35, 'Hyperthyroidism': 36,
    'Hypothyroidism': 37, 'Diabetes Type 1': 38, 'Diabetes Type 2': 39, 'Addison’s Disease': 40,
    'Cushing’s Syndrome': 41, 'Irritable Bowel Syndrome (IBS)': 42, 'Gastritis': 43,
    'Peptic Ulcer': 44, 'Celiac Disease': 45, 'Crohn’s Disease': 46, 'Ulcerative Colitis': 47,
    'Hepatitis A': 48, 'Hepatitis B': 49, 'Hepatitis C': 50, 'Cirrhosis': 51, 'Liver Failure': 52,
    'Fatty Liver Disease': 53, 'Urinary Tract Infection (UTI)': 54, 'Kidney Stones': 55,
    'Chronic Kidney Disease': 56, 'Bladder Infection': 57, 'Hypertension (High BP)': 58,
    'Heart Attack (Myocardial Infarction)': 59, 'Arrhythmia': 60, 'Congestive Heart Failure': 61,
    'Atherosclerosis': 62, 'Stroke': 63, 'Anemia': 64, 'Leukemia': 65, 'Lymphoma': 66,
    'Hemophilia': 67, 'Thrombocytopenia': 68, 'DVT (Deep Vein Thrombosis)': 69, 'Varicose Veins': 70,
    'HIV/AIDS': 71, 'Syphilis': 72, 'Gonorrhea': 73, 'Chlamydia': 74, 'HPV (Human Papillomavirus)': 75,
    'Herpes Simplex': 76, 'Chickenpox': 77, 'Shingles': 78, 'Measles': 79, 'Mumps': 80,
    'Rubella': 81, 'Tetanus': 82, 'Rabies': 83, 'Polio': 84, 'Whooping Cough (Pertussis)': 85,
    'Diphtheria': 86, 'Leptospirosis': 87, 'Anthrax': 88, 'Brucellosis': 89, 'Salmonella Poisoning': 90,
    'Listeriosis': 91, 'E. Coli Infection': 92, 'Botulism': 93, 'Cholera': 94, 'Plague': 95,
    'Ebola Virus': 96, 'Marburg Virus': 97, 'Hantavirus': 98, 'Yellow Fever': 99, 'Lassa Fever': 100,
    'Avian Flu (H5N1)': 101, 'Swine Flu (H1N1)': 102, 'Hand, Foot, and Mouth Disease': 103,
    'Scarlet Fever': 104, 'Typhus': 105, 'Rocky Mountain Spotted Fever': 106, 'Leishmaniasis': 107,
    'Filariasis': 108, 'Onchocerciasis (River Blindness)': 109, 'Trypanosomiasis (Sleeping Sickness)': 110,
    'Chagas Disease': 111, 'Tularemia': 112, 'Q Fever': 113, 'Cystic Fibrosis': 114, 'Amoebiasis': 115,
    'Giardiasis': 116, 'Tapeworm Infection': 117, 'Hookworm Infection': 118, 'Schistosomiasis': 119,
    'Trichomoniasis': 120, 'Toxoplasmosis': 121, 'Candidiasis': 122, 'Histoplasmosis': 123,
    'Blastomycosis': 124, 'Coccidioidomycosis (Valley Fever)': 125, 'Aspergillosis': 126,
    'Cryptococcosis': 127, 'Meningitis (Bacterial/Viral)': 128, 'Encephalitis': 129,
    'Brain Abscess': 130, 'Guillain-Barré Syndrome': 131, 'Bell’s Palsy': 132,
    'Spinal Cord Injury': 133, 'Multiple Myeloma': 134, 'Pancreatitis': 135, 'Gallstones': 136,
    'Gastroesophageal Reflux Disease (GERD)': 137, 'Hiatal Hernia': 138, 'Esophagitis': 139,
    'Barrett’s Esophagus': 140, 'Diverticulitis': 141, 'Appendicitis': 142, 'Peritonitis': 143,
    'Small Intestinal Bacterial Overgrowth (SIBO)': 144, 'Lactose Intolerance': 145,
    'Gluten Sensitivity': 146, 'Wilson’s Disease': 147, 'Hemochromatosis': 148,
    'Polycythemia Vera': 149, 'Myelodysplastic Syndrome': 150, 'Aplastic Anemia': 151,
    'Von Willebrand Disease': 152, 'Hemophilia A/B': 153, 'Sickle Cell Anemia': 154,
    'Thalassemia': 155, 'G6PD Deficiency': 156, 'Hypercholesterolemia': 157,
    'Aortic Aneurysm': 158, 'Pulmonary Embolism': 159, 'Deep Vein Thrombosis (DVT)': 160,
    'Peripheral Artery Disease (PAD)': 161, 'Raynaud’s Disease': 162,
    'Systemic Sclerosis (Scleroderma)': 163, 'Ehlers-Danlos Syndrome': 164, 'Marfan Syndrome': 165,
    'Osteogenesis Imperfecta': 166, 'Fibromyalgia': 167, 'Chronic Fatigue Syndrome (CFS/ME)': 168,
    'Lyme Disease': 169, 'Psoriatic Arthritis': 170, 'Ankylosing Spondylitis': 171,
    'Lupus Nephritis': 172, 'Goodpasture Syndrome': 173, 'Sarcoidosis': 174,
    'Hypopituitarism': 175, 'Cushing’s Disease': 176, 'Acromegaly': 177, 'Gigantism': 178,
    'Pheochromocytoma': 179, 'Hyperparathyroidism': 180, 'Hypoparathyroidism': 181,
    'Adrenal Insufficiency (Addison’s Disease)': 182, 'Hyperaldosteronism': 183,
    'Diabetic Ketoacidosis (DKA)': 184, 'Gestational Diabetes': 185, 'Metabolic Syndrome': 186,
    'Polycystic Ovary Syndrome (PCOS)': 187, 'Endometriosis': 188, 'Pelvic Inflammatory Disease (PID)': 189,
    'Ovarian Cysts': 190, 'Testicular Cancer': 191, 'Prostate Cancer': 192, 'Rosacea': 193,
    'Acne Vulgaris': 194, 'Conjunctivitis (Pink Eye)': 195, 'Dry Eye Syndrome': 196,
    'Carpal Tunnel Syndrome': 197, 'Tennis Elbow': 198, 'Plantar Fasciitis': 199,
    'Osteoporosis': 200, 'Restless Legs Syndrome': 201, 'Vertigo': 202, 'Tinnitus': 203,
    'Herniated Disc': 204, 'Sciatica': 205, 'Gouty Arthritis': 206, 'Bursitis': 207,
    'Tendinitis': 208, 'Hemorrhoids': 209, 'Anal Fissure': 210, 'Pilonidal Cyst': 211,
    'Ingrown Toenail': 212, 'Contact Dermatitis': 213, 'Heat Rash': 214, 'Sunburn': 215,
    'Frostbite': 216, 'Motion Sickness': 217, 'Altitude Sickness': 218, 'Dehydration': 219,
    'Heat Exhaustion': 220, 'Heat Stroke': 221, 'Hypothermia': 222, 'Food Poisoning': 223
    }
    
    # Verify and clean data
    # df.replace({"prognosis": disease_mapping}, inplace=True)
    df["prognosis"] = df["prognosis"].replace(disease_mapping)
    df.dropna(inplace=True)
    
    # Define symptoms list based on actual CSV columns (excluding prognosis)
    symptoms_list = [col for col in df.columns if col != "prognosis"]
    
    # Verify we have symptoms
    if not symptoms_list:
        raise ValueError("No symptoms found in dataset - check CSV format")
    
except Exception as e:
    print(f"Error loading dataset: {str(e)}")
    exit(1)

# Create and train the Naive Bayes model
try:
    X = df[symptoms_list]
    y = df["prognosis"]
    gnb = MultinomialNB()
    gnb.fit(X, y)
except Exception as e:
    print(f"Error training model: {str(e)}")
    exit(1)

class SymptomSelector:
    def __init__(self, df):
        self.df = df.copy()
        self.all_symptoms = [col for col in self.df.columns if col != "prognosis"]
        self.selected_symptoms = []
        self.symptom_relations = self._build_symptom_relations()
        self.current_stage = 0  # 0=basic, 1=page1, 2=page2, 3=page3, 4=final
        
    def _build_symptom_relations(self):
        relations = defaultdict(lambda: defaultdict(int))
        for _, row in self.df.iterrows():
            present_symptoms = [s for s in self.all_symptoms if row[s] == 1]
            for i in range(len(present_symptoms)):
                for j in range(i+1, len(present_symptoms)):
                    s1, s2 = present_symptoms[i], present_symptoms[j]
                    relations[s1][s2] += 1
                    relations[s2][s1] += 1
        return relations
    
    def get_suggestions(self):
        if self.current_stage == 0:  # Basic checkup - show ALL symptoms
            return self.all_symptoms
        else:  # Subsequent pages - show top 12 related to current selections
            scores = defaultdict(int)
            for selected in self.selected_symptoms:
                for related, count in self.symptom_relations[selected].items():
                    if related not in self.selected_symptoms:
                        scores[related] += count
            return [s[0] for s in sorted(scores.items(), key=lambda x: -x[1])[:12]]
    
    def add_symptom(self, symptom):
        if (symptom in self.all_symptoms and 
            symptom not in self.selected_symptoms and
            len(self.selected_symptoms) < 4):
            self.selected_symptoms.append(symptom)
            self.current_stage = min(self.current_stage + 1, 4)
            return True
        return False
    
    def get_state(self):
        return {
            'selected': self.selected_symptoms.copy(),
            'suggestions': self.get_suggestions(),
            'current_stage': self.current_stage,
            'completed': len(self.selected_symptoms) == 4,
            'max_stages': 4  
        }
    
# Custom decorator for login required
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "email" not in session:
            return redirect("/login")
        return f(*args, **kwargs)
    return decorated_function

# Routes
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if "email" in session:
        return redirect("/dashboard")
    
    if request.method == "POST":
        try:
            name = request.form["name"]
            email = request.form["email"]
            password = request.form["password"]

            if not all([name, email, password]):
                return render_template("register.html", error="All fields are required")

            if User.query.filter_by(email=email).first():
                return render_template("register.html", error="Email already registered")

            new_user = User(email=email, password=password, name=name)
            db.session.add(new_user)
            db.session.commit()
            return redirect("/login")
        except Exception as e:
            return render_template("register.html", error=f"Registration error: {str(e)}")

    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if "email" in session:
        return redirect("/dashboard")
    
    if request.method == "POST":
        try:
            email = request.form["email"]
            password = request.form["password"]
            user = User.query.filter_by(email=email).first()

            if not user or not user.check_password(password):
                return render_template("login.html", error="Invalid credentials")

            # Update last login time
            user.last_login = datetime.datetime.now()
            db.session.commit()

            session["email"] = user.email
            return redirect("/dashboard")
        except Exception as e:
            return render_template("login.html", error=f"Login error: {str(e)}")

    return render_template("login.html")

def get_analytics_data():
    """Generate data for dashboard analytics"""
    try:
        # Monthly Active Users
        monthly_users = User.query.filter(
            User.last_login >= datetime.datetime.now() - datetime.timedelta(days=30)
        ).count()

        # Checkup completion rate
        total_users = User.query.count()
        active_users = Checkup.query.distinct(Checkup.user_id).count()
        completion_rate = round((active_users / total_users) * 100) if total_users > 0 else 0

        # Chart data - last 7 days checkups
        dates = []
        counts = []
        for i in range(6, -1, -1):
            date = datetime.datetime.now() - datetime.timedelta(days=i)
            count = Checkup.query.filter(
                db.func.date(Checkup.timestamp) == date.date()
            ).count()
            dates.append(date.strftime("%b %d"))
            counts.append(count)

        return {
            'monthly_active_users': monthly_users,
            'checkup_completion_rate': completion_rate,
            'chart_labels': dates,
            'chart_data': counts
        }
    except Exception as e:
        print(f"Analytics error: {str(e)}")
        return None

def calculate_wow_growth():
    """Calculate week-over-week checkup growth percentage"""
    try:
        today = datetime.datetime.now()
        start_of_week = today - datetime.timedelta(days=today.weekday())
        
        # Current week checkups
        current_week = Checkup.query.filter(
            Checkup.timestamp >= start_of_week
        ).count()

        # Previous week checkups
        last_week_start = start_of_week - datetime.timedelta(weeks=1)
        last_week_end = start_of_week - datetime.timedelta(days=1)
        last_week = Checkup.query.filter(
            Checkup.timestamp.between(last_week_start, last_week_end)
        ).count()

        if last_week == 0:
            return current_week * 100  # Avoid division by zero
        return ((current_week - last_week) / last_week) * 100

    except Exception as e:
        print(f"WoW Growth Calculation Error: {str(e)}")
        return 0
        
@app.route("/dashboard")
@login_required
def dashboard():
    user = User.query.filter_by(email=session["email"]).first()
    
    # Existing stats
    total_users = User.query.count()
    total_checkups = Checkup.query.count()
    diabetes_cases = Checkup.query.filter_by(disease_type="Diabetes", prediction="Positive").count()
    user_checkups = Checkup.query.filter_by(user_id=user.id).order_by(Checkup.timestamp.desc()).limit(5).all()
    heart_cases = Checkup.query.filter_by(disease_type="Heart Disease", prediction="Positive").count()
    avg_checkups = total_checkups / total_users if total_users > 0 else 0
    wow_growth = calculate_wow_growth()  # Implement this function
    
    # Analytics data
    analytics = get_analytics_data()
    
    users = User.query.with_entities(User.age).all()
    age_counts = defaultdict(int)

    for age, in users:
        if age is not None:  # Handle NULL values
            decade = (age // 10) * 10
            age_counts[decade] += 1
            
    age_groups = sorted(age_counts.items())

    avg_rating_raw = db.session.query(
        db.func.avg(Feedback.rating)
    ).scalar()
    
    avg_rating = round(avg_rating_raw, 2) if avg_rating_raw is not None else 0.0

    # Top diseases
    top_diseases = db.session.query(
        Checkup.disease_type,
        db.func.count(Checkup.disease_type).label('count')
    ).group_by(Checkup.disease_type).order_by(db.desc('count')).limit(5).all()
    
    # Active sessions (simplified)
    active_sessions = User.query.filter(
        User.last_login >= datetime.datetime.now() - datetime.timedelta(minutes=30)
    ).count()

    return render_template("dashboard.html", 
                         user=user,
                         user_checkups=user_checkups,  # Add this
                         heart_cases=heart_cases,    
                         total_users=total_users,
                         total_checkups=total_checkups,
                         diabetes_cases=diabetes_cases,
                         monthly_active_users=analytics['monthly_active_users'],
                         checkup_completion_rate=analytics['checkup_completion_rate'],
                         chart_labels=analytics['chart_labels'],
                         chart_data=analytics['chart_data'],
                         top_diseases=top_diseases,
                         active_sessions=active_sessions,
                         avg_checkups=avg_checkups,
                         wow_growth=wow_growth,
                         age_groups=age_groups,
                         avg_rating=avg_rating)
    

@app.route("/api/live_activity")
def live_activity():
    checkups = Checkup.query.order_by(Checkup.timestamp.desc()).limit(10).all()
    return jsonify([{
        'user': c.user.name,
        'disease': c.disease_type,
        'time': c.timestamp.strftime('%H:%M')
    } for c in checkups])

# Feedback submission endpoint
@app.route("/api/feedback", methods=["POST"])
@login_required
def handle_feedback():
    try:
        # Get current user
        user = User.query.filter_by(email=session["email"]).first()
        if not user:
            return jsonify({"error": "User not found"}), 401

        # Validate input
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400
            
        rating = data.get("rating")
        comment = data.get("comment", "").strip()

        # Validate rating
        if not rating or not isinstance(rating, int) or rating < 1 or rating > 5:
            return jsonify({"error": "Invalid rating. Must be integer between 1-5"}), 400

        # Validate comment length
        if len(comment) > 500:
            return jsonify({"error": "Comment too long (max 500 characters)"}), 400

        # Create feedback entry
        new_feedback = Feedback(
            user_id=user.id,
            rating=rating,
            comment=comment,
            timestamp=datetime.datetime.now()
        )

        db.session.add(new_feedback)
        db.session.commit()

        return jsonify({
            "message": "Feedback submitted successfully",
            "id": new_feedback.id,
            "timestamp": new_feedback.timestamp.isoformat()
        }), 201

    except SQLAlchemyError as e:
        db.session.rollback()
        return jsonify({"error": "Database error: " + str(e)}), 500
    except Exception as e:
        return jsonify({"error": "Server error: " + str(e)}), 500

# Add this endpoint to get feedback stats
@app.route("/api/feedback/stats")
@login_required
def get_feedback_stats():
    try:
        # Calculate average rating
        avg_rating = db.session.query(
            db.func.round(db.func.avg(Feedback.rating), 2)
        ).scalar() or 0

        # Get rating distribution
        distribution = db.session.query(
            Feedback.rating,
            db.func.count(Feedback.id)
        ).group_by(Feedback.rating).all()

        return jsonify({
            "average_rating": float(avg_rating) if avg_rating else 0,
            "distribution": dict(distribution),
            "total_submissions": db.session.query(Feedback).count()
        })

    except SQLAlchemyError as e:
        return jsonify({"error": "Database error: " + str(e)}), 500

@app.route("/submit_feedback", methods=["POST"])
@login_required
def submit_feedback():
    user = User.query.filter_by(email=session["email"]).first()
    feedback = Feedback(
        user_id=user.id,
        rating=request.form.get("rating"),
        comment=request.form.get("comment")
    )
    db.session.add(feedback)
    db.session.commit()
    return redirect("/dashboard")

@app.route("/basic_checkup", methods=["GET", "POST"])
@login_required
def basic_checkup():
    if 'symptom_selector' not in session:  # Changed to match symptom_page
        session['symptom_selector'] = SymptomSelector(df).get_state()
    
    if request.method == "POST":
        selector = SymptomSelector(df)
        selector.selected_symptoms = session['symptom_selector']['selected']
        selector.current_stage = session['symptom_selector']['current_stage']
        
        if request.form.get("action") == "add_symptom":
            symptom = request.form.get("symptom")
            if selector.add_symptom(symptom):
                session['symptom_selector'] = selector.get_state()
                if selector.current_stage > 0:
                    return redirect(f"/symptom_page/{selector.current_stage}")
        
        elif request.form.get("action") == "reset":
            session.pop('symptom_selector', None)
    
    return render_template("basic_checkup.html", 
                         state=session['symptom_selector'])  # Changed to match

@app.route("/symptom_page/<int:page>", methods=["GET", "POST"])
@login_required
def symptom_page(page):
    if 'symptom_selector' not in session or page < 1 or page > 3:
        return redirect(url_for('basic_checkup'))
    
    selector = SymptomSelector(df)
    selector.selected_symptoms = session['symptom_selector']['selected']
    selector.current_stage = page  # Set current stage to the page number
    
    if request.method == "POST":
        if request.form.get("action") == "add_symptom":
            symptom = request.form.get("symptom")
            if selector.add_symptom(symptom):
                session['symptom_selector'] = selector.get_state()
                if len(selector.selected_symptoms) < 4:
                    return redirect(url_for('symptom_page', page=page+1))
                else:
                    return redirect(url_for('predict'))
        
        elif request.form.get("action") == "back":
            return redirect(url_for('symptom_page', page=max(1, page-1)))
    
    return render_template(f"symptom_page_{page}.html",
                         page=page,
                         state=selector.get_state())

@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    if "symptom_selector" not in session:
        return redirect(url_for("basic_checkup"))
    
    selected = session["symptom_selector"]["selected"]
    if len(selected) < 4:
        return redirect(url_for("basic_checkup"))
    
    try:
        l2 = [0] * len(symptoms_list)
        for k in range(len(symptoms_list)):
            for z in selected:
                if z == symptoms_list[k]:
                    l2[k] = 1

        predicted = gnb.predict([l2])[0]
        disease_prediction = next((k for k, v in disease_mapping.items() if v == predicted), "Unknown Disease")
        
        # Get current user
        user = User.query.filter_by(email=session["email"]).first()
        
        # 1. Keep your original checkup saving (unchanged)
        checkup = Checkup(
            user_id=user.id,
            disease_type=disease_prediction,
            prediction="Positive"
        )
        
        
        # 2. Add the new logging (parallel system)
        log_prediction_to_history(
            disease=disease_prediction,
            prediction=1,  # 1 for positive
            user_id=user.id
        )

        recent_predictions = Checkup.query.filter(
            Checkup.user_id == user.id,
            Checkup.disease_type != 'Diabetes',
            Checkup.disease_type != 'Heart Disease'
        ).order_by(Checkup.timestamp.desc()).limit(7).all()
        
        db.session.add(checkup)
        db.session.commit()

        session.pop("symptom_selector", None)
        return render_template("result.html", 
                            prediction=disease_prediction,
                            selected_symptoms=selected,
                            recent_predictions = Checkup.query.filter(
                                Checkup.user_id == user.id,
                                Checkup.disease_type != 'Diabetes',
                                Checkup.disease_type != 'Heart Disease'
                            ).order_by(Checkup.timestamp.desc()).limit(7).all())
    
    except Exception as e:
        return render_template("result.html", 
                            prediction=f"Prediction error: {str(e)}",
                            selected_symptoms=selected)

# @app.route("/prediction_history")
# @login_required
# def prediction_history():
#     user = User.query.filter_by(email=session["email"]).first()
    
#     conn = sqlite3.connect('instance/database.db')
#     cursor = conn.cursor()
#     cursor.execute("""SELECT disease, prediction, timestamp 
#                       FROM prediction_history 
#                       WHERE user_id = ? 
#                       ORDER BY timestamp DESC""", (user.id,))
#     history = cursor.fetchall()
#     conn.close()
    
#     return render_template("prediction_history.html", 
#                          user=user,
#                          history=history)

#Diabetes Page
@app.route("/diabetes_diagnosis")
@login_required
def diabetes():
    if session["email"]:
        user = User.query.filter_by(email=session["email"]).first()
        prediction=predict()
        return render_template("diabetes_diagnosis.html",user=user, prediction=prediction , options=l1)
    return redirect("/login")

@app.route("/diabetes_result", methods=["POST"])
@login_required
def diabetes_result():
    if request.method == "POST":
        try:
            user = User.query.filter_by(email=session["email"]).first()
            if not user:
                raise ValueError("User not found")

            # Collect and convert form data with error handling
            form_data = {
                'age': int(request.form['age']),
                'glucose': float(request.form['glucose']),
                'bmi': float(request.form['bmi']),
                'gender': int(request.form['gender']),
                'frequent_urination': int(request.form.get('frequent_urination', 0)),
                'weight_loss': int(request.form.get('weight_loss', 0)),
                'blurred_vision': int(request.form.get('blurred_vision', 0)),
                'slow_healing': int(request.form.get('slow_healing', 0))
            }

            # Create numpy array using form_data values
            data = np.array([[
                form_data['frequent_urination'],
                form_data['weight_loss'],
                form_data['blurred_vision'],
                form_data['slow_healing'],
                form_data['gender'],
                form_data['age'],
                form_data['glucose'],
                form_data['bmi']
            ]])

            # Load model components
            with open(os.path.join("static", "diabetes_scaler.pkl"), "rb") as file:
                scaler = pickle.load(file)
            with open(os.path.join("static", "diabetes_model.pkl"), "rb") as file:
                model = pickle.load(file)

            # Process data
            data_scaled = scaler.transform(data)
            prediction = model.predict(data_scaled)
            prediction_result = "Positive" if prediction[0] == 1 else "Negative"

            # Save checkup
            checkup = Checkup(
                user_id=user.id,
                disease_type="Diabetes",
                prediction=prediction_result
            )
            

            recent_diabetes = Checkup.query.filter_by(
                user_id=user.id, disease_type="Diabetes"
            ).order_by(Checkup.timestamp.desc()).limit(5).all()

            db.session.add(checkup)
            db.session.commit()

            return render_template("diabetes_result.html",
                                 form_data=form_data,
                                 prediction=prediction_result,
                                 user=user,
                                 recent_diabetes=Checkup.query.filter_by(
                                 user_id=user.id, 
                                 disease_type="Diabetes"
                                 ).order_by(Checkup.timestamp.desc()).limit(5).all())

        except KeyError as e:
            return f"Missing form field: {e}", 400
        except ValueError as e:
            return f"Invalid input: {e}", 400
        except Exception as e:
            return f"An error occurred: {str(e)}", 500

@app.route("/heart_diagnosis", methods=["GET", "POST"])
def heart_diagnosis():
    user = User.query.filter_by(email=session["email"]).first()
    if request.method == "GET":
        # Render the form for GET requests
        return render_template("heart_diagnosis.html")
    
    elif request.method == "POST":
        # Process the form data for POST requests
        try:
            # Retrieve form data
            age = float(request.form["age"])
            gender = int(request.form["gender"])
            chest_pain = int(request.form["chest_pain"])
            family_history = int(request.form["family_history"])
            shortness_of_breath = int(request.form["shortness_of_breath"])
            diabetes = int(request.form["diabetes"])
            high_blood_pressure = int(request.form["high_blood_pressure"])
            smoking = int(request.form["smoking"])
            
            # Prepare data for prediction as a DataFrame with feature names
            input_data = pd.DataFrame([[age, gender, chest_pain, family_history, shortness_of_breath, diabetes, high_blood_pressure, smoking]],
                                     columns=["age", "gender", "chest_pain", "family_history", "shortness_of_breath", "diabetes", "high_blood_pressure", "smoking"])
            
            # Load the scaler and model
            with open("static/heart_scaler.pkl", "rb") as file:
                heart_scaler = pickle.load(file)
            with open("static/heart_model.pkl", "rb") as file:
                model = pickle.load(file)
            
            # Scale the input data
            input_data_scaled = heart_scaler.transform(input_data)
            
            # Make prediction
            prediction = model.predict(input_data_scaled)
            
            recent_heart = Checkup.query.filter_by(
                user_id=user.id, disease_type="Heart Disease"
            ).order_by(Checkup.timestamp.desc()).limit(5).all()
            
            # Prepare the result message
            result_message = "According to the given details, "
            if prediction[0] == 0:
                result_message += "the person does not have Heart Disease."
            else:
                result_message += "chances of having Heart Disease are high. Please consult a doctor."
            
            # Save checkup (add this block)
            user = User.query.filter_by(email=session["email"]).first()
            checkup = Checkup(
                user_id=user.id,
                disease_type="Heart Disease",
                prediction="Positive" if prediction[0] == 1 else "Negative"
            )
            db.session.add(checkup)
            db.session.commit()
            
            # Debugging statements
            print("Input Data Scaled:", input_data_scaled)
            print("Prediction:", prediction)
            print("Result Message:", result_message)
            
            # Render the result template with the prediction
            return render_template("heart_result.html", result_message=result_message,
                                   user=user,
                                    recent_heart=Checkup.query.filter_by(
                                        user_id=user.id,
                                        disease_type="Heart Disease"
                                    ).order_by(Checkup.timestamp.desc()).limit(5).all())
        
        except Exception as e:
            # Handle errors (e.g., invalid input)
            return f"An error occurred: {str(e)}"
        

@app.route("/calculator")
@login_required
def calculator():
    user = User.query.filter_by(email=session["email"]).first()
    return render_template("calculator.html",
                        recent_bmi=CalculatorResult.query.filter_by(
                            user_id=user.id, 
                            calculation_type='BMI'
                        ).order_by(CalculatorResult.timestamp.desc()).limit(5).all(),
                        recent_dpf=CalculatorResult.query.filter_by(
                            user_id=user.id, 
                            calculation_type='DPF'
                        ).order_by(CalculatorResult.timestamp.desc()).limit(5).all())
    
# BMI Calculation & Category identifier

@app.route("/bmi", methods=["POST", "GET"])
@login_required
def bmi_calculator():
    user = User.query.filter_by(email=session["email"]).first()  # Add this line

    if request.method == "POST":
        height = float(request.form["height"])
        weight = float(request.form["weight"])

       
        bmi = round(weight / ((height / 100) ** 2),4)
        if bmi < 18.5:
            category_bmi = "Underweight"
        elif bmi >= 18.5 and bmi < 25:  
            category_bmi = "Healthy"
        elif bmi >= 25 and bmi < 30:
            category_bmi = "Overweight"
        else: 
            category_bmi = "Obese"
    
        calc_entry = CalculatorResult(
            user_id=user.id,
            calculation_type='BMI',
            value=bmi,
            result=category_bmi
        )
        db.session.add(calc_entry)
        db.session.commit()

        return render_template("calculator.html", bmi=bmi,category_bmi=category_bmi)

    return render_template("calculator.html")


#Diabetes Pedigree Function Calculator

@app.route("/calculate_dpf", methods=["POST", "GET"])
@login_required
def calculate_dpf():
    user = User.query.filter_by(email=session["email"]).first()  # Add this line

    if request.method == "POST":
        parent_diabetes = request.form.get("parent_diabetes")
        sibling_diabetes = request.form.get("sibling_diabetes")
        age_onset_relative = int(request.form.get("age_onset_relative"))
        num_relatives_with_diabetes = int(request.form.get("num_relatives_with_diabetes"))

        if parent_diabetes == "Yes":
            parent_score = 0.2
        else:
            parent_score = 0.0

        if sibling_diabetes == "Yes": 
            sibling_score = 0.3
        else:
            sibling_score = 0.0
    
        relative_score = 0.5 * (min(age_onset_relative, 40) / 40)

        num_relatives_score = 0.3 * (num_relatives_with_diabetes / 15)

        dpf_score = round(parent_score + sibling_score + relative_score + num_relatives_score, 2)
    
        calc_entry = CalculatorResult(
            user_id=user.id,
            calculation_type='DPF',
            value=dpf_score,
            result=f"Diabetes Risk Score"
        )
        db.session.add(calc_entry)
        db.session.commit()

        return render_template("calculator.html", dpf_score=dpf_score)
    
    return render_template("calculator.html")

@app.route("/api/stats")
@login_required
def get_realtime_stats():
    return jsonify({
        "total_checkups": Checkup.query.count(),
        "active_sessions": User.query.filter(
            User.last_login >= datetime.datetime.now() - datetime.timedelta(minutes=30)
        ).count(),
        "current_hour_checkups": Checkup.query.filter(
            Checkup.timestamp >= datetime.datetime.now() - datetime.timedelta(hours=1)
        ).count()
    })

@app.route("/api/disease_distribution")
@login_required
def disease_distribution():
    top_diseases = db.session.query(
        Checkup.disease_type,
        db.func.count(Checkup.disease_type).label('count')
    ).group_by(Checkup.disease_type).order_by(db.desc('count')).limit(5).all()
    
    return jsonify([{
        'disease': disease,
        'count': count
    } for disease, count in top_diseases])

# Custom 404 error handler
@app.errorhandler(404)
def not_found_error(error):
    return render_template("404.html"), 404

#Log out page
@app.route("/logout")
def logout():
    session.pop("email",None)
    return redirect("/")

with app.app_context():
    db.create_all()

if __name__ == "__main__":
    app.run(debug=True)

