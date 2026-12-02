from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from ultralytics import YOLO
import cv2
import os
import time
import numpy as np
import base64
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

app = Flask(__name__, 
            template_folder='ui/templates',
            static_folder='ui/static')

# === APP / DB CONFIGURATION ===
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'change-me-please')
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL', 'sqlite:///users.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# === CONFIGURATION ===
MODEL_PATH = 'models/best.pt'  # Path to your YOLO model
CONFIDENCE_THRESHOLD = 0.25

# === CLASSES (modify for your dataset) ===
CLASS_NAMES = ['cavity', 'normal']  # index 0 = cavity, index 1 = normal


# === DATABASE MODELS ===
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    first_name = db.Column(db.String(100), nullable=False)
    last_name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    phone_number = db.Column(db.String(50), nullable=True)
    password_hash = db.Column(db.String(255), nullable=False)
    security_question = db.Column(db.String(255), nullable=False)
    security_answer_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def verify_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

    def verify_security_answer(self, answer: str) -> bool:
        return check_password_hash(self.security_answer_hash, answer.strip())


class ScanResult(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    patient_name = db.Column(db.String(255), nullable=False)
    image_path = db.Column(db.String(255), nullable=False)
    prediction_result = db.Column(db.String(50), nullable=False)
    confidence_score = db.Column(db.Float, nullable=False, default=0.0)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    user = db.relationship('User', backref=db.backref('scan_results', lazy=True))


class Patient(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    first_name = db.Column(db.String(100), nullable=False)
    last_name = db.Column(db.String(100), nullable=False)
    phone_number = db.Column(db.String(50), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    user = db.relationship('User', backref=db.backref('patients', lazy=True))


# Ensure tables exist
with app.app_context():
    db.create_all()


def get_current_user():
    user_id = session.get('user_id')
    if not user_id:
        return None
    return User.query.get(user_id)


@app.context_processor
def inject_user():
    return {'current_user': get_current_user()}


def login_required(view_func):
    @wraps(view_func)
    def wrapper(*args, **kwargs):
        if not get_current_user():
            return redirect(url_for('login'))
        return view_func(*args, **kwargs)
    return wrapper


def login_required_json(view_func):
    @wraps(view_func)
    def wrapper(*args, **kwargs):
        if not get_current_user():
            return jsonify({'error': 'Authentication required'}), 401
        return view_func(*args, **kwargs)
    return wrapper

# === Load YOLO model ===
try:
    model = YOLO(MODEL_PATH)
    print(f" Model loaded from {MODEL_PATH}")
except Exception as e:
    print(f" Error loading model: {e}")
    model = None


def predict_with_yolo(image_data_or_path, conf_threshold=0.25):
    """
    Run YOLO prediction and return annotated image + detection data
    """
    if model is None:
        raise Exception("Model not loaded")

    # If image_data_or_path is a path (e.g., temporary file for YOLO)
    if isinstance(image_data_or_path, str) and os.path.exists(image_data_or_path):
        img_bgr = cv2.imread(image_data_or_path)
    else: # Assume it's in-memory data if not a valid path
        nparr = np.frombuffer(image_data_or_path, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_bgr is None:
        raise Exception("Could not load image")

    original_size = (img_bgr.shape[1], img_bgr.shape[0])

    # YOLO prediction
    start_time = time.time()
    # Pass image directly to model.predict if it supports in-memory, otherwise save temporarily
    # For Ultralytics YOLO, it's often easiest to pass a path for prediction
    temp_predict_path = "temp_for_yolo.jpg" # Temporary file for YOLO processing
    cv2.imwrite(temp_predict_path, img_bgr)
    results = model.predict(source=temp_predict_path, conf=conf_threshold, verbose=False)
    os.remove(temp_predict_path) # Clean up immediately
    inference_time = (time.time() - start_time) * 1000

    annotated_img = img_bgr.copy()
    detections = []

    if results[0].boxes is not None:
        for idx, box in enumerate(results[0].boxes, start=1):
            cls_id = int(box.cls)
            confidence = float(box.conf)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            class_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"

            # Cavity = red, Normal = green
            color = (0, 0, 255) if cls_id == 0 else (0, 255, 0)  # 0=cavity (red), 1=normal (green)

            # Draw rectangle
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)

            # Draw object number
            cv2.putText(annotated_img, str(idx), (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Probabilities array: [cavity_prob, normal_prob]
            probs = [0.0, 0.0]
            if cls_id == 0:  # cavity
                probs[0] = confidence
            elif cls_id == 1:  # normal
                probs[1] = confidence

            detections.append({
                'object_id': idx,
                'class_id': cls_id,
                'class_name': class_name,
                'confidence': confidence,
                'bbox': [x1, y1, x2, y2],
                'probabilities': probs
            })

    return annotated_img, detections, inference_time, original_size


def save_predictions_to_file(detections, original_image_size, filename):
    """Annotation saving is disabled as requested"""
    return None


def save_annotated_image(img_bgr, filename):
    """Image saving is disabled as requested"""
    return None


@app.route('/', methods=['GET'])
def login_root():
    # If already authenticated, go straight to the dashboard
    if get_current_user():
        return redirect(url_for('dashboard'))
    return render_template('login.html')


@app.route('/dashboard', methods=['GET'])
@login_required
def dashboard():
    user = get_current_user()
    patients = Patient.query.filter_by(user_id=user.id).order_by(Patient.created_at.desc()).all()
    return render_template('index.html', patients=patients)


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'GET' and get_current_user():
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        first_name = request.form.get('first_name', '').strip()
        last_name = request.form.get('last_name', '').strip()
        email = request.form.get('email', '').strip().lower()
        phone_number = request.form.get('phone_number', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        security_question = request.form.get('security_question', '').strip()
        security_answer = request.form.get('security_answer', '').strip()

        if not all([first_name, last_name, email, password, confirm_password, security_question, security_answer]):
            flash('All fields except phone are required.', 'danger')
            return render_template('signup.html')

        if password != confirm_password:
            flash('Passwords do not match.', 'danger')
            return render_template('signup.html')

        existing_user = User.query.filter_by(email=email).first()
        if existing_user:
            flash('An account with that email already exists.', 'danger')
            return render_template('signup.html')

        user = User(
            first_name=first_name,
            last_name=last_name,
            email=email,
            phone_number=phone_number,
            password_hash=generate_password_hash(password),
            security_question=security_question,
            security_answer_hash=generate_password_hash(security_answer)
        )

        db.session.add(user)
        db.session.commit()
        session['user_id'] = user.id
        flash('Signup successful. You are now logged in.', 'success')
        return redirect(url_for('dashboard'))

    return render_template('signup.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'GET' and get_current_user():
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        user = User.query.filter_by(email=email).first()
        if user and user.verify_password(password):
            session['user_id'] = user.id
            flash('Login successful.', 'success')
            return redirect(url_for('dashboard'))

        flash('Invalid email or password.', 'danger')
        return render_template('login.html')

    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully.', 'info')
    return redirect(url_for('login'))


@app.route('/forgot-password', methods=['GET'])
def forgot_password():
    return render_template('forgot_password.html')


@app.route('/api/security-question', methods=['POST'])
def api_security_question():
    payload = request.get_json() or request.form
    email = (payload.get('email') or '').strip().lower()
    if not email:
        return jsonify({'error': 'Email is required.'}), 400

    user = User.query.filter_by(email=email).first()
    if not user:
        return jsonify({'error': 'Account not found.'}), 404

    return jsonify({'security_question': user.security_question})


@app.route('/api/reset-password', methods=['POST'])
def api_reset_password():
    payload = request.get_json() or request.form
    email = (payload.get('email') or '').strip().lower()
    security_answer = (payload.get('security_answer') or '').strip()
    new_password = payload.get('new_password') or ''
    confirm_password = payload.get('confirm_password') or ''

    if not all([email, security_answer, new_password, confirm_password]):
        return jsonify({'error': 'All fields are required.'}), 400

    if new_password != confirm_password:
        return jsonify({'error': 'Passwords do not match.'}), 400

    user = User.query.filter_by(email=email).first()
    if not user:
        return jsonify({'error': 'Account not found.'}), 404

    if not user.verify_security_answer(security_answer):
        return jsonify({'error': 'Security answer is incorrect.'}), 403

    user.password_hash = generate_password_hash(new_password)
    db.session.commit()
    return jsonify({'message': 'Password updated successfully.'}), 200


@app.route('/history', methods=['GET'])
@login_required
def history():
    user = get_current_user()
    scans = ScanResult.query.filter_by(user_id=user.id).order_by(ScanResult.created_at.desc()).all()
    return render_template('history.html', scans=scans)


@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    user = get_current_user()
    patients = Patient.query.filter_by(user_id=user.id).order_by(Patient.created_at.desc()).all()

    if request.method == 'POST':
        first_name = request.form.get('first_name', '').strip()
        last_name = request.form.get('last_name', '').strip()
        phone_number = request.form.get('phone_number', '').strip()

        if not all([first_name, last_name]):
            flash('First name and last name are required.', 'danger')
            return render_template('profile.html', user=user, patients=patients)

        user.first_name = first_name
        user.last_name = last_name
        user.phone_number = phone_number

        db.session.commit()
        flash('Profile updated successfully.', 'success')
        return redirect(url_for('profile'))

    return render_template('profile.html', user=user, patients=patients)


@app.route('/patients', methods=['POST'])
@login_required
def add_patient():
    user = get_current_user()
    first_name = request.form.get('patient_first_name', '').strip()
    last_name = request.form.get('patient_last_name', '').strip()
    phone_number = request.form.get('patient_phone_number', '').strip()

    if not all([first_name, last_name]):
        flash('Patient first and last name are required.', 'danger')
        return redirect(url_for('profile'))

    patient = Patient(
        user_id=user.id,
        first_name=first_name,
        last_name=last_name,
        phone_number=phone_number
    )
    db.session.add(patient)
    db.session.commit()
    flash('Patient added successfully.', 'success')
    return redirect(url_for('profile'))


@app.route('/patients/<int:patient_id>', methods=['POST'])
@login_required
def update_patient(patient_id):
    user = get_current_user()
    patient = Patient.query.filter_by(id=patient_id, user_id=user.id).first()
    if not patient:
        flash('Patient not found.', 'danger')
        return redirect(url_for('profile'))

    first_name = request.form.get('patient_first_name', '').strip()
    last_name = request.form.get('patient_last_name', '').strip()
    phone_number = request.form.get('patient_phone_number', '').strip()

    if not all([first_name, last_name]):
        flash('Patient first and last name are required.', 'danger')
        return redirect(url_for('profile'))

    patient.first_name = first_name
    patient.last_name = last_name
    patient.phone_number = phone_number
    db.session.commit()
    flash('Patient updated successfully.', 'success')
    return redirect(url_for('profile'))


@app.route('/patients/<int:patient_id>/delete', methods=['POST'])
@login_required
def delete_patient(patient_id):
    user = get_current_user()
    patient = Patient.query.filter_by(id=patient_id, user_id=user.id).first()
    if not patient:
        flash('Patient not found.', 'danger')
        return redirect(url_for('profile'))

    db.session.delete(patient)
    db.session.commit()
    flash('Patient deleted successfully.', 'success')
    return redirect(url_for('profile'))


@app.route('/api/history/<int:scan_id>', methods=['DELETE'])
@login_required_json
def delete_history(scan_id):
    user = get_current_user()
    scan = ScanResult.query.filter_by(id=scan_id, user_id=user.id).first()
    if not scan:
        return jsonify({'error': 'Not found'}), 404

    # remove file if exists
    file_path = os.path.join(app.static_folder, scan.image_path.replace('/', os.sep))
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError:
            pass

    db.session.delete(scan)
    db.session.commit()
    return jsonify({'message': 'Deleted'})


@app.route('/api/predict', methods=['POST'])
@login_required_json
def api_predict():
    print("Received prediction request")
    if 'image' not in request.files:
        print("No image in request files")
        return jsonify({'error': 'No image provided'}), 400

    image_file = request.files['image']
    if image_file.filename == '':
        print("Empty filename")
        return jsonify({'error': 'No image selected'}), 400

    try:
        print(f"Processing image: {image_file.filename}")
        user = get_current_user()
        original_filename = os.path.splitext(image_file.filename)[0]
        # Default to the logged-in user's name when no patient name is provided
        patient_name_form = request.form.get('patient_name', '').strip()
        patient_name = patient_name_form or f"{user.first_name} {user.last_name}"
        
        # Read image data directly into memory
        image_data = image_file.read()

        conf_threshold = float(request.form.get('confidence', CONFIDENCE_THRESHOLD))
        print(f"Confidence threshold: {conf_threshold}")

        # Pass in-memory image data to prediction function
        annotated_img, detections, inference_time, original_size = predict_with_yolo(image_data, conf_threshold)
        print(f"Prediction completed: {len(detections)} detections")
        
        # Convert annotated image to base64 for frontend display
        _, buffer = cv2.imencode('.jpg', annotated_img)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        # Determine summary result for history
        if detections:
            top_det = max(detections, key=lambda d: d['confidence'])
            prediction_result = 'Cavity' if top_det['class_id'] == 0 else 'Normal'
            confidence_score = float(top_det['confidence'])
        else:
            prediction_result = 'No Findings'
            confidence_score = 0.0

        # Persist scan result with annotated thumbnail
        uploads_dir = os.path.join(app.static_folder, 'uploads')
        os.makedirs(uploads_dir, exist_ok=True)
        filename_safe = f"{int(time.time()*1000)}_{user.id}_{original_filename}.jpg"
        save_path = os.path.join(uploads_dir, filename_safe)
        cv2.imwrite(save_path, annotated_img)
        # store a web-friendly path (forward slashes) for static serving
        image_rel_path = f"uploads/{filename_safe}"

        scan = ScanResult(
            user_id=user.id,
            patient_name=patient_name,
            image_path=image_rel_path,
            prediction_result=prediction_result,
            confidence_score=confidence_score
        )
        db.session.add(scan)
        db.session.commit()

        return jsonify({
            'detections': detections,
            'inference_time_ms': round(inference_time, 2),
            'num_detections': len(detections),
            'confidence_threshold': conf_threshold,
            'annotated_image': img_base64  # Send Base64 image
        })

    except Exception as e:
        import traceback
        traceback.print_exc() # Print full traceback for debugging
        return jsonify({'error': str(e)}), 500


@app.route('/api/classes', methods=['GET'])
@login_required_json
def get_classes():
    return jsonify({
        'classes': CLASS_NAMES,
        'num_classes': len(CLASS_NAMES)
    })


if __name__ == '__main__':
    if model is None:
        print(" Warning: Model not loaded.")
    app.run(debug=True, host='0.0.0.0', port=5000)