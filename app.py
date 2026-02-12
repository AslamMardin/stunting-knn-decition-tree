from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.utils import secure_filename
import os
from model_trainer import StuntingClassifier
import pandas as pd
import ast

app = Flask(__name__)
app.secret_key = 'stunting_classification_secret_key_2024'
app.config['UPLOAD_FOLDER'] = 'data/'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'csv'}

# Initialize classifier
classifier = StuntingClassifier()

# Default credentials
ADMIN_USERNAME = 'fitria'
ADMIN_PASSWORD = 'fitria123'

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    """Redirect to login if not logged in"""
    if 'logged_in' not in session:
        return redirect(url_for('login'))
    return redirect(url_for('dashboard'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login page"""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session['logged_in'] = True
            session['username'] = username
            flash('Login berhasil!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Username atau password salah!', 'danger')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    """Logout user"""
    session.clear()
    flash('Anda telah logout.', 'info')
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    """Dashboard page"""
    if 'logged_in' not in session:
        return redirect(url_for('login'))
    
    # Check if model is trained
    model_status = 'Terlatih' if classifier.is_trained else 'Belum Terlatih'
    
    # Get dataset info if exists
    dataset_path = os.path.join(app.config['UPLOAD_FOLDER'], 'dataset_stunting.csv')
    dataset_info = None
    
    if os.path.exists(dataset_path):
        try:
            df = pd.read_csv(dataset_path)
            dataset_info = {
                'total_data': len(df),
                'stunting': len(df[df['Status Stunting'] == 'Stunting']),
                'tidak_stunting': len(df[df['Status Stunting'] == 'Tidak Stunting'])
            }
        except:
            dataset_info = None
    
    return render_template('dashboard.html', 
                         model_status=model_status,
                         dataset_info=dataset_info)

@app.route('/dataset')
def dataset():
    """Dataset page"""
    if 'logged_in' not in session:
        return redirect(url_for('login'))

    dataset_path = os.path.join(app.config['UPLOAD_FOLDER'], 'dataset_stunting.csv')

    if not os.path.exists(dataset_path):
        flash('Dataset belum tersedia. Silakan upload terlebih dahulu.', 'warning')
        return redirect(url_for('dashboard'))

    try:
        df = pd.read_csv(dataset_path)
        data = df.to_dict(orient='records')
        columns = df.columns.tolist()
    except Exception as e:
        flash(f'Error membaca dataset: {str(e)}', 'danger')
        return redirect(url_for('dashboard'))

    return render_template('dataset.html',
                           data=data,
                           columns=columns,
                           total=len(data))


@app.route('/upload', methods=['GET', 'POST'])
def upload():
    """Upload dataset page"""
    if 'logged_in' not in session:
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        # Check if file is present
        if 'file' not in request.files:
            flash('Tidak ada file yang dipilih!', 'danger')
            return redirect(request.url)
        
        file = request.files['file']
        
        # Check if file is selected
        if file.filename == '':
            flash('Tidak ada file yang dipilih!', 'danger')
            return redirect(request.url)
        
        # Check if file is allowed
        if file and allowed_file(file.filename):
            filename = 'dataset_stunting.csv'
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            # Save file
            file.save(filepath)
            
            # Train models
            result = classifier.train_models(filepath)
            
            if result['status'] == 'success':
                # Save models
                classifier.save_models('models/')
                
                flash(f"Dataset berhasil diupload dan model berhasil dilatih! "
                      f"Akurasi KNN: {result['knn_accuracy']}%, "
                      f"Akurasi Decision Tree: {result['dt_accuracy']}%", 'success')
            else:
                flash(f"Error saat training model: {result['message']}", 'danger')
            
            return redirect(url_for('dashboard'))
        else:
            flash('Format file tidak valid! Hanya file CSV yang diperbolehkan.', 'danger')
    
    return render_template('upload.html')

from datetime import datetime

HISTORY_FILE = "history.txt"

def save_history(username, nama, jenis_kelamin, umur, tinggi, berat, hasil):
    waktu = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    data = f"{waktu}|{username}|{nama}|{jenis_kelamin}|{umur}|{tinggi}|{berat}|{hasil}\n"
    
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(data)


@app.route('/classify', methods=['GET', 'POST'])
def classify():
    """Classification page"""
    if 'logged_in' not in session:
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        # Get form data
        input_data = {
            'nama': request.form.get('nama'),
            'jenis_kelamin': request.form.get('jenis_kelamin'),
            'umur': request.form.get('umur'),
            'tinggi': request.form.get('tinggi'),
            'berat': request.form.get('berat')
        }
        
        
        # Validate input
        if not all(input_data.values()):
            flash('Semua field harus diisi!', 'danger')
            return redirect(request.url)
        
        # Predict
        result = classifier.predict(input_data)
        save_history(
            session.get("username"),
            input_data['nama'],
            input_data['jenis_kelamin'],
            input_data['umur'],
            input_data['tinggi'],
            input_data['berat'],
            result
        )
        
        if result['status'] == 'success':
            return render_template('result.html', result=result)
        else:
            flash(result['message'], 'danger')
            return redirect(request.url)
    
    return render_template('classify.html')





@app.route("/history")
def history():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    data_history = []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            for line in f.readlines():
                parts = line.strip().split("|")

                if len(parts) < 8:
                    continue  # skip jika format rusak

                waktu = parts[0]
                user = parts[1]
                nama = parts[2]
                jenis_kelamin = parts[3]
                umur = parts[4]
                tinggi = parts[5]
                berat = parts[6]

                # Ubah string dictionary jadi dictionary asli
                hasil_dict = ast.literal_eval(parts[7])

                data_history.append({
                    "waktu": waktu,
                    "user": user,
                    "nama": nama,
                    "jenis_kelamin": jenis_kelamin,
                    "umur": umur,
                    "tinggi": tinggi,
                    "berat": berat,
                    "status_stunting": hasil_dict.get("status_stunting"),
                    "tingkat_keparahan": hasil_dict.get("tingkat_keparahan")
                })

    except FileNotFoundError:
        pass

    return render_template("history.html", history=data_history)

@app.route('/api/status')
def api_status():
    """API endpoint for model status"""
    return jsonify({
        'model_trained': classifier.is_trained,
        'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    })

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs('models/', exist_ok=True)
    
    # Try to load existing models
    if classifier.load_models('models/'):
        print("Models loaded successfully!")
    else:
        # Train with default dataset if exists
        default_dataset = os.path.join(app.config['UPLOAD_FOLDER'], 'dataset_stunting.csv')
        if os.path.exists(default_dataset):
            print("Training models with default dataset...")
            result = classifier.train_models(default_dataset)
            if result['status'] == 'success':
                classifier.save_models('models/')
                print(f"Models trained successfully! KNN Accuracy: {result['knn_accuracy']}%")
            else:
                print(f"Error training models: {result['message']}")
    
    # Run app
    app.run(debug=True, host='0.0.0.0', port=5000)