from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.utils import secure_filename
import os
from model_trainer import StuntingClassifier
import pandas as pd
import ast

from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import io
import base64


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
            df['Status Stunting'] = df['Status Stunting'].astype(str)
            df['Tingkat Keparahan'] = df['Tingkat Keparahan'].fillna('Normal').astype(str)
            
            normal_count = len(df[df['Status Stunting'].isin(['Normal', 'Tidak Stunting'])])
            ringan_count = len(df[df['Tingkat Keparahan'].str.contains('Ringan', case=False)])
            sedang_count = len(df[df['Tingkat Keparahan'].str.contains('Sedang', case=False)])
            berat_count = len(df[df['Tingkat Keparahan'].str.contains('Berat', case=False)])
            
            # Fallback if status is stunting but severity is unspecified
            stunting_total = len(df[df['Status Stunting'] == 'Stunting'])
            known_severity = ringan_count + sedang_count + berat_count
            if known_severity < stunting_total:
                ringan_count += (stunting_total - known_severity)
            
            dataset_info = {
                'total_data': len(df),
                'normal': normal_count,
                'ringan': ringan_count,
                'sedang': sedang_count,
                'berat': berat_count
            }
        except Exception:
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
            # Tambahkan referensi normal (rata-rata tinggi/berat) berdasarkan umur dari dataset
            normal_ref = None
            dataset_path = os.path.join(app.config['UPLOAD_FOLDER'], 'dataset_stunting.csv')
            try:
                if os.path.exists(dataset_path):
                    df_ref = pd.read_csv(dataset_path)
                    # Pastikan kolom umur, tinggi, berat numeric
                    df_ref['Umur (Bulan)'] = pd.to_numeric(df_ref['Umur (Bulan)'], errors='coerce')
                    df_ref['Tinggi Badan (cm)'] = pd.to_numeric(df_ref['Tinggi Badan (cm)'], errors='coerce')
                    df_ref['Berat Badan (kg)'] = pd.to_numeric(df_ref['Berat Badan (kg)'], errors='coerce')
                    
                    umur_val = float(result.get('umur', 0))
                    jk_val = result.get('jenis_kelamin')
                    
                    # Ambil data normal untuk jenis kelamin yang sama
                    df_norm = df_ref[
                        (df_ref['Status Stunting'].isin(['Normal', 'Tidak Stunting'])) & 
                        (df_ref['Jenis Kelamin'] == jk_val) & 
                        (df_ref['Umur (Bulan)'].notna())
                    ]
                    
                    # Coba ambil data normal untuk umur yang sama (toleransi 0.5 bulan)
                    df_match = df_norm[(df_norm['Umur (Bulan)'] - umur_val).abs() <= 0.5]
                    if df_match.empty:
                        # jika tidak ada data normal pada umur itu, gunakan umur normal terdekat untuk jenis kelamin tersebut
                        if not df_norm.empty:
                            df_norm = df_norm.copy()
                            df_norm['age_diff'] = (df_norm['Umur (Bulan)'] - umur_val).abs()
                            min_diff = df_norm['age_diff'].min()
                            df_match = df_norm[df_norm['age_diff'] == min_diff]

                    if not df_match.empty:
                        tinggi_mean = round(df_match['Tinggi Badan (cm)'].mean(), 2)
                        berat_mean = round(df_match['Berat Badan (kg)'].mean(), 2)
                        umur_ref = round(df_match['Umur (Bulan)'].mean(), 1)
                        normal_ref = {'tinggi': tinggi_mean, 'berat': berat_mean, 'umur': umur_ref}
            except Exception:
                normal_ref = None

            return render_template('result.html', result=result, normal_ref=normal_ref)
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

@app.route('/model')
def model_info():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    dataset_path = os.path.join(app.config['UPLOAD_FOLDER'], 'dataset_stunting.csv')

    if not os.path.exists(dataset_path):
        flash("Dataset belum tersedia!", "warning")
        return redirect(url_for("dashboard"))

    df = pd.read_csv(dataset_path)
 
    # sdasd
    # ======== PREPARING DATA ========
    # Encode jenis kelamin seperti saat training
    df['Jenis Kelamin'] = df['Jenis Kelamin'].map({
        'Laki-laki': 0,
        'Perempuan': 1
    })

    X = df[['Jenis Kelamin', 'Umur (Bulan)', 'Tinggi Badan (cm)', 'Berat Badan (kg)']]

    y = df['Status Stunting']

    knn = classifier.knn_model

    # ======== CONFUSION MATRIX ========
    y_pred = knn.predict(X)
    cm = confusion_matrix(y, y_pred)

    # Convert confusion matrix to image
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    cm_image = base64.b64encode(img.getvalue()).decode()
    plt.close()

    # ======== CLASSIFICATION REPORT ========
    report = classification_report(y, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose().round(2)

    # ======== CROSS VALIDATION ========
    cv_scores = cross_val_score(knn, X, y, cv=5)
    cv_mean = round(cv_scores.mean() * 100, 2)

    # ======== TUNING KNN ========
    k_range = range(1, 16)
    accuracies = []

    from sklearn.neighbors import KNeighborsClassifier
    for k in k_range:
        model = KNeighborsClassifier(n_neighbors=k)
        scores = cross_val_score(model, X, y, cv=5)
        accuracies.append(scores.mean())

    best_k = k_range[np.argmax(accuracies)]

    # Plot accuracy vs K
    fig2, ax2 = plt.subplots()
    ax2.plot(k_range, accuracies)
    ax2.set_xlabel("Nilai K")
    ax2.set_ylabel("Akurasi")

    img2 = io.BytesIO()
    plt.savefig(img2, format='png')
    img2.seek(0)
    k_graph = base64.b64encode(img2.getvalue()).decode()
    plt.close()

    return render_template(
        "model.html",
        cm_image=cm_image,
        report_table=report_df.to_html(classes="table table-bordered"),
        cv_mean=cv_mean,
        best_k=best_k,
        k_graph=k_graph
    )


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