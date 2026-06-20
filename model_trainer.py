import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

class StuntingClassifier:
    def __init__(self):
        self.knn_model = None
        self.dt_model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        self.feature_columns = ['Jenis Kelamin', 'Umur (Bulan)', 'Tinggi Badan (cm)', 'Berat Badan (kg)']
        
    def load_dataset(self, filepath):
        """Load dataset dari file CSV"""
        try:
            df = pd.read_csv(filepath)
            return df
        except Exception as e:
            raise Exception(f"Error loading dataset: {str(e)}")
    
    def preprocess_data(self, df):
        """Preprocessing data untuk training"""
        # Copy dataframe
        data = df.copy()
        
        # Encode jenis kelamin
        data['Jenis Kelamin'] = self.label_encoder.fit_transform(data['Jenis Kelamin'])
        
        # Pisahkan features dan target
        X = data[self.feature_columns]
        y_stunting = data['Status Stunting']
        
        # Filter data stunting untuk decision tree
        stunting_data = data[data['Status Stunting'] == 'Stunting'].copy()
        X_severity = stunting_data[self.feature_columns]
        y_severity = stunting_data['Tingkat Keparahan']
        
        return X, y_stunting, X_severity, y_severity
    
    def train_models(self, filepath):
        """Train KNN dan Decision Tree models"""
        try:
            # Load dataset
            df = self.load_dataset(filepath)
            
            # Preprocessing
            X, y_stunting, X_severity, y_severity = self.preprocess_data(df)
            
            # Split data untuk KNN model
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_stunting, test_size=0.2, random_state=42
            )
            
            # Normalisasi data untuk KNN
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train KNN model untuk Status Stunting
            self.knn_model = KNeighborsClassifier(n_neighbors=5)
            self.knn_model.fit(X_train_scaled, y_train)
            
            # Evaluasi KNN
            y_pred = self.knn_model.predict(X_test_scaled)
            knn_accuracy = accuracy_score(y_test, y_pred)
            
            # Train Decision Tree untuk Tingkat Keparahan (hanya data stunting)
            if len(X_severity) > 0:
                X_sev_train, X_sev_test, y_sev_train, y_sev_test = train_test_split(
                    X_severity, y_severity, test_size=0.2, random_state=42
                )
                
                self.dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
                self.dt_model.fit(X_sev_train, y_sev_train)
                
                # Evaluasi Decision Tree
                y_sev_pred = self.dt_model.predict(X_sev_test)
                dt_accuracy = accuracy_score(y_sev_test, y_sev_pred)
            else:
                dt_accuracy = 0.0
            
            self.is_trained = True
            
            return {
                'status': 'success',
                'knn_accuracy': round(knn_accuracy * 100, 2),
                'dt_accuracy': round(dt_accuracy * 100, 2),
                'total_data': len(df),
                'stunting_data': len(X_severity)
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'message': str(e)
            }
    
    def predict(self, input_data):
        """Prediksi status stunting dan tingkat keparahan"""
        if not self.is_trained:
            return {
                'status': 'error',
                'message': 'Model belum dilatih. Silakan upload dataset terlebih dahulu.'
            }
        
        try:
            # Prepare input
            gender = input_data['jenis_kelamin']
            umur = float(input_data['umur'])
            tinggi = float(input_data['tinggi'])
            berat = float(input_data['berat'])
            
            # Encode gender
            gender_encoded = 0 if gender == 'Laki-laki' else 1
            
            # Create feature array
            features = np.array([[gender_encoded, umur, tinggi, berat]])
            
            # Normalisasi untuk KNN
            features_scaled = self.scaler.transform(features)
            
            # Prediksi status stunting dengan KNN
            status_stunting = self.knn_model.predict(features_scaled)[0]
            status_proba = self.knn_model.predict_proba(features_scaled)[0]
            
            result = {
                'status': 'success',
                'nama': input_data['nama'],
                'jenis_kelamin': gender,
                'umur': umur,
                'tinggi': tinggi,
                'berat': berat,
                'status_stunting': status_stunting,
                'confidence': round(max(status_proba) * 100, 2),
                'tingkat_keparahan': None
            }
            
            # Jika stunting, prediksi tingkat keparahan dengan Decision Tree
            if status_stunting == 'Stunting' and self.dt_model is not None:
                # Prediksi tingkat keparahan dari Decision Tree
                tingkat_raw = self.dt_model.predict(features)[0]
                keparahan_proba = self.dt_model.predict_proba(features)[0]

                # Normalisasi label tingkat keparahan ke kata kunci pendek
                tingkat = None
                try:
                    if isinstance(tingkat_raw, str):
                        if 'Berat' in tingkat_raw:
                            tingkat = 'Berat'
                        elif 'Sedang' in tingkat_raw:
                            tingkat = 'Sedang'
                        elif 'Ringan' in tingkat_raw:
                            tingkat = 'Ringan'
                        else:
                            tingkat = tingkat_raw
                    else:
                        tingkat = str(tingkat_raw)
                except Exception:
                    tingkat = str(tingkat_raw)

                result['tingkat_keparahan'] = tingkat
                result['keparahan_confidence'] = round(max(keparahan_proba) * 100, 2)
            
            return result
            
        except Exception as e:
            return {
                'status': 'error',
                'message': f'Error saat prediksi: {str(e)}'
            }
    
    def save_models(self, filepath='models/'):
        """Simpan model ke file"""
        if not os.path.exists(filepath):
            os.makedirs(filepath)
        
        joblib.dump(self.knn_model, os.path.join(filepath, 'knn_model.pkl'))
        joblib.dump(self.dt_model, os.path.join(filepath, 'dt_model.pkl'))
        joblib.dump(self.scaler, os.path.join(filepath, 'scaler.pkl'))
        joblib.dump(self.label_encoder, os.path.join(filepath, 'label_encoder.pkl'))
    
    def load_models(self, filepath='models/'):
        """Load model dari file"""
        try:
            self.knn_model = joblib.load(os.path.join(filepath, 'knn_model.pkl'))
            self.dt_model = joblib.load(os.path.join(filepath, 'dt_model.pkl'))
            self.scaler = joblib.load(os.path.join(filepath, 'scaler.pkl'))
            self.label_encoder = joblib.load(os.path.join(filepath, 'label_encoder.pkl'))
            self.is_trained = True
            return True
        except Exception as e:
            return False