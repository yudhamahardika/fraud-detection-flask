# Fraud Detection with XGBoost

Proyek ini membangun sistem **deteksi transaksi fraud** menggunakan dataset `creditcard.csv`.  
Fokus utama: **mengatasi data imbalance** dengan **SMOTE** dan melakukan **hyperparameter tuning** (Optuna, GridSearchCV, RandomizedSearchCV).
Sistem ini dirancang untuk mendeteksi transaksi fraud kartu kredit.  
Fokus utama proyek: **imbalanced data handling, advanced hyperparameter tuning, dan deployment sederhana dengan Flask.**


---

## Dataset
- Dataset: [Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/mlg-ulb/creditcardfraud)  
- Total data: **284,807 transaksi**  
- Fraud cases (Class = 1): **492 (0.17%)**  
- Normal cases (Class = 0): **284,315 (99.83%)**

Kondisi dataset sangat **imbalanced**, sehingga diperlukan **SMOTE** agar model tidak bias ke kelas mayoritas.

---

## Metode
1. **Preprocessing**
   - Handling imbalance → **SMOTE**
   - Normalisasi → **StandardScaler**

2. **Model**
   - Algoritma utama: **XGBoost Classifier**

3. **Hyperparameter Tuning**
   - **Optuna** → Bayesian optimization
   - **GridSearchCV** → exhaustive search
   - **RandomizedSearchCV** → random sampling

---

## Hasil Model

### 🔹 1. Baseline (Tanpa Hyperparameter Tuning)
- **Akurasi:** `0.9994`
- **Precision (Fraud):** `0.79`
- **Recall (Fraud):** `0.87`
- **F1-score (Fraud):** `0.83`

---

### 🔹 2. Optuna Tuning
- **Best Params:**  
{'n_estimators': 487, 'max_depth': 13, 'learning_rate': 0.0946,
'subsample': 0.5196, 'colsample_bytree': 0.7082,
'gamma': 0.1789, 'reg_alpha': 4.405, 'reg_lambda': 8.523}
*Best Accuracy:** `0.99936`

### 🔹 3. GridSearchCV
- **Best Params:**  
{'colsample_bytree': 0.8, 'learning_rate': 0.1,
'max_depth': 7, 'n_estimators': 100, 'subsample': 0.8}
**Best CV Score:** `0.99959` (terbaik)

### 🔹 4. RandomizedSearchCV
- **Best Params:**
{'subsample': 0.5, 'reg_lambda': 0, 'reg_alpha': 1,
'n_estimators': 100, 'max_depth': 7,
'learning_rate': 0.05, 'gamma': 2, 'colsample_bytree': 0.6}

**CV Score:** `0.99831`  
- **Akurasi Test:** `0.99822`

---

## Visualisasi

### Confusion Matrix
![Confusion Matrix](results/confusion_matrix.png)

### ROC Curve
![ROC Curve](results/roc_curve.png)

### Precision-Recall Curve
![PR Curve](results/pr_curve.png)

---

## Insight
- Model menunjukkan **akurasi tinggi (> 99%)** meskipun dataset **sangat imbalanced**.  
- **Recall Fraud tinggi (0.87)** → penting untuk mencegah kerugian finansial.  
- Proyek ini menunjukkan keahlian:
- **Handling imbalance** pada dataset real-world.
- **Hyperparameter tuning lanjutan** dengan Optuna & SearchCV.
- **Evaluasi dengan metrik bisnis yang relevan** (Precision, Recall, PR Curve, AUC).  

---

## Tech Stack
- Python (scikit-learn, XGBoost, imbalanced-learn, Optuna, Seaborn, Matplotlib)  
- Google Colab (eksperimen & training)  
- Kaggle Dataset

## Demo Flask
Form input sederhana:
- V14  
- V17  
- V20  
- V27  
- Amount  

Contoh input:
V14 = -4.282
V17 = -9.600
V20 = -2.160
V27 = -0.907
Amount = 149.62

Output: **Fraudulent Transaction**

---

## Cara Menjalankan
```bash
# Clone repo
git clone https://github.com/username/fraud-detection-flask.git
cd fraud-detection-flask

# Install requirements
pip install -r requirements.txt

# Jalankan Flask
python app.py