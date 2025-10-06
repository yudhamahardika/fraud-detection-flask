import pandas as pd 
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from imblearn.over_sampling import SMOTE
import optuna
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, roc_curve,ConfusionMatrixDisplay, confusion_matrix, average_precision_score, precision_recall_curve
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv("creditcard.csv")
print(data.info())
print(data.describe())
print(data.head())
print(data.isnull().sum())
print(data["Class"].value_counts())
# separate data 
x = data.drop("Class", axis=1)
y = data["Class"]

# split data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

# smote
smote = SMOTE()
x_resample, y_resample = smote.fit_resample(x_train, y_train)

# Standard scale
scale = StandardScaler()
x_resample = scale.fit_transform(x_resample)
x_test = scale.transform(x_test)

# Train model 
xgb = XGBClassifier(eval_metric='logloss', random_state=42)
xgb.fit(x_resample, y_resample)
xgb_pred = xgb.predict(x_test)

# Evaluasi 
print("Hasil Akurasi model xgboost: ", accuracy_score(y_test, xgb_pred))
print("Hasil Classification Report: \n", classification_report(y_test, xgb_pred))

# Optuna hyperparameter
def objek(trial):
    param = {
        "n_estimators":trial.suggest_int("n_estimators",100,500),
        "max_depth":trial.suggest_int("max_depth", 3,15),
        "learning_rate":trial.suggest_float("learning_rate", 0.01, 0.3),
        "subsample":trial.suggest_float("subsample",0.5,1.0),
        "colsample_bytree":trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma":trial.suggest_float("gamma", 0, 5),
        "reg_alpha":trial.suggest_float("reg_alpha", 0, 10),
        "reg_lambda":trial.suggest_float("reg_lambda", 0,10)
    }
    # train model 
    model = XGBClassifier(eval_metric="logloss", random_state=42, **param)
    model.fit(x_resample,y_resample)
    y_pred = model.predict(x_test)
    akurasi = accuracy_score(y_test, y_pred)
    return akurasi

# study
study = optuna.create_study(direction="maximize")
study.optimize(objek, n_trials=20)

# best hyperparameter
print(f"Hasil Parameter Terbaik: {study.best_params}")
print(f"hasil akurasi terbaik {study.best_value}")



param_grid = {
    "n_estimators":[50, 100],
    "max_depth":[3,5,7],
    "learning_rate":[0.01, 0.1],
    "subsample":[0.8, 1.0],
    "colsample_bytree":[0.8, 1.0]
}
grid_search = GridSearchCV(
    estimator=XGBClassifier(eval_metric="logloss", random_state=42),
    param_grid=param_grid,
    cv=3,
    scoring="accuracy",
    n_jobs=-1
)
grid_search.fit(x_resample, y_resample)

print(f"Hasil Parameter Terbaik: {grid_search.best_params_}")
print(f"Hasil Cross Validation Xgboost: {grid_search.best_score_}")

# Hyperparameter random search
param_dist = {
    "n_estimators":[50, 100],
    "max_depth":[3,5,7],
    "learning_rate":[0.001,0.01,0.05],
    "subsample":[0.5,0.6,0.8],
    "colsample_bytree":[0.5, 0.6, 0.8],
    "gamma":[0,1,2,3],
    "reg_alpha":[0,1,5,10],
    "reg_lambda":[0,1,5,10]
}
random_search = RandomizedSearchCV(
    estimator=XGBClassifier(eval_metric="logloss", random_state=42),
    param_distributions=param_dist,
    n_iter=20,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)
model_random = random_search.fit(x_resample, y_resample)
random = model_random.best_estimator_
random_pred = random.predict(x_test)
akurasi_random = accuracy_score(y_test, random_pred)

print(f"Hasil Parameter Terbaik: {model_random.best_params_}")
print(f"Hasil Cross Validation Random search: {model_random.best_score_}")
print("Hasil Akurasi Random Search: ", akurasi_random)

# Confusion matrix
cm2 = confusion_matrix(y_test, random_pred, labels=[0,1])
plt.figure(figsize=(6,4))
sns.heatmap(cm2, annot=True, fmt="d",cmap="coolwarm", xticklabels=["Normal (0)", "Fraud (1)"], yticklabels=["Normal (0)", "Fraud (1)"])
plt.title("Confusion Matrix - Fraud Detection Xgboost")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png")
plt.show()

# Probabilitas prediksi
y_proba = random.predict_proba(x_test)[:,1]

# ROC AUC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
roc_auc = roc_auc_score(y_test, y_proba)

plt.figure(figsize=(6,4))
plt.plot(fpr, tpr, color="blue", label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0,1], [0,1], color="red", linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Fraud Detection")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("results/roc_curve.png")
plt.show()

# Precision curve
precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
avg_precision = average_precision_score(y_test, y_proba)

plt.figure(figsize=(6,4))
plt.plot(recall, precision, color="green", label=f"PR curve (AP = {avg_precision:.2f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - Fraud Detection")
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig("results/pr_curve.png")
plt.show()