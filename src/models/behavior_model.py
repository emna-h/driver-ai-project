import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from src.preprocessing.features import load_data, extract_features

def train_and_save_model(out_path='src/models/behavior_model.joblib'):
    df = load_data()
    X, y_risk, _ = extract_features(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y_risk, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:,1]
    print('ROC-AUC:', roc_auc_score(y_test, y_prob))
    print(classification_report(y_test, model.predict(X_test)))
    joblib.dump(model, out_path)
    print('Saved model to', out_path)

if __name__ == '__main__':
    train_and_save_model()
