from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

rf_model = joblib.load("models/random_forest.joblib")
if_model = joblib.load("models/isolation_forest.joblib")

CATEGORIES = ['abonnement','alimentation','e-commerce','equipement','loisirs',
              'restaurant','retrait_especes','sante','transport','voyage']

FEATURE_COLUMNS = ['amount','hour','day_of_week','account_age_days',
                    'txn_count_last_24h','distance_from_home_km','is_foreign'] + \
                   [f"merchant_category_{c}" for c in CATEGORIES]

def build_feature_row(data):
    row = {col: 0 for col in FEATURE_COLUMNS}
    for key in ['amount','hour','day_of_week','account_age_days',
                'txn_count_last_24h','distance_from_home_km','is_foreign']:
        row[key] = data.get(key, 0)
    cat_col = f"merchant_category_{data.get('merchant_category')}"
    if cat_col in row:
        row[cat_col] = 1
    return pd.DataFrame([row])[FEATURE_COLUMNS]

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    model_name = request.args.get("model", "random_forest")
    X = build_feature_row(data)

    if model_name == "isolation_forest":
        raw = if_model.predict(X)[0]
        is_anomaly = (raw == -1)
        raw_score = -if_model.score_samples(X)[0]
        score = max(0.0, min(1.0, raw_score))
    else:
        proba = rf_model.predict_proba(X)[0][1]
        is_anomaly = bool(rf_model.predict(X)[0])
        score = float(proba)

    return jsonify({
        "model_used": model_name,
        "is_anomaly": bool(is_anomaly),
        "anomaly_score": round(float(score), 4)
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)