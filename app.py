from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

rf_model = joblib.load(os.path.join(BASE_DIR, "models", "random_forest.joblib"))
if_model = joblib.load(os.path.join(BASE_DIR, "models", "isolation_forest.joblib"))

REFERENCE_DATA_PATH = os.path.join(BASE_DIR, "data", "transactions_encoded.csv")
df_reference = pd.read_csv(REFERENCE_DATA_PATH)

FEATURE_COLUMNS = [c for c in df_reference.columns if c not in ("transaction_id", "is_anomaly")]
CATEGORY_COLUMNS = [c for c in FEATURE_COLUMNS if c.startswith("merchant_category_")]
CATEGORIES = [c.replace("merchant_category_", "") for c in CATEGORY_COLUMNS]
NUMERIC_FEATURES = [c for c in FEATURE_COLUMNS if c not in CATEGORY_COLUMNS and c != "is_foreign"]

FEATURE_LABELS = {
    "amount": "le montant",
    "hour": "l'heure de la transaction",
    "day_of_week": "le jour de la semaine",
    "account_age_days": "l'anciennete du compte",
    "txn_count_last_24h": "le nombre de transactions sur les dernieres 24h",
    "distance_from_home_km": "la distance par rapport au domicile",
}

normal_rows = df_reference[df_reference["is_anomaly"] == 0]
BASELINE_STATS = {}
for col in NUMERIC_FEATURES:
    mean = normal_rows[col].mean()
    std = normal_rows[col].std()
    if std == 0 or pd.isna(std):
        std = 1
    BASELINE_STATS[col] = {"mean": mean, "std": std}


def check_number(data, key, errors, minimum=None, maximum=None, integer=False):
    if key not in data or data.get(key) is None:
        errors.append(f"Le champ '{key}' est manquant.")
        return None
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"Le champ '{key}' doit etre un nombre.")
        return None
    if integer and float(value) != int(value):
        errors.append(f"Le champ '{key}' doit etre un nombre entier.")
        return None
    if minimum is not None and value < minimum:
        errors.append(f"Le champ '{key}' doit etre superieur ou egal a {minimum}.")
        return None
    if maximum is not None and value > maximum:
        errors.append(f"Le champ '{key}' doit etre inferieur ou egal a {maximum}.")
        return None
    return value


def validate_transaction(data):
    errors = []
    check_number(data, "amount", errors, minimum=0.01)
    check_number(data, "hour", errors, minimum=0, maximum=23, integer=True)
    check_number(data, "day_of_week", errors, minimum=0, maximum=6, integer=True)
    check_number(data, "account_age_days", errors, minimum=0)
    check_number(data, "txn_count_last_24h", errors, minimum=0, integer=True)
    check_number(data, "distance_from_home_km", errors, minimum=0)

    is_foreign = data.get("is_foreign")
    if is_foreign not in (0, 1):
        errors.append("Le champ 'is_foreign' doit valoir 0 ou 1.")

    category = data.get("merchant_category")
    if category not in CATEGORIES:
        errors.append(f"Le champ 'merchant_category' doit etre l'une des valeurs suivantes : {', '.join(CATEGORIES)}.")

    return errors


def build_feature_row(data):
    row = {col: 0 for col in FEATURE_COLUMNS}
    for col in NUMERIC_FEATURES:
        row[col] = data.get(col, 0)
    row["is_foreign"] = data.get("is_foreign", 0)
    category = data.get("merchant_category")
    category_col = f"merchant_category_{category}"
    if category_col in row:
        row[category_col] = 1
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def explain_prediction(data):
    deviations = []
    for col in NUMERIC_FEATURES:
        stats = BASELINE_STATS[col]
        z = abs(data.get(col, 0) - stats["mean"]) / stats["std"]
        deviations.append((col, z))
    if data.get("is_foreign") == 1:
        deviations.append(("is_foreign", 999))

    deviations.sort(key=lambda x: x[1], reverse=True)
    top = deviations[:3]

    def severity(z):
        if z >= 10:
            return "tres fortement inhabituel"
        elif z >= 3:
            return "fortement inhabituel"
        else:
            return "legerement inhabituel"

    reasons = []
    for col, z in top:
        if col == "is_foreign":
            reasons.append("la transaction a ete effectuee a l'etranger")
        else:
            reasons.append(f"{FEATURE_LABELS[col]} est {severity(z)} par rapport au comportement observe")

    top_cols = [c for c, _ in top]
    if "txn_count_last_24h" in top_cols:
        type_anomalie = "Anomalie potentiellement collective (frequence suspecte)"
    elif "is_foreign" in top_cols or "hour" in top_cols or "distance_from_home_km" in top_cols:
        type_anomalie = "Anomalie contextuelle (contexte geographique/horaire inhabituel)"
    elif "amount" in top_cols:
        type_anomalie = "Anomalie ponctuelle (montant inhabituel)"
    else:
        type_anomalie = "Anomalie non classifiee"

    return reasons, type_anomalie


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"errors": ["Le corps de la requete doit etre un JSON valide."]}), 400

    errors = validate_transaction(data)
    if errors:
        return jsonify({"errors": errors}), 400

    model_name = request.args.get("model", "random_forest")
    feature_row = build_feature_row(data)

    if model_name == "isolation_forest":
        raw_prediction = if_model.predict(feature_row)[0]
        is_anomaly = bool(raw_prediction == -1)
        anomaly_score = float(-if_model.score_samples(feature_row)[0])
    else:
        model_name = "random_forest"
        raw_prediction = rf_model.predict(feature_row)[0]
        is_anomaly = bool(raw_prediction == 1)
        anomaly_score = float(rf_model.predict_proba(feature_row)[0][1])

    result = {
        "model_used": model_name,
        "is_anomaly": is_anomaly,
        "anomaly_score": anomaly_score,
    }

    if is_anomaly:
        reasons, type_anomalie = explain_prediction(data)
        result["raisons"] = reasons
        result["type_anomalie"] = type_anomalie

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)