from flask import Flask, request, render_template, flash, redirect, url_for, session
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

app = Flask(__name__)
app.secret_key = 'your_secret_key'  # flash + session için gerekli

########################################
# 0) Ürün – Türkçe isim – görsel eşleştirmeleri
########################################

crop_tr_names = {
    'rice': 'Pirinç',
    'maize': 'Mısır',
    'chickpea': 'Nohut',
    'kidneybeans': 'Barbunya',
    'pigeonpeas': 'Güvercin bezelyesi',
    'mothbeans': 'Moth fasulyesi',
    'mungbean': 'Maş fasulyesi (Mung)',
    'blackgram': 'Urd fasulyesi (Black gram)',
    'lentil': 'Mercimek',
    'pomegranate': 'Nar',
    'banana': 'Muz',
    'mango': 'Mango',
    'grapes': 'Üzüm',
    'watermelon': 'Karpuz',
    'muskmelon': 'Kavun',
    'apple': 'Elma',
    'orange': 'Portakal',
    'papaya': 'Papaya',
    'coconut': 'Hindistan cevizi',
    'cotton': 'Pamuk',
    'jute': 'Jüt (lif bitkisi)',
    'coffee': 'Kahve'
}

# Görsel dosya yolları (static/crops/ klasörü altında olacak)
crop_images = {
    'rice': 'crops/rice.jpg',
    'maize': 'crops/maize.jpg',
    'chickpea': 'crops/chickpea.jpg',
    'kidneybeans': 'crops/kidneybeans.jpg',
    'pigeonpeas': 'crops/pigeonpeas.jpg',
    'mothbeans': 'crops/mothbeans.jpg',
    'mungbean': 'crops/mungbean.jpg',
    'blackgram': 'crops/blackgram.jpg',
    'lentil': 'crops/lentil.jpg',
    'pomegranate': 'crops/pomegranate.jpg',
    'banana': 'crops/banana.jpg',
    'mango': 'crops/mango.jpg',
    'grapes': 'crops/grapes.jpg',
    'watermelon': 'crops/watermelon.jpg',
    'muskmelon': 'crops/muskmelon.jpg',
    'apple': 'crops/apple.jpg',
    'orange': 'crops/orange.jpg',
    'papaya': 'crops/papaya.jpg',
    'coconut': 'crops/coconut.jpg',
    'cotton': 'crops/cotton.jpg',
    'jute': 'crops/jute.jpg',
    'coffee': 'crops/coffee.jpg'
}

########################################
# 1) MAKİNE ÖĞRENMESİ MODELİ (RandomForest) + crops_db
########################################

rf_model = None
rf_classes = None
crops_db = {}      # Her ürün için ideal aralıklar
rf_metrics = None  # Accuracy, precision, recall, F1 gibi metrikler


def load_or_train_rf_model():
    global rf_model, rf_classes, crops_db, rf_metrics
    try:
        data = pd.read_csv('Crop_recommendation.csv')
        X = data[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
        y = data['label']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=42
        )
        rf.fit(X_train, y_train)

        y_pred = rf.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
        recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        rf_metrics = {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "n_classes": int(len(np.unique(y)))
        }

        print("=== RandomForest Performans Sonuçları (Test Seti) ===")
        print("Accuracy:", round(accuracy, 4))
        print("Precision (macro):", round(precision, 4))
        print("Recall (macro):", round(recall, 4))
        print("F1-score (macro):", round(f1, 4))
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))

        # Üretimde tüm veri ile yeniden eğit
        rf.fit(X, y)
        rf_model = rf
        rf_classes = rf_model.classes_
        print("RandomForest modeli üretim için tüm veriyle yeniden eğitildi. Sınıf sayısı:", len(rf_classes))

        # crops_db oluştur
        crops_db = {}
        features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        for label, group in data.groupby('label'):
            crops_db[label] = {}
            for feat in features:
                min_val = float(group[feat].min())
                max_val = float(group[feat].max())
                crops_db[label][feat] = (min_val, max_val)

        print("crops_db oluşturuldu. Ürün sayısı:", len(crops_db))

    except Exception as e:
        print("RandomForest modeli veya crops_db/metrikler oluşturulamadı:", e)
        rf_model = None
        rf_classes = None
        crops_db = {}
        rf_metrics = None


load_or_train_rf_model()

########################################
# 2) AHP
########################################

def compute_ahp_weights(pairwise_matrix: np.ndarray) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eig(pairwise_matrix)
    max_index = np.argmax(eigvals.real)
    weights = eigvecs[:, max_index].real
    weights = weights / weights.sum()
    return weights


ahp_pairwise = np.array([
    [1,   1,   3],
    [1,   1,   2],
    [1/3, 1/2, 1]
], dtype=float)

ahp_weights = compute_ahp_weights(ahp_pairwise)

########################################
# 3) FUZZY
########################################

def range_membership(x: float, min_val: float, max_val: float, tol_ratio: float = 0.2) -> float:
    width = max_val - min_val
    if width <= 0:
        return 0.0

    a = min_val - tol_ratio * width
    b = min_val
    c = max_val
    d = max_val + tol_ratio * width

    if x <= a or x >= d:
        return 0.0
    elif b <= x <= c:
        return 1.0
    elif a < x < b:
        return (x - a) / (b - a)
    else:
        return (d - x) / (d - c)

########################################
# 4) TOPSIS
########################################

def topsis(decision_matrix: np.ndarray, weights: np.ndarray, benefit_flags: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(decision_matrix, axis=0)
    norm[norm == 0] = 1e-9
    norm_matrix = decision_matrix / norm

    weighted = norm_matrix * weights

    ideal_best = np.where(benefit_flags, weighted.max(axis=0), weighted.min(axis=0))
    ideal_worst = np.where(benefit_flags, weighted.min(axis=0), weighted.max(axis=0))

    dist_best = np.linalg.norm(weighted - ideal_best, axis=1)
    dist_worst = np.linalg.norm(weighted - ideal_worst, axis=1)

    scores = dist_worst / (dist_best + dist_worst + 1e-9)
    return scores

########################################
# 5) MCDA
########################################

def mcda_recommendation(features: dict):
    if not crops_db:
        return None, []

    crop_names = sorted(crops_db.keys())
    decision_rows = []

    for crop in crop_names:
        ideal = crops_db[crop]

        mu_N = range_membership(features['N'], ideal['N'][0], ideal['N'][1])
        mu_P = range_membership(features['P'], ideal['P'][0], ideal['P'][1])
        mu_K = range_membership(features['K'], ideal['K'][0], ideal['K'][1])
        mu_temp = range_membership(features['temperature'], ideal['temperature'][0], ideal['temperature'][1])
        mu_hum = range_membership(features['humidity'], ideal['humidity'][0], ideal['humidity'][1])
        mu_ph = range_membership(features['ph'], ideal['ph'][0], ideal['ph'][1])
        mu_rain = range_membership(features['rainfall'], ideal['rainfall'][0], ideal['rainfall'][1])

        soil_score = (mu_N + mu_P + mu_K) / 3.0
        climate_score = (mu_temp + mu_hum + mu_rain) / 3.0
        ph_score = mu_ph

        decision_rows.append([soil_score, climate_score, ph_score])

    decision_matrix = np.array(decision_rows)
    benefit_flags = np.array([True, True, True])

    scores = topsis(decision_matrix, ahp_weights, benefit_flags)

    best_index = int(np.argmax(scores))
    best_crop = crop_names[best_index]

    crop_scores = list(zip(crop_names, scores))
    crop_scores_sorted = sorted(crop_scores, key=lambda x: x[1], reverse=True)

    return best_crop, crop_scores_sorted

########################################
# 6) ENSEMBLE
########################################

def ensemble_decision(features: dict):
    mcda_best, mcda_scores = mcda_recommendation(features)

    ml_best = None
    ml_probs_list = None

    if rf_model is not None:
        X_input = np.array([[features['N'], features['P'], features['K'],
                             features['temperature'], features['humidity'],
                             features['ph'], features['rainfall']]])
        probs = rf_model.predict_proba(X_input)[0]
        ml_best = rf_model.classes_[np.argmax(probs)]
        ml_probs_list = list(zip(rf_model.classes_, probs))
        ml_probs_list = sorted(ml_probs_list, key=lambda x: x[1], reverse=True)

    if mcda_best is None and ml_best is None:
        final_decision = 'Belirlenemedi'
        final_crop_code = None
    elif mcda_best is None:
        final_decision = ml_best
        final_crop_code = ml_best
    elif ml_best is None:
        final_decision = mcda_best
        final_crop_code = mcda_best
    else:
        if ml_best == mcda_best:
            final_decision = mcda_best
            final_crop_code = mcda_best
        else:
            final_decision = mcda_best + " (MCDA) / " + ml_best + " (ML)"
            final_crop_code = mcda_best

    return {
        'final_decision': final_decision,
        'final_crop_code': final_crop_code,
        'mcda_best': mcda_best,
        'mcda_scores': mcda_scores,
        'ml_best': ml_best,
        'ml_probs': ml_probs_list
    }

########################################
# 7) ROUTES (MENÜLÜ SİSTEM)
########################################

@app.get("/")
def home():
    # Anasayfa
    return render_template("home.html")


@app.get("/form")
def form_page():
    # Form sayfası
    return render_template("form.html")


@app.post("/predict")
def predict():
    # Form verilerini al
    N = request.form.get('N', '').strip()
    P = request.form.get('P', '').strip()
    K = request.form.get('K', '').strip()
    temperature = request.form.get('temperature', '').strip()
    humidity = request.form.get('humidity', '').strip()
    ph = request.form.get('ph', '').strip()
    rainfall = request.form.get('rainfall', '').strip()

    # Boş kontrolü
    if not N or not P or not K or not temperature or not humidity or not ph or not rainfall:
        flash('Tüm alanlar zorunludur. Lütfen tüm değerleri giriniz.')
        return redirect(url_for('form_page'))

    # Sayısal kontrolü
    numeric_regex = r'^-?\d+(?:\.\d+)?$'
    if not (re.match(numeric_regex, N) and
            re.match(numeric_regex, P) and
            re.match(numeric_regex, K) and
            re.match(numeric_regex, temperature) and
            re.match(numeric_regex, humidity) and
            re.match(numeric_regex, ph) and
            re.match(numeric_regex, rainfall)):
        flash('Tüm girişler sayısal olmalıdır. Lütfen geçerli sayılar giriniz.')
        return redirect(url_for('form_page'))

    # Float'a çevir
    features = {
        'N': float(N),
        'P': float(P),
        'K': float(K),
        'temperature': float(temperature),
        'humidity': float(humidity),
        'ph': float(ph),
        'rainfall': float(rainfall)
    }

    # Ensemble kararını al
    result = ensemble_decision(features)

    # Grafik verileri
    mcda_chart_labels, mcda_chart_data = [], []
    ml_chart_labels, ml_chart_data = [], []

    mcda_scores = result.get('mcda_scores') or []
    if mcda_scores:
        mcda_top = mcda_scores[:5]
        mcda_chart_labels = [crop_tr_names.get(c, c) for c, s in mcda_top]
        mcda_chart_data = [round(float(s) * 100, 2) for c, s in mcda_top]

    ml_probs = result.get('ml_probs') or []
    if ml_probs:
        ml_top = ml_probs[:5]
        ml_chart_labels = [crop_tr_names.get(c, c) for c, p in ml_top]
        ml_chart_data = [round(float(p) * 100, 2) for c, p in ml_top]

    # >>> EN ÖNEMLİ: Sonuçları session'a kaydet
    session["results"] = {
        "final_decision": result["final_decision"],
        "final_crop_code": result["final_crop_code"],
        "mcda_best": result["mcda_best"],
        "mcda_scores": [(c, float(s)) for c, s in (result["mcda_scores"] or [])],
        "ml_best": result["ml_best"],
        "ml_probs": [(c, float(p)) for c, p in (result["ml_probs"] or [])],
        "input_values": features,
        "crop_tr_names": crop_tr_names,
        "crop_images": crop_images,
        "mcda_chart_labels": mcda_chart_labels,
        "mcda_chart_data": mcda_chart_data,
        "ml_chart_labels": ml_chart_labels,
        "ml_chart_data": ml_chart_data,
        "rf_metrics": rf_metrics
    }

    # Tahminden sonra Skor sayfasına gönder
    return redirect(url_for("score_page"))


def get_results():
    return session.get("results", {})


@app.get("/results/score")
def score_page():
    return render_template("score.html", **get_results())


@app.get("/results/mcda")
def mcda_page():
    return render_template("mcda.html", **get_results())


@app.get("/results/rf")
def rf_page():
    return render_template("rf.html", **get_results())


@app.get("/results/charts")
def charts_page():
    return render_template("charts.html", **get_results())


if __name__ == "__main__":
    app.run(debug=True)

