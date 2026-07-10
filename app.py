from flask import Flask, request, jsonify
import joblib
import sys
sys.path.append("src")
from preprocess import clean_text

app = Flask(__name__)

model = joblib.load("models/fake_mail_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][pred]
    label = "FAKE/SPAM" if pred == 1 else "REAL/HAM"
    return jsonify({"label": label, "confidence": round(prob * 100, 2)})

if __name__ == "__main__":
    app.run(debug=True)