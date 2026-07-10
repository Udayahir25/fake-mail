import joblib
from preprocess import clean_text

model = joblib.load("../models/fake_mail_model.pkl")
vectorizer = joblib.load("../models/tfidf_vectorizer.pkl")

def predict_email(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][pred]
    label = "FAKE/SPAM" if pred == 1 else "REAL/HAM"
    return label, round(prob * 100, 2)

if __name__ == "__main__":
    sample = "Congratulations! You won a $1000 gift card. Click here to claim now!"
    result, confidence = predict_email(sample)
    print(result, confidence)