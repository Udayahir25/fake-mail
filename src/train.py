import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from preprocess import clean_text

df = pd.read_csv("../data/emails.csv", encoding="latin-1")
df = df[['label', 'text']]
df.columns = ['label', 'text']
df['label'] = df['label'].map({'ham': 0, 'spam': 1, 'real': 0, 'fake': 1})
df.dropna(inplace=True)

df['clean_text'] = df['text'].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'], df['label'], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

joblib.dump(model, "../models/fake_mail_model.pkl")
joblib.dump(vectorizer, "../models/tfidf_vectorizer.pkl")