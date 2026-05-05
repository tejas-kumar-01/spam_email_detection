import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# GLOBAL variables
model = None
vectorizer = None

def load_model():
    global model, vectorizer

    if model is None:
        df = pd.read_csv(r"C:\Users\yasha\Downloads\archive\spam.csv")

        df = df[['Category', 'Message']]
        df.columns = ['label', 'message']

        df['label'] = df['label'].map({'ham':0, 'spam':1})

        vectorizer = TfidfVectorizer()
        X = vectorizer.fit_transform(df['message'])

        model = MultinomialNB()
        model.fit(X, df['label'])

        print("✅ Model trained")

def predict_spam(text):
    load_model()   # 👈 only train when needed

    vec = vectorizer.transform([text])
    result = model.predict(vec)

    return "🚫 Spam" if result[0] == 1 else "✅ Not Spam"