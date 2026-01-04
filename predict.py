import joblib
from preprocess import clean_text

# Ngarko modelin dhe vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

print("📰 Fake News Detector")
while True:
    text = input("Shkruaj një lajm (ose 'exit' për të dalë): ")
    if text.lower() == "exit":
        break

    cleaned_text = clean_text(text)
    X_vec = vectorizer.transform([cleaned_text])  # <--- 1D array -> 2D
    prediction = model.predict(X_vec)[0]
    probability = model.predict_proba(X_vec)[0].max() * 100

    print(f"\n📌 Parashikimi: {prediction}")
    print(f"📊 Probabiliteti: {probability:.2f}%\n")
