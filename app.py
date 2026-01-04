from flask import Flask, request, render_template
import joblib
from preprocess import clean_text

# Ngarko modelin dhe vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None

    if request.method == "POST":
        text = request.form["news_text"]
        if text.strip() != "":
            text_clean = clean_text(text)
            vec = vectorizer.transform([text_clean])
            prediction = model.predict(vec)[0]
            probability = max(model.predict_proba(vec)[0])
    
    return render_template("index.html", prediction=prediction, probability=probability)

if __name__ == "__main__":
    app.run(debug=True)
