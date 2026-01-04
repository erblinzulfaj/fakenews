import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import nltk
from preprocess import clean_text

# 1. Shkarko stopwords
nltk.download('stopwords')

# 2. Ngarko dataset
df = pd.read_csv("data/news.csv")

# 3. Hiq NaN dhe text bosh
df = df.dropna(subset=['text', 'label'])
df = df[df['text'].str.strip() != '']

# 4. Pastrimi i tekstit
df['text'] = df['text'].apply(clean_text)

# 5. Features & labels
X = df['text']
y = df['label']

# 6. TF-IDF Vectorizer
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_vec = vectorizer.fit_transform(X)

# 7. Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# 8. Trajnimi i modelit
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 9. Evalution
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")
print(classification_report(y_test, y_pred, zero_division=0))

# 10. Ruaj modelin dhe vectorizer
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("Modeli dhe vectorizer u ruajtën me sukses!")
