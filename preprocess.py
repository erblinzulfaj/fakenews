import re
import nltk
from nltk.corpus import stopwords

# Nëse nuk e ke shkarkuar stopwords
import nltk
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)  # heq karaktere speciale
    text = ' '.join([word for word in text.split() if word not in stopwords.words('english')])
    return text

