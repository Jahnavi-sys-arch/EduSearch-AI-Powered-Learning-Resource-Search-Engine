import re
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")

stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = re.sub(r"\W+", " ", text.lower())
    return " ".join([word for word in text.split() if word not in stop_words])
