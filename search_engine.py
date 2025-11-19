import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from rank_bm25 import BM25Okapi
import os

# Get absolute path to data/document.json
current_dir = os.path.dirname(os.path.abspath(__file__))  # backend/
data_path = os.path.abspath(os.path.join(current_dir, "../data/document.json"))  # ../data/document.json

# Load documents
with open(data_path, "r", encoding="utf-8") as f:
    documents = json.load(f)

# Prepare searchable text (title + skills + category + content)
contents = [
    doc.get("title", "") + " " + " ".join(doc.get("skills", [])) + " " + doc.get("category", "") + " " + doc.get("content", "")
    for doc in documents
]

# TF-IDF Vectorization
tfidf_vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf_vectorizer.fit_transform(contents)

# BM25 Tokenization
tokenized_corpus = [text.lower().split() for text in contents]
bm25 = BM25Okapi(tokenized_corpus)

def retrieve_documents(query, top_k=10):
    query_tfidf = tfidf_vectorizer.transform([query])
    cosine_scores = np.dot(tfidf_matrix, query_tfidf.T).toarray().flatten()

    query_tokens = query.lower().split()
    bm25_scores = bm25.get_scores(query_tokens)

    # Combine TF-IDF and BM25 scores
    final_scores = 0.6 * cosine_scores + 0.4 * np.array(bm25_scores)
    top_indices = final_scores.argsort()[::-1][:top_k]

    results = []
    for idx in top_indices:
        doc = documents[idx]
        results.append({
            "id": doc.get("id", ""),
            "title": doc.get("title", ""),
            "content": doc.get("content", ""),  # Direct full content (no cutting)
            "skills": doc.get("skills", []),
            "category": doc.get("category", ""),
            "source": doc.get("source", "#"),
            "image": doc.get("image", "https://via.placeholder.com/150")
        })
    return results
print("Documents retrieved:", documents)
