from sklearn.feature_extraction.text import TfidfVectorizer
from rank_bm25 import BM25Okapi
import numpy as np
import re

def tokenize(text):
    # Simple cleaner: lowercase, remove non-word chars
    return re.findall(r'\w+', text.lower())

def retrieve_with_ranking(query, documents, top_k=5):
    contents = [doc["content"] for doc in documents]
    titles = [doc.get("title", "") for doc in documents]  # If title exists

    # TF-IDF
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(contents)
    tfidf_query = tfidf.transform([query])
    tfidf_scores = (tfidf_query @ tfidf_matrix.T).toarray()[0]

    # BM25
    tokenized_corpus = [tokenize(doc) for doc in contents]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(tokenize(query))

    combined_scores = []
    for idx in range(len(documents)):
        tfidf_score = tfidf_scores[idx] if idx < len(tfidf_scores) else 0
        bm25_score = bm25_scores[idx] if idx < len(bm25_scores) else 0

        # Normalize or weight the scores
        combined = 0.3 * tfidf_score + 0.7 * bm25_score

        # Boost if query matches title exactly or partially
        title = titles[idx].lower()
        if query.lower() in title:
            combined += 10  # Boost the score heavily if title contains query

        combined_scores.append((combined, idx))

    combined_scores.sort(reverse=True)

    results = []
    for score, idx in combined_scores[:top_k]:
        doc = documents[idx].copy()
        doc["score"] = float(score)
        results.append(doc)

    return results
