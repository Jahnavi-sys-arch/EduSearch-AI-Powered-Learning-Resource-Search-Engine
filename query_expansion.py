import nltk
nltk.download('wordnet')
from nltk.corpus import wordnet

def expand_query(query):
    tokens = query.lower().split()
    synonyms = set(tokens)
    for token in tokens:
        for syn in wordnet.synsets(token):
            for lemma in syn.lemmas():
                synonyms.add(lemma.name().replace("_", " "))
    return " ".join(synonyms)

