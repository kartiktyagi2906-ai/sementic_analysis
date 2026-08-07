import os
import sys

# Ensure root directory is in sys.path
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.preprocess import TextPreprocessor

class SemanticAnalyzer:
    """
    Semantic Analysis Engine:
    - Sentiment Analysis (Polarity & Subjectivity)
    - Keyword & Keyphrase Extraction
    - Named Entity Recognition (NER)
    - Document Semantic Similarity
    """

    def __init__(self):
        self.preprocessor = TextPreprocessor(use_spacy=True)

    def analyze_sentiment(self, text: str) -> dict:
        """
        Calculates sentiment polarity (-1.0 negative to +1.0 positive)
        and subjectivity (0.0 objective to 1.0 subjective).
        """
        blob = TextBlob(text)
        polarity = round(blob.sentiment.polarity, 4)
        subjectivity = round(blob.sentiment.subjectivity, 4)

        if polarity > 0.15:
            sentiment_label = "Positive"
        elif polarity < -0.15:
            sentiment_label = "Negative"
        else:
            sentiment_label = "Neutral"

        return {
            "polarity": polarity,
            "subjectivity": subjectivity,
            "sentiment_label": sentiment_label
        }

    def extract_keywords(self, text: str, top_n: int = 6) -> list:
        """
        Extracts key phrases and high-rank TF-IDF terms from the input text.
        """
        cleaned = self.preprocessor.clean_text(text)
        tokens = self.preprocessor.tokenize(cleaned)
        no_stop = self.preprocessor.remove_stopwords(tokens)

        if not no_stop:
            return []

        try:
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words='english')
            tfidf_matrix = vectorizer.fit_transform([" ".join(no_stop)])
            feature_names = np.array(vectorizer.get_feature_names_out())
            scores = tfidf_matrix.toarray().flatten()

            top_indices = scores.argsort()[::-1][:top_n]
            keywords = [
                {"keyword": str(feature_names[i]), "score": round(float(scores[i]), 4)}
                for i in top_indices if scores[i] > 0
            ]
            return keywords
        except Exception:
            # Fallback simple frequency count
            from collections import Counter
            counts = Counter(no_stop).most_common(top_n)
            return [{"keyword": word, "score": round(freq / len(no_stop), 4)} for word, freq in counts]

    def extract_entities(self, text: str) -> list:
        """Extracts Named Entities (NER) using spaCy or NLTK fallback."""
        spacy_res = self.preprocessor.spacy_process(text)
        raw_entities = spacy_res.get("entities", [])
        
        # Deduplicate and structure entities
        structured_ents = []
        seen = set()
        for entity_text, label in raw_entities:
            if entity_text.lower() not in seen and len(entity_text) > 1:
                seen.add(entity_text.lower())
                structured_ents.append({"entity": entity_text, "type": label})
        return structured_ents

    def calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculates cosine semantic similarity between two texts."""
        clean1 = self.preprocessor.clean_text(text1)
        clean2 = self.preprocessor.clean_text(text2)
        
        if not clean1 or not clean2:
            return 0.0

        vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        try:
            tfidf_matrix = vectorizer.fit_transform([clean1, clean2])
            sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            return round(float(sim), 4)
        except Exception:
            return 0.0

if __name__ == "__main__":
    analyzer = SemanticAnalyzer()
    sample_text = "Apple Inc. announced fantastic sales in New York yesterday! Tim Cook was delighted."
    print("Sentiment:", analyzer.analyze_sentiment(sample_text))
    print("Keywords:", analyzer.extract_keywords(sample_text))
    print("Entities:", analyzer.extract_entities(sample_text))
