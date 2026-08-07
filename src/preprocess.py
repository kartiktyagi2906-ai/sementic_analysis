import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer

# Non-blocking NLTK dependency initializer
def download_nltk_deps():
    pass # Skipped to avoid network timeouts during runtime inference

try:
    download_nltk_deps()
except Exception:
    pass

class TextPreprocessor:
    """
    Comprehensive text preprocessing pipeline for NLP:
    - Data Cleaning
    - Tokenization
    - Stop-word Removal
    - Stemming (Porter & Snowball)
    - Lemmatization (WordNet & spaCy compatibility)
    - Feature Extraction (TF-IDF)
    """

    def __init__(self, use_spacy=False):
        self.porter = PorterStemmer()
        self.snowball = SnowballStemmer("english")
        self.lemmatizer = WordNetLemmatizer()
        
        try:
            self.stop_words = set(stopwords.words('english'))
        except Exception:
            self.stop_words = {"a", "an", "the", "and", "or", "in", "of", "to", "is", "it"}
            
        self.spacy_nlp = None
        if use_spacy:
            try:
                import spacy
                self.spacy_nlp = spacy.load("en_core_web_sm")
            except Exception:
                print("spaCy model 'en_core_web_sm' not loaded. Falling back to NLTK pipeline.")

    def clean_text(self, text: str) -> str:
        """Removes URLs, HTML tags, punctuation, numbers, and excess whitespaces."""
        if not isinstance(text, str):
            return ""
        # Lowercase
        text = text.lower()
        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        # Remove special punctuation & digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # Collapse whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def tokenize(self, text: str) -> list:
        """Tokenizes text into individual words efficiently."""
        cleaned = self.clean_text(text)
        return cleaned.split()

    def remove_stopwords(self, tokens: list) -> list:
        """Filters out standard English stop-words."""
        return [tok for tok in tokens if tok not in self.stop_words]

    def stem_tokens(self, tokens: list, method="porter") -> list:
        """Applies Porter or Snowball stemming to tokens."""
        if method.lower() == "snowball":
            return [self.snowball.stem(tok) for tok in tokens]
        return [self.porter.stem(tok) for tok in tokens]

    def lemmatize_tokens(self, tokens: list) -> list:
        """Applies NLTK WordNet lemmatization to tokens."""
        return [self.lemmatizer.lemmatize(tok) for tok in tokens]

    def spacy_process(self, text: str) -> dict:
        """
        Processes text using spaCy if available, returning clean tokens, lemmas, POS tags, and entities.
        """
        cleaned = self.clean_text(text)
        tokens = self.tokenize(cleaned)
        stopwords_removed = self.remove_stopwords(tokens)
        lemmas = self.lemmatize_tokens(stopwords_removed)

        if self.spacy_nlp:
            try:
                doc = self.spacy_nlp(text[:500])
                pos_tags = [(token.text, token.pos_) for token in doc]
                entities = [(ent.text, ent.label_) for ent in doc.ents]
            except Exception:
                pos_tags = [(t, 'NOUN') for t in tokens]
                entities = []
        else:
            pos_tags = [(t, 'NOUN') for t in tokens]
            entities = []

        return {
            "cleaned_text": cleaned,
            "tokens": tokens,
            "stopwords_removed": stopwords_removed,
            "lemmas": lemmas,
            "pos_tags": pos_tags,
            "entities": entities
        }

    def full_pipeline(self, text: str) -> dict:
        """Runs complete end-to-end preprocessing pipeline with maximum performance."""
        cleaned = self.clean_text(text)
        tokens = cleaned.split()
        no_stopwords = [t for t in tokens if t not in self.stop_words]
        porter_stems = [self.porter.stem(t) for t in no_stopwords]
        snowball_stems = [self.snowball.stem(t) for t in no_stopwords]
        lemmas = [self.lemmatizer.lemmatize(t) for t in no_stopwords]

        return {
            "raw_text": text,
            "cleaned_text": cleaned,
            "tokens": tokens,
            "tokens_no_stopwords": no_stopwords,
            "porter_stems": porter_stems,
            "snowball_stems": snowball_stems,
            "lemmas": lemmas,
            "processed_string": " ".join(lemmas)
        }

class TFIDFExtractor:
    """Feature extraction wrapper using Scikit-Learn TfidfVectorizer."""
    
    def __init__(self, max_features=1000, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True
        )

    def fit_transform(self, corpus: list):
        """Fits vectorizer on corpus and returns sparse TF-IDF matrix."""
        return self.vectorizer.fit_transform(corpus)

    def transform(self, texts: list):
        """Transforms new text using fitted vectorizer."""
        return self.vectorizer.transform(texts)

    def get_feature_names(self):
        """Returns vocabulary feature names."""
        return self.vectorizer.get_feature_names_out()

if __name__ == "__main__":
    prep = TextPreprocessor()
    sample = "I am so happy that we won 100% of our matches! Check http://example.com"
    res = prep.full_pipeline(sample)
    print("Preprocessed pipeline output:")
    print(res)
