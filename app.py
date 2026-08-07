import os
import json
from flask import Flask, render_template, request, jsonify, send_from_directory
from src.preprocess import TextPreprocessor
from src.semantics import SemanticAnalyzer
from src.models import EmotionClassifierManager
from src.evaluate import Evaluator

app = Flask(__name__, static_folder='static', template_folder='templates')

# Initialize NLP Components
preprocessor = TextPreprocessor()
semantic_analyzer = SemanticAnalyzer()
model_manager = EmotionClassifierManager()
evaluator = Evaluator()

# Ensure models are trained and loaded on startup
def init_app():
    if not model_manager.load_models():
        print("Models binary not found. Training models...")
        model_manager.train_all()
        model_manager.load_models()

init_app()

@app.route('/')
def home():
    """Renders main dashboard interface."""
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze():
    """
    Primary NLP analysis endpoint:
    - Text Cleaning & Preprocessing (Tokens, Stems, Lemmas, Stopwords)
    - Semantic Analysis (Sentiment Polarity, Subjectivity, Keywords, Named Entities)
    - Multi-model Emotion Classification & Confidence Gauges
    """
    try:
        data = request.get_json(force=True)
        text = data.get('text', '').strip()

        if not text:
            return jsonify({"error": "No input text provided."}), 400

        # Preprocessing breakdown
        prep_res = preprocessor.full_pipeline(text)
        spacy_res = preprocessor.spacy_process(text)

        # Semantic Analysis
        sentiment = semantic_analyzer.analyze_sentiment(text)
        keywords = semantic_analyzer.extract_keywords(text, top_n=6)
        entities = semantic_analyzer.extract_entities(text)

        # Model Emotion Predictions (ML vs Deep Learning vs Transformer)
        model_predictions = model_manager.predict_all_models(text)

        response_payload = {
            "input_text": text,
            "preprocessing": {
                "cleaned_text": prep_res["cleaned_text"],
                "tokens": prep_res["tokens"],
                "tokens_no_stopwords": prep_res["tokens_no_stopwords"],
                "porter_stems": prep_res["porter_stems"],
                "snowball_stems": prep_res["snowball_stems"],
                "lemmas": prep_res["lemmas"],
                "pos_tags": spacy_res["pos_tags"]
            },
            "semantics": {
                "sentiment": sentiment,
                "keywords": keywords,
                "entities": entities
            },
            "model_predictions": model_predictions
        }

        return jsonify(response_payload), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/similarity', methods=['POST'])
def similarity():
    """Computes semantic similarity between two texts."""
    try:
        data = request.get_json(force=True)
        text1 = data.get('text1', '')
        text2 = data.get('text2', '')
        
        sim_score = semantic_analyzer.calculate_similarity(text1, text2)
        return jsonify({"text1": text1, "text2": text2, "similarity_score": sim_score}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/metrics', methods=['GET'])
def metrics():
    """Returns evaluation metrics across models and graph image URLs."""
    try:
        metrics_summary, _ = evaluator.evaluate_all()
        return jsonify({
            "metrics": metrics_summary,
            "charts": {
                "comparison_plot": "/static/images/model_comparison.png",
                "confusion_matrices": "/static/images/confusion_matrices.png"
            }
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    init_app()
    print("Starting Flask Semantic Analysis Server on http://127.0.0.1:5000 ...")
    app.run(host='0.0.0.0', port=5000, debug=False)
