# ==============================================================================
# app.py (MODIFIED FOR ADVANCED FEATURES AND CONFIDENCE SCORES)
# ==============================================================================
from flask import Flask, render_template_string, request
import pickle
import re

app = Flask(__name__)

# --- UTILITY FUNCTIONS ---
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

def predict_news(news_text, vectorizer, model):
    """
    Takes raw text and predicts the label, confidence score, and returns 
    the raw decision score for analysis.
    """
    cleaned_text = clean_text(news_text)
    vectorized_text = vectorizer.transform([cleaned_text])
    
    # 1. Get the binary prediction (0 or 1)
    prediction = model.predict(vectorized_text)[0]
    
    # 2. Get the raw decision score (how far it is from the classification boundary)
    # High positive score -> strong confidence in 1 (Real)
    # High negative score -> strong confidence in 0 (Fake)
    raw_score = model.decision_function(vectorized_text)[0]
    
    # 3. Normalize score for visualization (Pseudo-confidence)
    # We use a simple linear scaling based on a heuristic (1.5 magnitude is high confidence)
    
    # Get the magnitude of the score
    magnitude = abs(raw_score)
    
    # Scale it relative to a max confidence threshold (e.g., 1.5)
    normalized_score = min(1, magnitude / 1.5) 
    confidence_percent = round(normalized_score * 100, 1)

    return prediction, confidence_percent, raw_score

# ----------------------------------------------------------------------
# 2. LOAD YOUR FINAL OPTIMIZED PROJECT FILES
# ----------------------------------------------------------------------
try:
    with open('tfidf_vectorizer_tuned.pkl', 'rb') as f:
        loaded_vectorizer = pickle.load(f)
        
    with open('lsvc_model_tuned.pkl', 'rb') as f:
        loaded_model = pickle.load(f)
    print("Model loaded successfully for web application.")
except Exception as e:
    print(f"Error loading model files: {e}")
    loaded_model = None
    loaded_vectorizer = None

# ----------------------------------------------------------------------
# 3. DEFINE WEB INTERFACE ROUTES
# ----------------------------------------------------------------------
@app.route('/', methods=['GET', 'POST'])
def index():
    # Initialize variables to pass to the template
    result_text = None
    result_class = None
    user_input = "" 
    confidence_data = None
    
    if loaded_model is None or loaded_vectorizer is None:
        return "<h1 style='color: red;'>ERROR: Model files not found. Please ensure 'lsvc_model_tuned.pkl' and 'tfidf_vectorizer_tuned.pkl' are in the same folder.</h1>"

    if request.method == 'POST':
        news_article = request.form['news_article']
        if news_article:
            prediction, confidence_percent, raw_score = predict_news(news_article, loaded_vectorizer, loaded_model)
            user_input = news_article
            
            # --- Feature: Auto Explainer Logic (Simple) ---
            if prediction == 1:
                result_text = "PREDICTION: ✅ REAL NEWS"
                result_class = "real"
                evidence_explanation = "The article's language patterns strongly match the structure, tone, and vocabulary of known reliable news sources."
            else:
                result_text = "PREDICTION: ❌ FAKE NEWS"
                result_class = "fake"
                evidence_explanation = "The article contains linguistic features, such as emotional words and highly opinionated phrasing, that are characteristic of unreliable or fake news reports."

            # --- Feature: Google Search Links (Simulated) ---
            # Take the first 10 words of the article for a precise search
            search_query = "+".join(news_article.split()[:10])
            google_search_link = f"https://www.google.com/search?q={search_query}"
            
            # Package all data to send to the HTML template
            confidence_data = {
                'percent': confidence_percent,
                'raw_score': round(raw_score, 4),
                'explanation': evidence_explanation,
                'search_link': google_search_link
            }


    # Read the HTML template
    with open('index.html', 'r') as f:
        html_template = f.read()

    # Render the template with all the new data
    return render_template_string(html_template, 
                                  result_text=result_text, 
                                  result_class=result_class,
                                  user_input=user_input,
                                  confidence_data=confidence_data)

# ----------------------------------------------------------------------
# 4. RUN THE APP (Local Execution)
# ----------------------------------------------------------------------
if __name__ == '__main__':
    app.run(debug=True)