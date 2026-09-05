import os, re, string, pickle
import numpy as np
import scipy.sparse as sp
from flask import Flask, request, render_template, jsonify
from flask_cors import CORS
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
nltk.download('stopwords', quiet=True)
nltk.download('wordnet',   quiet=True)

app = Flask(__name__)
CORS(app)

MODELS_DIR   = os.path.join(os.path.dirname(__file__), 'models')
tfidf        = pickle.load(open(os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl'), 'rb'))
model        = pickle.load(open(os.path.join(MODELS_DIR, 'best_model.pkl'), 'rb'))
STRUCT_FEATS = pickle.load(open(os.path.join(MODELS_DIR, 'struct_feats.pkl'), 'rb'))

STOP_WORDS  = set(stopwords.words('english'))
lemmatizer  = WordNetLemmatizer()
URL_PAT     = re.compile(r'http\S+|www\S+|https\S+')
MENTION_PAT = re.compile(r'@\w+')
HASHTAG_PAT = re.compile(r'#\w+')

def extract_features(text):
    raw = str(text)
    words = raw.split()
    upper = sum(1 for c in raw if c.isupper())
    return [
        len(raw),
        len(words),
        len(HASHTAG_PAT.findall(raw)),
        len(MENTION_PAT.findall(raw)),
        len(URL_PAT.findall(raw)),
        upper / max(len(raw), 1),
        float(np.mean([len(w) for w in words])) if words else 0.0,
        len(set(words)) / max(len(words), 1),
        raw.count('!'),
        raw.count('?'),
        sum(1 for c in raw if c in string.punctuation),
        1,
    ]

def clean_text(text):
    text = str(text).lower()
    text = URL_PAT.sub('', text)
    text = MENTION_PAT.sub('', text)
    text = HASHTAG_PAT.sub('', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [lemmatizer.lemmatize(t) for t in text.split()
              if t not in STOP_WORDS and len(t) > 1]
    return ' '.join(tokens)

def predict_tweet(tweet_text):
    cleaned  = clean_text(tweet_text)
    X_tfidf  = tfidf.transform([cleaned])
    X_struct = sp.csr_matrix([extract_features(tweet_text)])
    X        = sp.hstack([X_tfidf, X_struct])
    pred     = int(model.predict(X)[0])
    if hasattr(model, 'predict_proba'):
        prob = float(model.predict_proba(X)[0][pred])
    elif hasattr(model, 'decision_function'):
        score = model.decision_function(X)[0]
        prob  = float(1 / (1 + np.exp(-abs(score))))
    else:
        prob = 1.0
    label = 'DISASTER' if pred == 1 else 'NOT A DISASTER'
    return pred, prob, label

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data  = request.get_json()
    tweet = data.get('tweet', '').strip()
    if not tweet:
        return jsonify({'error': 'No tweet text provided'}), 400
    pred, prob, label = predict_tweet(tweet)
    return jsonify({'prediction': pred, 'confidence': round(prob*100, 2), 'label': label})

if __name__ == '__main__':
    app.run(debug=True, port=5000)