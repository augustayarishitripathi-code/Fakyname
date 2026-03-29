"""
Fake News Detection ML Model
Uses PassiveAggressiveClassifier with TF-IDF vectorization
"""

import re
import pickle
import os
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download NLTK data if not present
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

ROOT_DIR = Path(__file__).parent
MODEL_PATH = ROOT_DIR / 'model.pkl'
VECTORIZER_PATH = ROOT_DIR / 'vectorizer.pkl'

# Initialize stemmer and stopwords
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))


def preprocess_text(text: str) -> str:
    """
    Preprocess text by:
    1. Converting to lowercase
    2. Removing URLs
    3. Removing punctuation and special characters
    4. Removing stopwords
    5. Applying stemming
    """
    if not text or not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove punctuation and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenize and remove stopwords, apply stemming
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words and len(word) > 2]
    
    return ' '.join(words)


def create_sample_training_data():
    """
    Create a comprehensive sample dataset for training
    In production, use real datasets like Kaggle's Fake News dataset
    """
    # Real news samples (factual, objective reporting style)
    real_news = [
        "The Federal Reserve announced a 0.25% interest rate increase today, citing concerns about inflation. Economic experts expect this to have moderate impacts on consumer lending rates.",
        "Scientists at MIT have developed a new solar panel technology that increases efficiency by 15%. The breakthrough uses perovskite materials and could reduce solar energy costs significantly.",
        "The World Health Organization reported a decrease in global malaria cases, attributing the success to increased distribution of bed nets and antimalarial medications in affected regions.",
        "Apple Inc reported quarterly earnings that exceeded analyst expectations, with revenue of $89.5 billion driven by strong iPhone sales in emerging markets.",
        "NASA's Perseverance rover has discovered organic molecules on Mars, according to a peer-reviewed study published in the journal Science.",
        "The United Nations General Assembly voted to approve new climate action resolutions, with 187 countries supporting the initiative.",
        "Researchers at Stanford University published findings showing that Mediterranean diets may reduce heart disease risk by up to 30 percent.",
        "The European Central Bank maintained interest rates unchanged in their latest monetary policy meeting, citing stable inflation indicators.",
        "Amazon announced plans to hire 150,000 seasonal workers for the holiday shopping season, following industry standard practices.",
        "The International Space Station completed its 25th year of continuous human habitation, hosting over 250 astronauts from 19 countries.",
        "Google reported strong advertising revenue growth in their quarterly earnings report, with cloud services contributing significant gains.",
        "The Census Bureau released demographic data showing continued population growth in Sun Belt states over the past decade.",
        "Microsoft acquired a cybersecurity firm for $500 million to enhance their cloud security offerings.",
        "The CDC released updated vaccination guidelines following extensive clinical trial data and peer review.",
        "SpaceX successfully launched a satellite constellation mission, marking their 50th launch this year.",
        "The Supreme Court issued a ruling on a trademark case, citing established legal precedent from previous decisions.",
        "Toyota announced investments in electric vehicle manufacturing facilities across North America.",
        "The Department of Labor reported unemployment claims decreased for the third consecutive week.",
        "Scientists discovered a new species of deep-sea fish in the Pacific Ocean during a research expedition.",
        "The Federal Aviation Administration approved new air traffic control procedures to reduce delays.",
        "Bank of America reported quarterly profits in line with analyst expectations amid stable loan demand.",
        "Researchers published peer-reviewed findings on the effectiveness of new cancer treatment protocols.",
        "The National Weather Service issued forecasts predicting above-average temperatures for the coming month.",
        "Intel announced a new partnership with automobile manufacturers to develop advanced driver assistance systems.",
        "The State Department issued travel advisories based on security assessments from embassy personnel.",
        "A major pharmaceutical company completed phase three clinical trials for a new diabetes medication.",
        "The Environmental Protection Agency released air quality data showing improvements in urban areas.",
        "Facebook parent company Meta reported user growth metrics in their quarterly financial disclosure.",
        "The Bureau of Labor Statistics released monthly employment figures showing job gains across sectors.",
        "A university research team published findings on renewable energy storage solutions in Nature journal.",
    ]
    
    # Fake news samples (sensational, conspiratorial, emotional language)
    fake_news = [
        "SHOCKING: Scientists discover that 5G towers are actually mind control devices installed by the government! Exposed documents reveal the truth they don't want you to know!",
        "BREAKING: Celebrity secretly runs underground organization controlling world governments! Insider sources reveal everything!",
        "You won't BELIEVE what this common household item does to your brain! Doctors are TERRIFIED and don't want you to know!",
        "SECRET cure for all diseases hidden by pharmaceutical companies for decades! They've been lying to us all along!",
        "EXPOSED: The moon landing was filmed in a Hollywood studio! New evidence proves NASA has been deceiving us for 50 years!",
        "URGENT: Drinking lemon water with salt cures all cancers in just 7 days! Big Pharma HATES this simple trick!",
        "REVEALED: Famous politician caught in secret meeting with alien beings! Government coverup exposed!",
        "BOMBSHELL: Vaccines contain microchips that track your every move! Share before they delete this!",
        "EXCLUSIVE: The Earth is actually flat and NASA has been photoshopping all images! Wake up people!",
        "ALERT: Your smartphone is recording everything you say and sending it to foreign governments!",
        "DEVASTATING: Major city to be underwater by next month! Government hiding the truth from citizens!",
        "INCREDIBLE: Man discovers free energy device that oil companies have suppressed for 100 years!",
        "TERRIFYING: Common food ingredient turns out to be poison! They've been feeding us this for years!",
        "UNBELIEVABLE: Time traveler from 2050 reveals shocking future events! Everything he said is coming true!",
        "WARNING: Your bank is about to collapse! Withdraw all your money immediately before it's too late!",
        "CONSPIRACY CONFIRMED: Weather is being controlled by secret government programs! Documents leaked!",
        "MIRACLE: This one weird trick makes you lose 50 pounds overnight! Doctors are furious!",
        "SCANDAL: Famous scientist admits entire field of research has been fabricated! Everything we know is wrong!",
        "PROOF: Celebrities are actually reptilian aliens in disguise! Photos don't lie!",
        "DANGER: WiFi signals causing mass illness outbreak! The wireless industry is covering it up!",
        "EXCLUSIVE REPORT: Ancient civilization found in Antarctica being hidden from the public!",
        "BREAKING NEWS: Secret society controls all world events from underground bunker!",
        "SHOCKING TRUTH: All major wars were planned in advance by the same group of elites!",
        "EXPOSED: Your favorite brand of water contains mind-altering chemicals! Tests confirm!",
        "URGENT MESSAGE: The economy will collapse next week! Only gold will save you!",
        "HIDDEN TRUTH: Famous historical events were actually staged by crisis actors!",
        "REVEALED: Government is spraying chemicals from planes to control the population!",
        "BOMBSHELL EVIDENCE: All mainstream media is controlled by a single family!",
        "ALARMING: New technology can read your thoughts through your TV screen!",
        "MUST READ: The cure for aging exists but is only available to the super rich!",
    ]
    
    # Create dataset
    texts = real_news + fake_news
    labels = [1] * len(real_news) + [0] * len(fake_news)  # 1 = Real, 0 = Fake
    
    return texts, labels


def train_model(save_model: bool = True):
    """
    Train the fake news detection model
    """
    print("Creating training data...")
    texts, labels = create_sample_training_data()
    
    print("Preprocessing texts...")
    processed_texts = [preprocess_text(text) for text in texts]
    
    print("Vectorizing with TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(processed_texts)
    y = np.array(labels)
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("Training PassiveAggressiveClassifier...")
    model = PassiveAggressiveClassifier(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    print(f"\nModel Performance:")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Confusion Matrix:\n{conf_matrix}")
    
    if save_model:
        print(f"\nSaving model to {MODEL_PATH}...")
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(model, f)
        
        print(f"Saving vectorizer to {VECTORIZER_PATH}...")
        with open(VECTORIZER_PATH, 'wb') as f:
            pickle.dump(vectorizer, f)
    
    return model, vectorizer, accuracy


def load_model():
    """
    Load the trained model and vectorizer from disk
    """
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        print("Model files not found. Training new model...")
        return train_model()
    
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = pickle.load(f)
    
    return model, vectorizer, None


def predict(text: str, model=None, vectorizer=None):
    """
    Predict if news is fake or real
    Returns: (prediction, confidence)
    """
    if model is None or vectorizer is None:
        model, vectorizer, _ = load_model()
    
    # Preprocess the input text
    processed_text = preprocess_text(text)
    
    if not processed_text.strip():
        return "Unknown", 0.0
    
    # Vectorize
    X = vectorizer.transform([processed_text])
    
    # Predict
    prediction = model.predict(X)[0]
    
    # Get confidence using decision function
    decision_score = model.decision_function(X)[0]
    # Convert decision score to probability-like confidence (0-100)
    confidence = min(abs(decision_score) * 20, 100)  # Scale and cap at 100
    
    result = "Real" if prediction == 1 else "Fake"
    
    return result, round(confidence, 1)


# Train model on module load if it doesn't exist
if __name__ == "__main__":
    print("Training Fake News Detection Model...")
    model, vectorizer, accuracy = train_model()
    print(f"\nTraining complete! Accuracy: {accuracy:.2%}")
    
    # Test predictions
    test_texts = [
        "The Federal Reserve raised interest rates by 0.25 percent today.",
        "SHOCKING! Secret cure for cancer EXPOSED! Doctors HATE this!",
    ]
    
    print("\nTest Predictions:")
    for text in test_texts:
        result, conf = predict(text, model, vectorizer)
        print(f"Text: {text[:50]}...")
        print(f"Prediction: {result} (Confidence: {conf}%)\n")
