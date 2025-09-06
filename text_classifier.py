import re
import string
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
import tensorflow as tf
from tensorflow import keras

# --- 1. Text Cleaning and Preprocessing Class ---
class TextCleaner:
    """
    Handles text cleaning and normalization using NLTK tools.
    """
    def __init__(self):
        # Ensure all necessary NLTK data is downloaded
        try:
            stopwords.words('english')
        except:
            nltk.download('stopwords')
            
        try:
            WordNetLemmatizer()
        except:
            nltk.download('wordnet')
            
        try:
            word_tokenize('test')
        except LookupError:
            print("Downloading 'punkt' for tokenization...")
            nltk.download('punkt')
            
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text):
        """
        Applies a series of cleaning steps to a single text string.
        """
        if not isinstance(text, str) or not text.strip():
            return ""
        
        # Lowercase the text
        text = text.lower()
        
        # Remove punctuation and extra whitespace
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize the text into words
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize each word
        cleaned_tokens = [
            self.lemmatizer.lemmatize(word)
            for word in tokens
            if word not in self.stop_words
        ]
        
        return " ".join(cleaned_tokens)

# --- 2. Bag of Words Vectorizer Class ---
class BoWVectorizer:
    """
    Converts a collection of text documents to a matrix of token counts.
    """
    def __init__(self):
        self.vectorizer = CountVectorizer()
        self.vocabulary = None

    def fit_transform(self, texts):
        """
        Learns the vocabulary and transforms the documents.
        """
        vectorized_data = self.vectorizer.fit_transform(texts)
        self.vocabulary = self.vectorizer.vocabulary_
        return vectorized_data.toarray()

    def transform(self, texts):
        """
        Transforms new documents using the learned vocabulary.
        """
        return self.vectorizer.transform(texts).toarray()

# --- 3. Neural Network Model Class ---
class SentimentClassifier:
    """
    A simple feedforward neural network for sentiment classification.
    """
    def __init__(self, input_dim):
        self.model = self.build_model(input_dim)
    
    def build_model(self, input_dim):
        """
        Designs the neural network architecture.
        """
        model = keras.Sequential([
            keras.layers.Dense(16, activation='relu', input_shape=(input_dim,)),
            keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        return model

    def train(self, X_train, y_train):
        """
        Trains the model on the provided data.
        """
        print("\n[STEP 3] Designing and training the neural network...")
        self.model.fit(
            X_train,
            y_train,
            epochs=20,
            batch_size=4,
            verbose=1 # Set to 1 to show training progress
        )
        print("\nModel training complete.")

    def evaluate(self, X_test, y_test):
        """
        Evaluates the model's performance on test data.
        """
        loss, accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        print(f"Model Evaluation on Test Data:")
        print(f"  Loss: {loss:.4f}")
        print(f"  Accuracy: {accuracy*100:.2f}%")

    def predict(self, vectorized_text):
        """
        Makes a sentiment prediction for a single vectorized text.
        """
        prediction = self.model.predict(vectorized_text, verbose=0)[0][0]
        sentiment = "Positive" if prediction >= 0.5 else "Negative"
        return sentiment, prediction

# --- Main Program Flow ---
def main():
    print("--- FeedForward AI: Sentiment Classification Prototype ---")

    # Download required NLTK data
    try:
        nltk.data.find('tokenizers/punkt/english.pickle')
        # This part of the code might be the source of the IndentationError if it's not aligned properly.
    except LookupError:
        print("Downloading 'punkt' for tokenization...")
        nltk.download('punkt')
    
    # Load data from the CSV file
    try:
        # Load the IMDB dataset
        df = pd.read_csv('IMDB Dataset.csv')
        
        # The IMDB dataset has 'review' and 'sentiment' columns
        texts = df['review'].tolist()
        
        # Convert 'positive'/'negative' labels to 1/0
        labels = df['sentiment'].apply(lambda x: 1 if x == 'positive' else 0).to_numpy()
        
    except FileNotFoundError:
        print("Error: IMDB Dataset.csv not found. Please place the file in the same directory.")
        return

    # 1. Preprocessing Stage
    print("\n[STEP 1] Preprocessing and cleaning text...")
    cleaner = TextCleaner()
    # To save time, we will only use a small subset of the data for this demo
    # The full dataset is too large to train on in a reasonable amount of time on a CPU
    subset_texts = texts[:5000] 
    subset_labels = labels[:5000]
    cleaned_texts = [cleaner.clean_text(text) for text in subset_texts]
    print(f"Example of cleaned text: '{cleaned_texts[0]}'")

    # 2. Vectorization Stage (BoW)
    print("\n[STEP 2] Converting cleaned text to Bag of Words vectors...")
    vectorizer = BoWVectorizer()
    X = vectorizer.fit_transform(cleaned_texts)
    print(f"BoW vector shape: {X.shape}")
    print(f"Vocabulary size: {len(vectorizer.vocabulary)}")
    
    # Split data for training and testing
    X_train, X_test, y_train, y_test = train_test_split(X, subset_labels, test_size=0.2, random_state=42)
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")

    # 3. Neural Network Stage
    model = SentimentClassifier(input_dim=X.shape[1])
    model.train(X_train, y_train)

    # 4. Evaluation Stage
    print("\n[STEP 4] Evaluating the model's performance...")
    model.evaluate(X_test, y_test)
    
    # 5. Live Prediction
    print("\n[STEP 5] Live prediction on new feedback...")
    while True:
        user_input = input("\nEnter new feedback (or type 'exit' to quit): ")
        if user_input.lower() == 'exit':
            break
            
        # Clean and vectorize the new text
        cleaned_input = cleaner.clean_text(user_input)
        vectorized_input = vectorizer.transform([cleaned_input])
        
        # Handle empty input case
        if np.sum(vectorized_input) == 0:
            print("  Cannot predict: Input text is empty or contains only stopwords.")
            continue
            
        # Predict the sentiment
        sentiment, probability = model.predict(vectorized_input)
        print(f"  Raw Text: '{user_input}'")
        print(f"  Sentiment: {sentiment}")
        print(f"  Probability of being Positive: {probability:.4f}")

if __name__ == "__main__":
    main()