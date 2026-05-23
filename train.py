import os
import joblib
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

def main():
    print("1. Loading dataset...")
    # Loading a subset of the Amazon Polarity dataset (10% to keep training fast for local dev)
    # Labels: 0 = Negative, 1 = Positive
    dataset = load_dataset("amazon_polarity", split="train[:10%]") 
    df = pd.DataFrame(dataset)

    print("2. Preparing data...")
    X = df['content']
    y = df['label']
    
    # Split into training and testing sets to evaluate real-world performance
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("3. Building and training pipeline...")
    # This is the starter code you provided
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1,2))),
        ("clf", LogisticRegression(C=1.0, max_iter=500))
    ])
    
    pipeline.fit(X_train, y_train)

    print("4. Evaluating model...")
    y_pred = pipeline.predict(X_test)
    print(classification_report(y_test, y_pred))

    print("5. Saving model...")
    # Ensure the models directory exists
    os.makedirs("models", exist_ok=True)
    
    # Serialize the trained pipeline
    model_path = "models/sentiment_model.pkl"
    joblib.dump(pipeline, model_path)
    print(f"Success! Model saved to {model_path}")

if __name__ == "__main__":
    main()