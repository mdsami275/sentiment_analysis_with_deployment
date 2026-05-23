import streamlit as st
import joblib
import os

# --- 1. Page Configuration ---
st.set_page_config(page_title="Review Sentiment Analyzer", page_icon="📝")

st.title("📝 Product Review Sentiment Analyzer")
st.write("Enter a product review below to predict whether the sentiment is positive or negative.")

# --- 2. Load the Model ---
# We use @st.cache_resource so the model only loads once, not every time the user clicks a button!
@st.cache_resource
def load_model():
    model_path = "models/sentiment_model.pkl"
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)

model = load_model()

if model is None:
    st.error("⚠️ Model not found! Please make sure you have run `train.py` and the `.pkl` file is in the `models/` folder.")
    st.stop() # Stops the app from running further if there's no model

# --- 3. User Interface ---
user_review = st.text_area(
    "Type or paste a review here:", 
    height=150, 
    placeholder="Example: I absolutely loved this product! It works exactly as described..."
)

# --- 4. Prediction Logic ---
if st.button("Analyze Sentiment"):
    if user_review.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        # The pipeline expects an iterable of strings, so we wrap the review in a list
        prediction = model.predict([user_review])[0]
        
        # Getting the confidence score makes it feel much more like a real product
        probabilities = model.predict_proba([user_review])[0]
        
        # Displaying results
        st.divider()
        if prediction == 1:
            # probabilities[1] is the probability of the positive class
            st.success(f"**Positive Sentiment** 😄 (Confidence: {probabilities[1]:.1%})")
        else:
            # probabilities[0] is the probability of the negative class
            st.error(f"**Negative Sentiment** 😔 (Confidence: {probabilities[0]:.1%})")