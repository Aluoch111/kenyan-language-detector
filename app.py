import streamlit as st
import pickle
import re

#  Loads the saved model and vectorizer
#  try-except to prevent the app from crashing if the files are missing
try:
    with open('language_model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    with open('vectorizer.pkl', 'rb') as vec_file:
        vectorizer = pickle.load(vec_file)
except FileNotFoundError:
    st.error("Error: Model files not found. Please run train_models.py first.")
    st.stop()

#  The Text Cleaning Function 
def clean_input(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# 3. Builds the User Interface
st.title("🌍 Kenyan Language Identifier")
st.write("Enter a short text snippet to detect if it is English, Swahili, Sheng, or Luo.")


user_input = st.text_area("Enter your text here:", placeholder="e.g., Ero kamano ahinya")

# Create the prediction button
if st.button("Predict Language"):
    if user_input.strip() == "":
        st.warning("Please enter some text before predicting.")
    else:
        # Clean the text, convert it to numbers, and predict
        cleaned_text = clean_input(user_input)
        vectorized_text = vectorizer.transform([cleaned_text])
        prediction = model.predict(vectorized_text)[0]
        
        # Display the result!
        st.success(f"**Predicted Language:** {prediction}")