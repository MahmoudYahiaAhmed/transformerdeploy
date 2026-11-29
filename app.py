import streamlit as st 
from transformers import pipeline 

st.title(" Sentiment Analysis Application ")

st.write("Enter a sentence to anaylze its sentiment")

@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis") 

model = load_model()

text = st.text_input("Enter text here")

if st.button("Analyze"):
    if text:
        result = model(text)
        
        st.success(f"Sentiment: {result[0]["label"]}")
        st.write(f"confidence: {result[0]["score"]}")
    else:
        st.warning("Please enter some text to be processed")
        