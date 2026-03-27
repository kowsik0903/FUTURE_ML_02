import streamlit as st
import pandas as pd
import numpy as np
import string
import nltk

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# load stopwords
stop_words = set(stopwords.words('english'))

# -----------------------------
# TEXT CLEANING FUNCTION
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = text.replace("{product_purchase}", "")
    text = ''.join([char for char in text if char not in string.punctuation])
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

# -----------------------------
# LOAD DATA & TRAIN MODEL
# -----------------------------
df = pd.read_csv("tickets.csv")

df['full_text'] = df['Ticket Subject'] + " " + df['Ticket Description']
df['clean_text'] = df['full_text'].apply(clean_text)

vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=3000)
X = vectorizer.fit_transform(df['clean_text'])

y_category = df['Ticket Type']
y_priority = df['Ticket Priority']

model_cat = MultinomialNB()
model_pri = MultinomialNB()

model_cat.fit(X, y_category)
model_pri.fit(X, y_priority)

# -----------------------------
# UI DESIGN
# -----------------------------
st.set_page_config(page_title="Support Ticket Classifier")

st.title("🧾 Support Ticket Classifier")

ticket_text = st.text_area("📝 Ticket Description")

product_name = st.text_input("📦 Product Name (Optional)")

if st.button("Classify Ticket"):
    if ticket_text:
        text = clean_text(ticket_text)
        text_vec = vectorizer.transform([text])

        category = model_cat.predict(text_vec)[0]
        priority = model_pri.predict(text_vec)[0]

        st.success("✅ Ticket processed successfully!")

        st.subheader("Classification Results")

        col1, col2 = st.columns(2)

        with col1:
            st.info(f" Ticket Category: {category}")

        with col2:
            st.warning(f" Priority: {priority}")

    else:
        st.error("Please enter ticket description")