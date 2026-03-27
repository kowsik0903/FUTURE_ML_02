# 🧾 Support Ticket Classification System

An AI-powered web application that automatically classifies customer support tickets and assigns priority levels using Machine Learning and Natural Language Processing (NLP).

---

## 🚀 Project Overview

Handling customer support tickets manually can be time-consuming and inefficient.  
This project automates the process by analyzing ticket descriptions and predicting:

- 📂 Ticket Category (Refund, Payment, Technical, etc.)
- ⚡ Priority Level (Critical, High, Medium)

---

## 🎯 Features

- ✅ Text classification using NLP
- ✅ Automatic priority assignment
- ✅ Interactive web app using Streamlit
- ✅ Clean and modern UI
- ✅ Real-time predictions

---

## 🛠️ Technologies Used

- Python 
- Pandas
- Numpy
- Scikit-learn
- Streamlit
- NLTK

---

## 🧠 Machine Learning Approach

- Text data is converted into numerical format using **CountVectorizer**
- A **Multinomial Naive Bayes** model is trained for classification
- Predictions are made based on user input in real-time

---

## ⚙️ How It Works

1. Load dataset (`tickets.csv`)  
2. Combine subject and description  
3. Clean text (remove punctuation, stopwords, lowercase)  
4. Convert text to numerical features using TF-IDF  
5. Train Naive Bayes models  
6. Predict category & priority for new input  


## 📊 Project Demo

### 🔹 Input
User enters a support ticket description.

### 🔹 Output
- Ticket Category
- Assigned Priority

---

## 📸 Screenshots

### 🖥️ App Interface
![App UI](./Support_Ticket_classifier.png)

---
## Author
Neduri Veera Durga Kowsik
