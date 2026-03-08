import json
import random
import nltk
import numpy as np

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

nltk.download('punkt')

with open("intents.json") as file:
    data = json.load(file)

sentences = []
labels = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        sentences.append(pattern)
        labels.append(intent["tag"])

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(sentences)

model = LogisticRegression()
model.fit(X, labels)


def chatbot_response(text):

    X_test = vectorizer.transform([text])
    prediction = model.predict(X_test)[0]

    for intent in data["intents"]:
        if intent["tag"] == prediction:
            return random.choice(intent["responses"])