from fastapi import FastAPI
from pydantic import BaseModel
import tensorflow
from tensorflow.keras.models import load_model
import pickle
import numpy as np
import json
#load diffenrent modles
model=load_model("bank_customer_ticket_analy.keras")
vector=pickle.load(open("text_vectorizer.pkl"))
categories=json.load(open("categories.json"))

app=FastAPI()#fastapi object.

class TextInput(BaseModel):
    text: str#input.,

#methods.
@app.get("/")
def index():
    return {"message": "This is a FastAPI code."}


@app.post("/predict")
def predict(data: TextInput):
    text = data.text

    # Convert text to sequence using the vetorizer
    text_sequence = vector([text]).numpy()

    # Predict probabilities
    probabilities = model.predict(text_sequence, verbose=0)[0]

    predicted_label = int(np.argmax(probabilities))#findout the index at which highest probability exsist.
    confidence = float(probabilities[predicted_label])#cofidence score of that prediction.
    predicted_category = categories[predicted_label]#category.

    return {
        "customer_message": text,
        "predicted_intent": predicted_category,
        "confidence": f"{confidence * 100:.2f}%"
    }