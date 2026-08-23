import streamlit as st
import requests


# App title
st.set_page_config(page_title="Bank Customer Ticket Analyzer", page_icon="💬", layout="centered")

st.title("💬 Bank Customer Ticket Analyzer")
st.markdown(
    """This app predicts the **intent** behind customer messages using a trained deep learning model.  
    Enter a message below and see the predicted category with confidence."""
)

# Input
user_input = st.text_area("✍️ Enter customer message:", placeholder="Type a customer query here...")

# Predict button
if st.button("🔍 Analyze Message"):
    if user_input.strip() == "":
        st.warning("Please enter a message before predicting.")
    if user_input.isdigit():
        st.warning("Please enter a valid text.")
    else:
        # Send request to FastAPI
        response = requests.post("http://127.0.0.1:8000/predict", json={"text": user_input})#fastapi endpoint.,

        if response.status_code == 200:
            result = response.json()

            # Display results
            st.success("✅ Prediction Complete!")
            st.write(f"**Customer Message:** {result['customer_message']}")
            st.write(f"**Predicted Intent:** 🎯 {result['predicted_intent']}")
            st.write(f"**Confidence Score:** {result['confidence']}")

            # Confidence visualization
            confidence_value = float(result['confidence'].replace("%", "")) / 100
            st.progress(confidence_value)

        else:
            st.error("❌ Error connecting to FastAPI. Please check if the server is running.")


