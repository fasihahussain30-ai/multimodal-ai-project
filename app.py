

import streamlit as st
import tensorflow as tf
import numpy as np
import joblib
from PIL import Image

st.set_page_config(
    page_title="Multimodal AI Explorer",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Multimodal AI Explorer")
st.subheader("An AI project by Fasiha Hussain")

st.write(
    "Explore Artificial Intelligence through "
    "image, text, and audio analysis."
)

# Load Image Model
@st.cache_resource
def load_image_model():
    return tf.keras.models.load_model(
        "image_cnn_classification.keras"
    )

# Load Text Model and Tools
@st.cache_resource
def load_text_tools():
    model = tf.keras.models.load_model(
        "text_classification_model.keras"
    )
    vectorizer = joblib.load(
        "text_tfidf_vectorizer.pkl"
    )
    encoder = joblib.load(
        "text_label_encoder.pkl"
    )
    return model, vectorizer, encoder

tab1, tab2, tab3 = st.tabs([
    "🖼️ Image AI",
    "📝 Text AI",
    "🎧 Audio AI"
])

# IMAGE AI
with tab1:
    st.header("Image Age Group Prediction")

    uploaded_image = st.file_uploader(
        "Upload a face image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:
        image = Image.open(uploaded_image).convert("RGB")
        st.image(image, caption="Uploaded Image")

        if st.button("Predict Age Group"):
            with st.spinner("Analyzing image..."):
                model = load_image_model()

                processed_image = image.resize((48, 48))
                image_array = np.array(
                    processed_image,
                    dtype="float32"
                ) / 255.0

                image_array = np.expand_dims(
                    image_array, axis=0
                )

                prediction = model.predict(image_array)

                labels = [
                    "Child",
                    "Teenager",
                    "Young Adult",
                    "Middle Aged",
                    "Older Adult"
                ]

                predicted_class = np.argmax(prediction[0])
                confidence = float(
                    prediction[0][predicted_class]
                ) * 100

                st.success(
                    f"Predicted Age Group: {labels[predicted_class]}"
                )
                st.write(
                    f"Model confidence: {confidence:.2f}%"
                )

# TEXT AI
with tab2:
    st.header("Text Sentiment Analysis")

    review = st.text_area(
        "Enter a review:",
        placeholder="Write your review here..."
    )

    if st.button("Analyze Sentiment"):
        if review.strip():
            with st.spinner("Analyzing review..."):
                model, vectorizer, encoder = load_text_tools()

                review_vector = vectorizer.transform(
                    [review]
                ).toarray()

                prediction = model.predict(
                    review_vector,
                    verbose=0
                )

                predicted_label = (
                    1 if prediction[0][0] >= 0.5 else 0
                )

                sentiment = encoder.inverse_transform(
                    [predicted_label]
                )[0]

                confidence = (
                    prediction[0][0]
                    if predicted_label == 1
                    else 1 - prediction[0][0]
                ) * 100

                st.success(
                    f"Predicted Sentiment: {sentiment}"
                )
                st.write(
                    f"Model confidence: {confidence:.2f}%"
                )
        else:
            st.warning("Please enter a review first.")

# AUDIO AI
with tab3:
    st.header("Audio Analysis")
    st.write("Emotion recognition will be added here.")

