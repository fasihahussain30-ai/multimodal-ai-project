
import streamlit as st
import tensorflow as tf
import numpy as np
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

@st.cache_resource
def load_image_model():
    return tf.keras.models.load_model(
        "image_cnn_classification.keras"
    )

tab1, tab2, tab3 = st.tabs([
    "🖼️ Image AI",
    "📝 Text AI",
    "🎧 Audio AI"
])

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

with tab2:
    st.header("Text Analysis")
    st.write("Sentiment analysis will be added here.")

with tab3:
    st.header("Audio Analysis")
    st.write("Emotion recognition will be added here.")
