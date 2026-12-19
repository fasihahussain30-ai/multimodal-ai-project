
import streamlit as st
import tensorflow as tf
import numpy as np
import joblib
from PIL import Image
import librosa
import tempfile
import os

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

# Load Audio Model and Tools
@st.cache_resource
def load_audio_tools():
    model = tf.keras.models.load_model(
        "audio_emotion_model.keras"
    )
    scaler = joblib.load("audio_scaler.pkl")
    encoder = joblib.load("audio_label_encoder.pkl")
    return model, scaler, encoder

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
    st.header("Audio Emotion Recognition")
    st.write(
        "Upload a speech recording to predict its emotion."
    )

    uploaded_audio = st.file_uploader(
        "Upload an audio file",
        type=["wav"]
    )

    if uploaded_audio is not None:
        st.audio(uploaded_audio, format="audio/wav")

        if st.button("Predict Emotion"):
            temp_audio_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".wav"
                ) as temp_audio:
                    temp_audio.write(uploaded_audio.getbuffer())
                    temp_audio_path = temp_audio.name

                signal, sr = librosa.load(
                    temp_audio_path,
                    duration=3,
                    offset=0.5
                )

                mfcc = librosa.feature.mfcc(
                    y=signal,
                    sr=sr,
                    n_mfcc=40
                )

                features = np.mean(
                    mfcc.T,
                    axis=0
                ).reshape(1, -1)

                model, scaler, encoder = load_audio_tools()

                features_scaled = scaler.transform(features)

                prediction = model.predict(
                    features_scaled,
                    verbose=0
                )

                predicted_index = np.argmax(prediction[0])

                emotion = encoder.inverse_transform(
                    [predicted_index]
                )[0]

                confidence = float(
                    prediction[0][predicted_index]
                ) * 100

                st.success(
                    f"Predicted Emotion: {emotion}"
                )

                st.write(
                    f"Model confidence: {confidence:.2f}%"
                )

                st.caption(
                    "Experimental prediction. Results may not always be accurate."
                )

            except Exception as e:
                st.error(
                    f"Could not process this audio file: {e}"
                )

            finally:
                if (
                    temp_audio_path
                    and os.path.exists(temp_audio_path)
                ):
                    os.remove(temp_audio_path)
