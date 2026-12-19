
import streamlit as st
import tensorflow as tf
import numpy as np
import joblib
from PIL import Image
import librosa
import tempfile
import os

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Multimodal AI Explorer",
    page_icon="🤖",
    layout="wide"
)

# CUSTOM DESIGN THEME
st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #FAF8FF, #F2EDFF);
    color: #292344;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Main heading */
h1 {
    color: #493478 !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #604694 !important;
    font-weight: 700 !important;
}

/* General text */
p, label {
    color: #39334F;
}

/* Subtitle */
.subtitle {
    color: #77708D;
    font-size: 17px;
    margin-bottom: 25px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #7955C9, #9675DD);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 22px;
    font-weight: 600;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #6240AD, #7955C9);
    color: white;
    border: none;
    box-shadow: 0 4px 12px rgba(121, 85, 201, 0.25);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background-color: #EEE8FC;
    padding: 10px;
    border-radius: 14px;
}

.stTabs [data-baseweb="tab"] {
    color: #604694;
    font-weight: 600;
    border-radius: 10px;
    padding: 12px 20px;
}

.stTabs [aria-selected="true"] {
    background-color: #7955C9 !important;
    color: white !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #F0EBFC;
    border: 1px dashed #B8A3E5;
    border-radius: 14px;
    padding: 15px;
}

/* Text area */
.stTextArea textarea {
    background-color: #FFFFFF;
    border: 1px solid #D8C9F3;
    border-radius: 12px;
    color: #292344;
}

/* Success messages */
.stSuccess {
    background-color: #E6F5EC;
    border: 1px solid #B8DFC5;
    border-radius: 12px;
    color: #245C3C;
}

/* Warning messages */
.stWarning {
    border-radius: 12px;
}

/* Images */
[data-testid="stImage"] img {
    border-radius: 14px;
}

/* Audio player */
audio {
    border-radius: 12px;
}

/* Divider */
hr {
    border-color: #E2D8F5;
}

</style>
""", unsafe_allow_html=True)


# HEADER
st.title("🤖 Multimodal AI Explorer")

st.markdown(
    '<p class="subtitle">Explore the power of Artificial Intelligence '
    'across Image, Text and Audio analysis ✨</p>',
    unsafe_allow_html=True
)

st.divider()


# LOAD IMAGE MODEL
@st.cache_resource
def load_image_model():
    return tf.keras.models.load_model(
        "image_cnn_classification.keras"
    )


# LOAD TEXT MODEL AND TOOLS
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


# LOAD AUDIO MODEL AND TOOLS
@st.cache_resource
def load_audio_tools():
    model = tf.keras.models.load_model(
        "audio_emotion_model.keras"
    )
    scaler = joblib.load("audio_scaler.pkl")
    encoder = joblib.load("audio_label_encoder.pkl")
    return model, scaler, encoder


# NAVIGATION TABS
tab1, tab2, tab3 = st.tabs([
    "🖼️ Image AI",
    "📝 Text AI",
    "🎧 Audio AI"
])


# IMAGE AI
with tab1:
    st.header("🖼️ Image Age Group Prediction")

    st.write(
        "Upload a face image to predict its age group."
    )

    uploaded_image = st.file_uploader(
        "Upload a face image",
        type=["jpg", "jpeg", "png"],
        key="image_upload"
    )

    if uploaded_image is not None:
        image = Image.open(uploaded_image).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            width=350
        )

        if st.button("✨ Predict Age Group"):
            with st.spinner("Analyzing image..."):

                model = load_image_model()

                processed_image = image.resize((48, 48))

                image_array = np.array(
                    processed_image,
                    dtype="float32"
                ) / 255.0

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                prediction = model.predict(
                    image_array,
                    verbose=0
                )

                labels = [
                    "Child",
                    "Teenager",
                    "Young Adult",
                    "Middle Aged",
                    "Older Adult"
                ]

                predicted_class = np.argmax(
                    prediction[0]
                )

                confidence = float(
                    prediction[0][predicted_class]
                ) * 100

                st.success(
                    f"Predicted Age Group: {labels[predicted_class]}"
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

                st.caption(
                    "Experimental prediction. The result is an estimate, "
                    "not a verified age."
                )


# TEXT AI
with tab2:
    st.header("📝 Text Sentiment Analysis")

    st.write(
        "Enter a review to identify whether its sentiment is Positive or Negative."
    )

    review = st.text_area(
        "Enter your review:",
        placeholder="Write your review here...",
        height=150
    )

    if st.button("✨ Analyze Sentiment"):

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

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

        else:
            st.warning(
                "Please enter a review first."
            )


# AUDIO AI
with tab3:
    st.header("🎧 Audio Emotion Recognition")

    st.write(
        "Upload a speech recording to predict its emotion."
    )

    uploaded_audio = st.file_uploader(
        "Upload an audio file",
        type=["wav"],
        key="audio_upload"
    )

    if uploaded_audio is not None:

        st.audio(
            uploaded_audio,
            format="audio/wav"
        )

        if st.button("✨ Predict Emotion"):

            temp_audio_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".wav"
                ) as temp_audio:

                    temp_audio.write(
                        uploaded_audio.getbuffer()
                    )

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

                features_scaled = scaler.transform(
                    features
                )

                prediction = model.predict(
                    features_scaled,
                    verbose=0
                )

                predicted_index = np.argmax(
                    prediction[0]
                )

                emotion = encoder.inverse_transform(
                    [predicted_index]
                )[0]

                confidence = float(
                    prediction[0][predicted_index]
                ) * 100

                st.success(
                    f"Predicted Emotion: {emotion}"
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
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


# FOOTER
st.divider()

st.markdown(
    "<center>💜 Developed by Fasiha Hussain | "
    "MS Artificial Intelligence</center>",
    unsafe_allow_html=True
)
