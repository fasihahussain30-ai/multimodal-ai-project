# 🤖 Multimodal AI Project

**Developed by:** Fasiha Hussain  
**Program:** MS Artificial Intelligence – 2nd Semester

## 🌟 About the Project

This project explores Artificial Neural Networks (ANN), Convolutional Neural Networks (CNN), and K-Means Clustering across three data modalities: images, text, and audio.

The project consists of nine experiments covering classification, regression, and clustering, with different evaluation metrics used to analyze model performance.

A Streamlit web application has also been developed to demonstrate the trained AI models interactively.

## 🎯 Project Tasks

- Image Classification, Regression, and Clustering
- Text Classification, Regression, and Clustering
- Audio Classification, Regression, and Clustering

## 🛠️ Technologies Used

- Python
- Google Colab
- TensorFlow / Keras
- Scikit-learn
- Pandas and NumPy
- Librosa
- Streamlit
- Joblib
- GitHub

## 🎯 Project Objective

To implement and compare neural network and clustering techniques across different types of data and evaluate their performance using appropriate machine learning metrics.

## 📊 Experimental Results

### 1. Classification Results

| Modality | Accuracy | Sensitivity |
|---|---:|---:|
| Image | 84.16% | 81.59% |
| Text | 80.38% | 73.88%* |
| Audio | 57.64% | 56.66% |

*Text sensitivity represents positive-class recall. Image and audio sensitivity represent macro-average recall.

### 2. Regression Results

| Modality | MSE | RMSE | MAE |
|---|---:|---:|---:|
| Image | 152.1919 | 12.3366 | 8.8227** |
| Text | 0.9831 | 0.9915 | 0.7788 |
| Audio | 1.4150 | 1.1895 | 0.9047 |

**Image MAE is the validation MAE, not test MAE.

### 3. Clustering Results

| Modality | Jaccard | Dice | Silhouette |
|---|---:|---:|---:|
| Image | 0.1627 | 0.2724 | 0.1001 |
| Text | 0.1960 | 0.3249 | 0.0039 |
| Audio | 0.1244 | 0.2203 | 0.1437 |

## 🚀 Streamlit Application

The project includes an interactive web application with three AI features:

### 🖼️ Image AI – Age Group Prediction
Predicts the age group of a person from an uploaded face image.

### 📝 Text AI – Sentiment Analysis
Analyzes written reviews and classifies them as Positive or Negative.

### 🎧 Audio AI – Emotion Recognition
Analyzes speech recordings and predicts one of eight emotions:

- Angry
- Calm
- Disgust
- Fearful
- Happy
- Neutral
- Sad
- Surprised

**Live Application:**  
https://multimodal-ai-project-7y5enjmvs3omlmrjzwxavt.streamlit.app/

## 📁 Project Structure

```text
multimodal-ai-project/
│
├── Multimodal_AI_9_Experiments.ipynb
├── app.py
├── README.md
├── requirements.txt
│
├── image_cnn_classification.keras
│
├── text_classification_model.keras
├── text_tfidf_vectorizer.pkl
├── text_label_encoder.pkl
│
├── audio_emotion_model.keras
├── audio_scaler.pkl
└── audio_label_encoder.pkl
```

## 💻 How to Run the Application Locally

**1. Clone the repository**

```bash
git clone https://github.com/fasihahussain30-ai/multimodal-ai-project.git
```

**2. Open the project directory**

```bash
cd multimodal-ai-project
```

**3. Install the required libraries**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

## 📌 Project Status

<badge>Completed</badge>

- Dataset preparation and preprocessing completed.
- Nine experiments implemented.
- Model training and evaluation completed.
- Trained models and supporting files uploaded to GitHub.
- Streamlit application developed and deployed publicly.

## 📝 Conclusion

This project provided practical experience in implementing Artificial Intelligence and Machine Learning techniques across image, text, and audio datasets. It covered nine experiments involving classification, regression, and clustering, with performance evaluated using multiple metrics.

The project also demonstrated the process of deploying trained AI models through an interactive Streamlit application.

---

**Developed by Fasiha Hussain**  
MS Artificial Intelligence – 2nd Semester
