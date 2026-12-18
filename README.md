# Multimodal AI Project

**Developed by:** Fasiha Hussain  
**Program:** MS Artificial Intelligence – 2nd Semester

## About the Project
This project explores Artificial Neural Networks (ANN) and K-Means Clustering across three data modalities: images, text, and audio.

## Project Tasks
- Image Classification, Regression and Clustering
- Text Classification, Regression and Clustering
- Audio Classification, Regression and Clustering

## Technologies Used
- Python
- Google Colab
- TensorFlow / Keras
- Scikit-learn
- Pandas and NumPy
- Librosa

## Project Objective
To compare the performance of neural networks and clustering techniques across different types of data.

## Project Status
Model training and evaluation completed. Application development in progress.

## Experimental Results

### 1. Classification Results

| Modality | Accuracy | Sensitivity |
|---|---:|---:|
| Image | 67.71% | 61.31% |
| Text | 80.25% | 73.48%* |
| Audio | 85.59% | 84.02% |

*Text sensitivity represents positive-class recall.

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

## Project Structure

```text
multimodal-ai-project/
│
├── Multimodal_AI_9_Experiments.ipynb
├── app.py
└── README.md
```

## How to Run the Application

1. Clone this repository.
2. Install the required Python libraries.
3. Run the Streamlit application.

```bash
pip install streamlit tensorflow pandas numpy scikit-learn librosa
streamlit run app.py
```

## Conclusion

This project provided practical implementation of Artificial Neural Networks and K-Means Clustering across image, text, and audio datasets. It involved nine experiments covering classification, regression, and clustering, with performance evaluated using different metrics.
