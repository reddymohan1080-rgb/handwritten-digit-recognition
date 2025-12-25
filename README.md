# Handwritten Digit Recognition using ML, NN and CNN

This project implements an end-to-end handwritten digit recognition system using the MNIST dataset.
It demonstrates the progression from a traditional Machine Learning model to Neural Networks
and Convolutional Neural Networks (CNNs) for image classification.

---

## Objective
The objective of this project is to classify handwritten digits (0-9) from grayscale images
and compare the performance of Machine Learning, Neural Network, and CNN-based models.

---

## Dataset
- Dataset: MNIST Handwritten Digits
- Training samples: 60,000
- Test samples: 10,000
- Image size: 28 x 28 grayscale images
- Classes: Digits from 0 to 9

---

## Project Structure
handwritten-digit-recognition/
├── data/
│   └── (dataset files or placeholders)
├── models/
│   ├── cnn_model.keras
│   ├── ml_model.pkl
│   └── nn_model.keras
├── notebooks/
│   └── digit_recognition_ml_nn.ipynb
├── src/
│   ├── cnn_model.py
│   ├── evaluate.py
│   ├── load_data.py
│   ├── ml_model.py
│   ├── nn_model.py
│   └── preprocess.py
└── README.md

## Technologies Used
- Python
- NumPy
- Matplotlib
- Scikit-learn
- TensorFlow / Keras
- Jupyter Notebook

## Models Implemented

### 1. Machine Learning Model
- Logistic Regression
- Used as a baseline classifier

### 2. Neural Network
- Fully connected neural network
- Dense layers with ReLU activation
- Softmax output layer

### 3. Convolutional Neural Network (CNN)
- Conv2D and MaxPooling layers
- Dense layers for classification
- Extracts spatial features from images

## Methodology
1. Load MNIST dataset
2. Normalize and preprocess image data
3. Train Machine Learning model
4. Train Neural Network model
5. Train CNN model
6. Evaluate and compare model performance
7. Save trained models
8. Reload models for prediction

## Results

| Model | Accuracy |
|------|----------|
| Logistic Regression | ~92% |
|Neural Network | ~97% |
| CNN | ~99% |

## Model Persistence
- Machine Learning model saved using 'joblib'
- Neural Network and CNN models saved using native '.keras' format
- Models reloaded for prediction without retraining

## Key Learnings
- End-to-end machine learning workflow
- Image preprocessing and normalization
- Neural network and CNN architecture design
- Model evaluation and comparison
- Best practices for saving and loading models

## Future Improvements
- Predict digits from user-drawn images
- Hyperparameter tuning for better accuracy
- Deploy the model as a web application

## Conclusion
This project demonstrates a complete image classification pipeline and highlights
the effectiveness of CNNs for handwritten digit recognition.