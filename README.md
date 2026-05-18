# 🔢 MNIST Digit Recognizer (Handwritten Digit Classification)

A machine learning project that recognizes handwritten digits (0–9) using the **MNIST dataset**.  
The model is trained using deep learning techniques and achieves high accuracy in digit classification.

---

## 🚀 Project Overview

This project demonstrates a complete machine learning pipeline for image classification:

- Data loading and preprocessing
- Exploratory data analysis (EDA)
- Neural network training
- Model evaluation
- Prediction on unseen data

The goal is to correctly classify handwritten digits from grayscale images (28x28 pixels).

---

## 🧠 Problem Statement

Given an image of a handwritten digit, the model predicts which digit (0–9) it represents.

This is a classic **multi-class classification problem** in computer vision.

---

## 📊 Dataset

- Dataset: MNIST (Modified National Institute of Standards and Technology)
- 60,000 training images
- 10,000 test images
- Image size: 28x28 grayscale
- Classes: 10 digits (0–9)

---

## 🏗️ Model Architecture

The project uses a neural network / CNN-based architecture:

### Option 1: Simple Neural Network
- Flatten layer (28x28 → 784)
- Dense layer (ReLU activation)
- Dropout layer (to reduce overfitting)
- Output layer (Softmax for 10 classes)

### Option 2: CNN Model (Recommended)
- Conv2D (32 filters, 3x3)
- MaxPooling
- Conv2D (64 filters)
- MaxPooling
- Flatten
- Dense (128 neurons)
- Output Softmax layer

---

## ⚙️ Tech Stack

- Python 🐍
- NumPy
- Pandas
- Matplotlib / Seaborn
- TensorFlow / Keras OR PyTorch
- Jupyter Notebook

---

## 📈 Results

- Training Accuracy: ~98–99%
- Test Accuracy: ~97–99%
- Loss: Cross-Entropy Loss
- Optimizer: Adam

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/sobekzat/-mnist-digit-recognizer.git
cd -mnist-digit-recognizer
