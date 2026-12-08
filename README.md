# Nike vs. Adidas Image Classification (Keras CNN)

A deep learning binary image classification project built in Python using TensorFlow/Keras to distinguish between **Nike** and **Adidas** footwear from product images.

## Overview

This project implements an end-to-end computer vision pipeline in Google Colab:
1. **Preprocessing:** Loads labeled footwear images, converts them to grayscale, resizes them to `120 × 120` pixels, and applies one-hot encoding (`[1, 0]` for Nike, `[0, 1]` for Adidas).
2. **Model Architecture:** Trains a 3-block Convolutional Neural Network (CNN) with ReLU activations, max pooling, dropout regularization, and a Softmax output layer.
3. **Inference:** Evaluates trained weights on unseen product images (`niketest.jpg`) to predict the brand label and display the classification result.

---

## Project Structure

```text
NIKE_VS_ADIDAS_DL_PROJECT/
├── NIKE_VS_ADIDAS_DL_PROJECT.ipynb   # Main Google Colab notebook (preprocessing, CNN model, training & inference)
├── train/                            # Training dataset directory
│   ├── Nike/                         # Nike footwear training images
│   └── Adidas/                       # Adidas footwear training images
├── niketest.jpg                      # Sample test image for model inference
└── README.md                         # Project documentation
