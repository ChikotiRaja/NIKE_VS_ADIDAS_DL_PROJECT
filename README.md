# Nike vs. Adidas Image Classification (Keras CNN)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-Deep%20Learning-FF6F00?logo=tensorflow&logoColor=white)
![Environment](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white)

A deep learning binary image classification project built with **TensorFlow/Keras** to distinguish between **Nike** and **Adidas** footwear from product images. The pipeline covers automated filename-based label extraction, grayscale image preprocessing, custom 3-block Convolutional Neural Network (CNN) training, and single-image inference.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset & Labeling Logic](#dataset--labeling-logic)
- [Data Preprocessing Pipeline](#data-preprocessing-pipeline)
- [CNN Model Architecture](#cnn-model-architecture)
- [Training & Evaluation Results](#training--evaluation-results)
- [Project Structure](#project-structure)
- [Setup & Usage](#setup--usage)
- [Limitations & Future Improvements](#limitations--future-improvements)

---

## Project Overview

Brand recognition from product imagery requires capturing distinct visual cues such as logos, stripe patterns, and shoe silhouettes. This project builds an end-to-end computer vision workflow in Google Colab that:
1. Reads **100 labeled footwear images** from `/content/train`.
2. Converts images to standardized `120 × 120` single-channel grayscale matrices.
3. Trains a sequential CNN with progressive filter depth (`16 → 32 → 64`) and dropout regularization.
4. Outputs class probability distributions (`[Nike, Adidas]`) on unseen test images (`niketest.jpg`).

---

## Dataset & Labeling Logic

The training set consists of **100 images** stored in `/content/train`, where ground-truth classes are parsed directly from filename prefixes (`img.split('_')[0]`):

| Filename Prefix | Brand Class | One-Hot Vector |
| :--- | :--- | :--- |
| `NIKE_*.jpg` | **Nike** | `[1, 0]` |
| `ADIDAS_*.jpg` | **Adidas** | `[0, 1]` |

---

## Data Preprocessing Pipeline

Each image passes through the `create_train_data()` pipeline before training:
1. **Grayscale Conversion:** Converts RGB images to single-channel luminance (`Image.convert('L')`) to reduce input dimensionality and focus on structural features.
2. **Spatial Resizing:** Resizes all images to `120 × 120` pixels using high-quality Lanczos resampling (`Image.Resampling.LANCZOS`).
3. **Array Reshaping:** Stacks images into a 4D NumPy tensor of shape `(100, 120, 120, 1)`.
4. **Shuffling:** Randomizes dataset order (`random.shuffle`) prior to batch gradient descent.

---

## CNN Model Architecture

Built using the Keras `Sequential` API for input shape `(120, 120, 1)`:

| Layer | Type | Parameters / Configuration | Activation |
| :--- | :--- | :--- | :--- |
| **Conv2D_1** | Convolutional | `16` filters, `3 × 3` kernel, `input_shape=(120, 120, 1)` | `ReLU` |
| **MaxPooling2D_1** | Pooling | `2 × 2` pool size | — |
| **Conv2D_2** | Convolutional | `32` filters, `3 × 3` kernel | `ReLU` |
| **MaxPooling2D_2** | Pooling | `2 × 2` pool size | — |
| **Conv2D_3** | Convolutional | `64` filters, `3 × 3` kernel | `ReLU` |
| **MaxPooling2D_3** | Pooling | `2 × 2` pool size | — |
| **Flatten** | Reshape | Flattens 3D feature maps to 1D vector | — |
| **Dense_1** | Fully Connected | `64` units | `ReLU` |
| **Dropout** | Regularization | `rate = 0.2` (drops 20% of neurons during training) | — |
| **Dense_2 (Output)** | Fully Connected | `2` units (`[Nike, Adidas]`) | `Softmax` |

### Compilation Settings
* **Optimizer:** `adam`
* **Loss Function:** `categorical_crossentropy`
* **Metric:** `accuracy`

---

## Training & Evaluation Results

* **Training Configuration:** `10` epochs (`batch_size=32`, 4 steps per epoch) on 100 training samples.
* **Training Performance:** Reached `100.0%` training accuracy with categorical cross-entropy loss converging to `2.777e-05` by Epoch 10.
* **Sample Inference (`niketest.jpg`):**
  * **Raw Softmax Output:** `[[0.9589293, 0.04107074]]`
  * **Predicted Class:** **Nike** (`95.89%` confidence vs. `4.11%` Adidas)

---

## Project Structure

```text
NIKE_VS_ADIDAS_DL_PROJECT/
├── NIKE_VS_ADIDAS_DL_PROJECT.ipynb   # Colab notebook containing preprocessing, model definition, training, and inference
├── train/                            # Directory of 100 labeled training images (NIKE_* and ADIDAS_*)
├── niketest.jpg                      # Unseen Nike footwear sample used for prediction testing
└── README.md                         # Comprehensive project documentation
