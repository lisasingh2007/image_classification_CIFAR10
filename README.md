# Image Classification using CNN (CIFAR-10)

This project implements a Convolutional Neural Network (CNN) using TensorFlow/Keras to classify images from the CIFAR-10 dataset into 10 categories such as airplanes, cars, cats, and dogs.

It also includes a baseline Artificial Neural Network (ANN) model for comparison.

---

## Project Overview

- Dataset: CIFAR-10 (60,000 colour images, 32×32 pixels)
- Task: Multi-class image classification (10 classes)
- Models Used:
  - Artificial Neural Network (ANN) — baseline
  - Convolutional Neural Network (CNN) — main model
- Framework: TensorFlow / Keras

---

## Classes in Dataset

The model classifies images into the following categories:

- Airplane   
- Automobile  
- Bird   
- Cat   
- Deer  
- Dog   
- Frog   
- Horse   
- Ship 
- Truck   

---

##  Model Architecture

###  ANN (Baseline Model)
- Flatten layer (32×32×3 → 1D vector)
- Dense layer (3000 neurons, ReLU)
- Dense layer (1000 neurons, ReLU)
- Output layer (10 neurons, Softmax)

###  CNN (Main Model)
- Conv2D (32 filters, 3×3 kernel, ReLU)
- MaxPooling (2×2)
- Conv2D (64 filters, 3×3 kernel, ReLU)
- MaxPooling (2×2)
- Flatten layer
- Dense layer (64 neurons, ReLU)
- Output layer (10 neurons, Softmax)

---

## Workflow

1. Load CIFAR-10 dataset
2. Reshape labels into 1D format
3. Normalize pixel values (0–255 → 0–1)
4. Build ANN and CNN models
5. Train models on training data
6. Evaluate performance on test data
7. Make predictions on unseen images
8. Visualize sample predictions

---

## Results

- CNN significantly outperforms ANN due to better feature extraction
- CNN achieves strong accuracy on test images after training
- ANN serves as a baseline for comparison

---

## Technologies Used

- Python 
- TensorFlow / Keras 
- NumPy 
- Matplotlib 

---
