# Image Classifier

A CNN model that classifies images into 10 categories using the CIFAR-10 dataset.

## Categories
airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

## Features
- Convolutional Neural Network with 2 blocks
- Batch Normalization and Dropout for regularization
- Trained on CIFAR-10 dataset (60,000 images)
- Achieves ~75% test accuracy

## Tech Stack
- Python
- TensorFlow/Keras
- NumPy

## How to Run
pip install tensorflow numpy
python image_classifier.py

## Model Architecture
- Conv2D (32 filters) -> BatchNorm -> Conv2D -> MaxPool -> Dropout
- Conv2D (64 filters) -> BatchNorm -> Conv2D -> MaxPool -> Dropout
- Dense (512) -> BatchNorm -> Dropout -> Dense (10, softmax)

## Author
Meshack Otieno | https://github.com/Meshackoo
