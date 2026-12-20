# Image Classification CNN - Academic / Practice Project

> B.Tech final-year level practice project for learning deep learning. Trained/evaluated on public sample datasets only.

## Overview
A convolutional neural network that classifies images into categories, built to understand convolution, pooling, augmentation and evaluation.

## Problem
Manual image categorisation does not scale. CNNs learn visual features automatically for tasks like product, animal or defect classification.

## Features
- CIFAR-10 dataset loading and normalisation
- Data augmentation: flips, shifts and rotations
- CNN with convolution, ReLU, max-pooling, dropout and dense layers
- Training/validation accuracy and loss tracking
- Confusion-matrix evaluation concept
- Prediction on a single image

## Tech stack
Python, TensorFlow, Keras, NumPy, matplotlib

## Architecture
Images (32x32x3) -> Conv/ReLU/MaxPool blocks -> dropout -> flatten -> dense layers -> softmax over 10 classes. train.py contains the starter model.

## Setup
1. Clone the repository.
2. Install dependencies: pip install tensorflow numpy matplotlib
3. Run: python train.py
4. CIFAR-10 downloads automatically on first run; training is faster on GPU/Colab.

## Future scope
- Transfer learning with ResNet/MobileNet
- Deploy as a FastAPI image-upload service
- Grad-CAM visual explanations
