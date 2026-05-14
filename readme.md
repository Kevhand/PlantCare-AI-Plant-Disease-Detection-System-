# Plant Disease Detection System

An AI-powered web application that detects plant diseases from leaf images using Deep Learning and Computer Vision.

This project uses a pretrained ResNet18 CNN model with Transfer Learning for image classification and integrates the trained model into a Django web application for real-time predictions.

---

# Features

* Upload plant leaf images through a web interface
* Predict plant disease using a trained CNN model
* Display prediction confidence score
* Transfer learning using pretrained ResNet18
* Image preprocessing and normalization pipeline
* Django backend integration
* PyTorch-based inference pipeline

---

# Tech Stack

## Deep Learning

* Python
* PyTorch
* Torchvision
* Transfer Learning
* ResNet18

## Web Development

* Django
* HTML
* CSS

## Image Processing

* Pillow (PIL)

---

# Dataset

This project uses the PlantVillage dataset.

Dataset Source:
[https://www.kaggle.com/datasets/emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease)

The dataset contains images of healthy and diseased plant leaves across multiple categories.

---

# Model Architecture

The model uses:

* Pretrained ResNet18 backbone
* Frozen feature extraction layers
* Custom fully connected classification layer

Transfer learning was used to improve training efficiency and performance.

---

# Image Preprocessing

The following preprocessing steps are applied:

* Resize to 224x224
* Convert image to tensor
* Normalize using ImageNet mean and standard deviation

Training augmentations included:

* Random Horizontal Flip
* Random Rotation

---

# Project Structure

```bash
PlantDiseaseDetection/
│
├── model/
│   └── plant_village_cnn.pth
│
├── plant/
│   ├── views.py
│   ├── utils.py
│   ├── cnn_model.py
│   ├── urls.py
│   └── templates/
│
├── static/
│
├── manage.py
├── requirements.txt
└── README.md
```

---

# How It Works

```text
Leaf Image
    ↓
Image Preprocessing
    ↓
ResNet18 CNN Model
    ↓
Disease Prediction
    ↓
Confidence Score
    ↓
Result Displayed In Django Web App
```

---

# Installation

## Clone Repository

```bash
git clone <your-github-repo-link>
cd PlantDiseaseDetection
```

---

# Create Virtual Environment

```bash
python -m venv venv
```

Activate environment:

## Windows

```bash
venv\Scripts\activate
```

## Linux/Mac

```bash
source venv/bin/activate
```

---

# Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Run Django Server

```bash
python manage.py runserver
```

---

# Model Training

The model was trained using:

* Transfer Learning
* ResNet18 pretrained on ImageNet
* CrossEntropyLoss
* Adam Optimizer

The final fully connected layer was modified for plant disease classification.

---

# Results

The model achieved approximately:

```text
91% Test Accuracy
```

on the PlantVillage dataset.

---

# Future Improvements

* Better UI/UX
* Deploy online
* Add Grad-CAM visualization
* Improve real-world robustness
* Add disease treatment suggestions
* Support more plant categories
* Add API endpoints

---

# Learning Outcomes

This project helped in understanding:

* CNNs and Transfer Learning
* PyTorch training pipelines
* Image preprocessing
* Model inference pipelines
* Django + AI integration
* AI deployment workflow
* Real-world model debugging

---

# Author

Yash Singh

AI/ML and Full Stack Development Enthusiast
