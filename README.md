# 🌊 Attention-Based Deep Learning for Coral Bleaching Detection and Health Risk Assessment

## 📖 Overview
Coral reefs are vital marine ecosystems but are increasingly threatened by bleaching caused by rising sea temperatures, pollution, and environmental stress. Traditional monitoring methods are expensive, time-consuming, and difficult to scale.

This project presents an Attention-Based EfficientNet-B0 deep learning framework for automatic coral bleaching detection, severity estimation, and health risk assessment using underwater coral images.

---

## 🎯 Problem Statement
Develop an automated system capable of:
- 🔍 Detecting coral bleaching from underwater images
- 📍 Identifying affected coral regions
- 📊 Estimating bleaching severity
- ⚠️ Assessing coral health risk levels

---

## 🗂️ Dataset

**Dataset:** NOAA-PIFSC-ESD Coral Bleaching Dataset

**Source:**
https://huggingface.co/datasets/NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset

### 📈 Dataset Size
- 📸 10,419 underwater coral images
- 🟢 Healthy Coral (CORAL)
- ⚪ Bleached Coral (CORAL_BL)

---

## 🛠️ Technologies Used

- 🐍 Python
- 🤖 TensorFlow / Keras
- 🧠 EfficientNet-B0
- 🔄 Transfer Learning
- 👁️ OpenCV
- 🔢 NumPy
- 📉 Matplotlib
- 📊 Scikit-Learn

---

## ⚙️ Methodology

### 🖼️ Data Preprocessing
- Image resizing (224×224)
- Normalization
- Data augmentation
  - Rotation
  - Flip
  - Zoom

### 🧠 Model Development
- EfficientNet-B0 pretrained on ImageNet
- Attention Mechanism
- Global Average Pooling
- Dense Layer
- Dropout Regularization
- Softmax Classification

### 🚨 Risk Assessment
The system calculates bleaching severity and classifies coral health into:
- 🟢 Low Risk
- 🟡 Moderate Risk
- 🔴 High Risk

---

## 🔄 Workflow

1. 📥 Data Collection
2. 🧹 Image Preprocessing
3. 🔄 Data Augmentation
4. 🔍 Feature Extraction
5. 🧠 Attention-Based EfficientNet-B0
6. 📊 Coral Classification
7. 📈 Bleaching Severity Estimation
8. 🚨 Health Risk Assessment

---

## 📊 Results

| Metric | Score |
|----------|----------|
| Accuracy | 90.54% |
| Precision | 88.39% |
| Recall | 86.29% |
| F1-Score | 87.33% |

✅ The proposed model outperformed conventional CNN-based approaches in coral bleaching classification.

---

## 📁 Project Structure

```text
coral-bleaching-detection/
│
├── best_model.pth
├── dataset_download.py
├── dataset_pipeline.py
├── interface.py
├── model.py
├── train.py
├── train2.py
│
├── __pycache__/
│
├── research_paper.pdf
├── presentation.pptx
└── README.md
```

---

## 🚀Future Enhancements

- 🌐 Real-time underwater coral monitoring
- 🎯 Coral segmentation using U-Net
- 📊 Web dashboard for marine researchers
- ☁️ Deployment on cloud platforms

---
## 📜License

This project is developed for research purposes.
