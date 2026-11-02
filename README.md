
# 🌊 CoralGuard: Attention-Based Deep Learning for Coral Bleaching Detection & Health Risk Assessment

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg?logo=streamlit)](https://streamlit.io/)
[![Model](https://img.shields.io/badge/Model-EfficientNet--B0-green.svg)](#-model-architecture)
[![Accuracy](https://img.shields.io/badge/Accuracy-90.54%25-brightgreen.svg)](#-model-performance)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

<p align="center">
  <a href="https://mind-selling-princeton-planner.trycloudflare.com">
    <img src="https://img.shields.io/badge/🚀_LIVE_DEMO-Open_CoralGuard-brightgreen?style=for-the-badge" alt="Live Demo">
  </a>
</p>

---

## 📖 Overview

Coral reefs are among the most important marine ecosystems, supporting approximately 25% of all marine life. However, increasing ocean temperatures, climate change, and marine heatwaves are causing widespread coral bleaching.

Traditional underwater coral monitoring methods require extensive manual inspection and expert involvement, making large-scale monitoring time-consuming and expensive.

**CoralGuard** is an attention-based deep learning framework designed to automate coral bleaching detection and ecological health risk assessment using underwater coral images.

The system integrates an **EfficientNet-B0 architecture with a Squeeze-and-Excitation (SE) attention mechanism** to classify coral images into healthy and bleached categories.

It also provides bleaching probability analysis, severity estimation, and ecological risk classification through an interactive Streamlit dashboard.

## 🚀 Live Demo

🌐 **Live Application:**  
https://mind-selling-princeton-planner.trycloudflare.com

💻 **GitHub Repository:**  
https://github.com/saivikasravuru/coral-bleaching-detection

*Note: The live application uses a Cloudflare temporary tunnel. Availability depends on the tunnel session.*

---

## ✨ Key Features

- 🧠 **Attention-Based Deep Learning:** EfficientNet-B0 combined with Squeeze-and-Excitation attention.
- 🪸 **Coral Classification:** Identifies healthy and bleached coral images.
- 📊 **Prediction Probabilities:** Displays confidence scores for each predicted class.
- 🌡️ **Health Risk Assessment:** Categorizes coral health into Low, Moderate, and High risk.
- 🌐 **Interactive Dashboard:** Streamlit-based web interface.
- 📤 **Image Upload:** Supports uploading underwater coral images.
- 📁 **Batch Processing:** Supports multiple-image analysis if enabled in the application.
- 📈 **Visual Analysis:** Displays prediction results and confidence information.
- 🌍 **Conservation Support:** Helps support coral reef monitoring and environmental awareness.

---

## 🏗️ Model Architecture

CoralGuard uses an attention-enhanced EfficientNet-B0 model for image classification.

### Architecture Components

1. **Input Layer**
   - Accepts underwater coral reef images.
   - Resizes images to 224 × 224 pixels.
   - Normalizes pixel values.

2. **EfficientNet-B0 Backbone**
   - Uses transfer learning with ImageNet-pretrained weights.
   - Extracts important visual features.
   - Learns coral texture, color, and structural patterns.

3. **Squeeze-and-Excitation Attention**
   - Learns channel-wise feature importance.
   - Emphasizes informative features.
   - Suppresses less relevant feature responses.

4. **Global Average Pooling**
   - Reduces spatial dimensions.
   - Produces compact feature representations.

5. **Fully Connected Layer**
   - Dense layer with 128 neurons.
   - ReLU activation.
   - Dropout of 0.25 to reduce overfitting.

6. **Output Layer**
   - Softmax activation.
   - Two output classes:
     - CORAL – Healthy Coral
     - CORAL_BL – Bleached Coral

### Model Workflow

```text
Underwater Coral Image
          |
          v
 Image Preprocessing
   (224 x 224)
          |
          v
 EfficientNet-B0
          |
          v
 Squeeze-and-Excitation
   Attention Mechanism
          |
          v
 Global Average Pooling
          |
          v
 Dense Layer (128)
          |
          v
 Dropout (0.25)
          |
          v
 Softmax Classification
          |
          v
 Healthy / Bleached
          |
          v
 Health Risk Assessment
```

---

## 📂 Dataset Information

The project uses the **NOAA-PIFSC-ESD Coral Bleaching Dataset**.

### Dataset Details

| Parameter | Description |
|---|---|
| Dataset | NOAA-PIFSC-ESD Coral Bleaching Dataset |
| Total Images | Approximately 10,419 |
| Image Size | 224 × 224 |
| Task | Binary Image Classification |
| Class 1 | CORAL (Healthy) |
| Class 2 | CORAL_BL (Bleached) |

### Data Preprocessing

- Image resizing.
- Image normalization.
- Rotation augmentation.
- Horizontal and vertical flipping.
- Zoom augmentation.
- Color jittering.

Data augmentation helps improve model generalization and robustness to underwater image variations.

---

## 📊 Model Performance

The attention-based EfficientNet-B0 model achieved the following evaluation results:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 90.54% |
| Precision | 88.39% |
| Recall | 86.29% |
| F1-Score | 87.33% |

### Performance Highlights

- Achieved 90.54% classification accuracy.
- Uses transfer learning for improved feature extraction.
- Attention mechanism helps focus on relevant image features.
- Evaluates coral images for healthy and bleached conditions.

*Note: Reported results are based on the project's model evaluation.*

---

## 🌡️ Coral Health Risk Assessment

CoralGuard provides a three-level risk assessment based on the predicted bleaching probability.

| Risk Level | Bleaching Probability | Interpretation |
|---|---|---|
| 🟢 Low | Below 40% | Lower predicted bleaching probability |
| 🟡 Moderate | 40% – 70% | Potential bleaching stress |
| 🔴 High | Above 70% | Higher predicted bleaching probability |

The risk categories provide an initial indication of potential coral bleaching conditions and can help prioritize further monitoring.

*These thresholds are project-defined indicators and should not be treated as validated ecological diagnostic standards.*

---

## 🖥️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Model Architecture | EfficientNet-B0 |
| Attention Mechanism | Squeeze-and-Excitation |
| Image Processing | OpenCV, PIL |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Web Framework | Streamlit |
| Version Control | Git, GitHub |
| Deployment | Cloudflare Tunnel |

---

## 📁 Project Structure

```text
coral-bleaching-detection/
│
├── app.py
├── interface.py
├── model.py
├── train.py
├── requirements.txt
├── README.md
├── LICENSE
│
├── models/
│   └── best_model.pth
│
├── dataset/
│   ├── CORAL/
│   └── CORAL_BL/
│
├── utils/
│   ├── preprocessing.py
│   └── prediction.py
│
├── assets/
│   └── screenshots/
│
└── results/
    └── evaluation_results/
```

*The structure above is a suggested organization. Adjust filenames and folders to match the actual repository.*

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/saivikasravuru/coral-bleaching-detection.git
```

### 2. Navigate to the Project Directory

```bash
cd coral-bleaching-detection
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

Open the local application in your browser:

```text
http://localhost:8501
```

*Use the actual Streamlit entry-point filename if it differs from app.py.*

---

## 🧪 Model Training

The model training pipeline consists of:

1. Loading the coral bleaching dataset.
2. Performing image preprocessing and augmentation.
3. Loading pretrained EfficientNet-B0 weights.
4. Integrating the attention mechanism.
5. Training the classification layers.
6. Evaluating the model using accuracy, precision, recall, and F1-score.
7. Saving the trained model weights.

The trained model is saved as:

```text
best_model.pth
```

---

## 🔮 Future Enhancements

- Real-time coral reef monitoring.
- Integration with underwater camera systems.
- Advanced coral bleaching severity segmentation.
- Geographical coral health mapping.
- Integration with satellite-based environmental information.
- Improved model explainability using Grad-CAM.
- Deployment on a scalable cloud platform.
- Integration with ocean temperature datasets for environmental analysis.

---

## 🌍 Sustainable Development Goals (SDGs)

This project supports the following United Nations Sustainable Development Goals:

### SDG 14 – Life Below Water
Supports the protection and conservation of marine ecosystems by improving coral bleaching detection.

### SDG 13 – Climate Action
Contributes to climate change awareness by identifying potential coral bleaching conditions associated with environmental stress.

---

## 👨‍💻 Author

**Sai Vikas Ravuru**

B.Tech – Computer Science and Engineering (Data Science)  
SRM Institute of Science and Technology, Chennai

- GitHub: https://github.com/saivikasravuru
- LinkedIn: https://linkedin.com/in/sai-vikas-ravuru

---

## 📜 License

This project is licensed under the MIT License.

See the [LICENSE](LICENSE) file for more details.

---

## ⭐ Acknowledgements

- NOAA-PIFSC-ESD for coral bleaching dataset resources.
- PyTorch for deep learning framework support.
- EfficientNet research and ImageNet pretrained model resources.
- Streamlit for interactive web application development.

---

<p align="center">
  <b>🌊 CoralGuard – Protecting Coral Reefs Through Artificial Intelligence</b>
  <br>
  <i>AI-powered detection for a healthier marine ecosystem.</i>
</p>
