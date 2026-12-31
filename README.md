# BoneGuard – Bone Fracture Detection System

## 1. Project Overview

BoneGuard is an AI-based bone fracture image classification system. It analyzes X-ray images and predicts whether a bone fracture is present or not.

The project uses three deep learning models:
- CNN
- VGG16
- ResNet50

## 2. Features

- Upload an X-ray image.
- Select a trained deep learning model.
- Predict whether the image shows a fracture or not.
- Display prediction results through a Streamlit web application.

## 3. Technologies Used

- Python
- TensorFlow / Keras
- Streamlit
- NumPy
- Pillow
- Pandas
- Matplotlib
- Scikit-learn

## 4. Project Structure

```text
Boneguard_final/
│
├── app/
│   └── app.py
│
├── models/
│   ├── best_cnn.keras
│   ├── best_vgg16.keras
│   └── best_resnet50.keras
│
├── results/
│
├── src/
│
├── requirements.txt
└── README.md
```

## 5. Installation

Install the required Python libraries:

```bash
python -m pip install -r requirements.txt
```

## 6. Run the Application

Run the following command in the project directory:

```bash
streamlit run app/app.py
```

The application will open in your web browser.

## 7. Dataset

The dataset was used for training and evaluating the deep learning models.

**Note:** The dataset is not included in this final application folder because the trained models are already saved. The dataset is required if the models need to be retrained.

