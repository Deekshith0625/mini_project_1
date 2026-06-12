# Image Sorting Project Documentation

## Project Overview

This project is an AI-powered image quality classification system designed to automatically sort images into "good" and "bad" categories based on visual quality metrics. The system uses machine learning models to analyze images and determine their quality, with a web-based user interface for easy interaction. The project appears to be named "PhotoRank AI" and focuses on photo ranking and classification.

The project consists of multiple components:
- Data collection scripts for gathering training images
- Multiple machine learning model training scripts using different architectures
- A web application for deploying the trained models
- Evaluation and visualization tools for model performance

## Project Structure

Based on the provided files, the project has the following structure:

```
image_sorting_project/
├── app.py                    # Main Streamlit web application
├── train.py                  # TensorFlow/Keras model training (MobileNetV2)
├── yolo_train.py            # YOLOv8 classification training
├── train_model.py           # Simple DNN model training
├── download_images.py       # Data collection script
├── dataset/                 # Training data directory
│   ├── good/               # High-quality images
│   └── bad/                # Low-quality images
├── dataset_yolo/            # YOLO-formatted training data
├── output/                  # Model output directories
├── runs/                    # YOLO training logs
├── test_images/             # Test image directory
├── venv2/                   # Python virtual environment
└── Various model files (.h5, .keras, .pt)
```

## Core Components

### 1. Data Collection (`download_images.py`)

**Purpose**: Collects training data by downloading images from Bing search results.

**Libraries Used**:
- `bing_image_downloader`: A Python library for downloading images from Bing search

**Functionality**:
- Downloads "good" quality images (currently commented out in the code)
- Downloads "bad" quality images using search terms like "blurry photos"
- Saves images to organized directories for training
- Configurable download limits and filters

**Key Parameters**:
- `limit=300`: Maximum images to download per category
- `adult_filter_off=True`: Disables adult content filtering
- `force_replace=False`: Prevents overwriting existing files
- `timeout=120`: Download timeout in seconds

### 2. Machine Learning Models

#### Model 1: TensorFlow/Keras with MobileNetV2 (`train.py`)

**Framework**: TensorFlow 2.x with Keras API

**Architecture**:
- **Base Model**: MobileNetV2 (pre-trained on ImageNet)
- **Input Size**: 224x224 pixels
- **Output**: Binary classification (sigmoid activation)
- **Layers**:
  - Data augmentation (random flip, rotation, zoom, contrast)
  - MobileNetV2 feature extractor (frozen weights)
  - Global average pooling
  - Batch normalization
  - Dense layer (64 units, ReLU)
  - Dropout (0.6 rate)
  - Output layer (1 unit, sigmoid)

**Training Configuration**:
- **Batch Size**: 16
- **Optimizer**: Adam (learning rate: 0.00005)
- **Loss Function**: Binary cross-entropy
- **Metrics**: Accuracy, Precision, Recall
- **Callbacks**:
  - Early stopping (patience: 3, monitor: val_loss)
  - Learning rate reduction (factor: 0.3, patience: 2, min_lr: 1e-6)
- **Epochs**: Up to 20 (early stopping may terminate earlier)

**Data Processing**:
- Image resizing to 224x224
- Normalization (divide by 255)
- Train/validation split (80/20)
- Data augmentation for training robustness

**Evaluation**:
- Confusion matrix
- Classification report
- Training/validation curves for accuracy, loss, precision, recall
- Prediction threshold: 0.6 (instead of default 0.5)

**Output**: Saves model as "improved_model_final.h5"

#### Model 2: YOLOv8 Classification (`yolo_train.py`)

**Framework**: Ultralytics YOLOv8

**Architecture**:
- **Base Model**: yolov8n-cls.pt (YOLOv8 nano classification model)
- **Input Size**: 224x224 pixels
- **Task**: Image classification (binary)

**Training Configuration**:
- **Dataset**: "dataset_yolo" (YOLO format with train/val splits)
- **Epochs**: 10
- **Image Size**: 224x224

**Evaluation**:
- Built-in YOLO validation metrics
- Custom metrics calculation using scikit-learn
- Confusion matrix
- Classification report
- Training curves from YOLO logs (accuracy, precision, recall)

**Output**: Trained model saved in runs/classify/train/weights/

#### Model 3: Simple Deep Neural Network (`train_model.py`)

**Framework**: TensorFlow/Keras

**Architecture**:
- **Input**: Flattened 224x224x3 images
- **Layers**:
  - Dense (512 units, ReLU) + Dropout (0.5)
  - Dense (256 units, ReLU) + Dropout (0.5)
  - Dense (128 units, ReLU)
  - Output (1 unit, sigmoid)
- **Total Parameters**: Relatively small compared to transfer learning models

**Training Configuration**:
- **Batch Size**: 32
- **Epochs**: 10
- **Optimizer**: Adam (default learning rate)
- **Loss**: Binary cross-entropy
- **Metrics**: Accuracy, Precision, Recall

**Data Processing**:
- Image resizing to 224x224
- Normalization
- Uses "dataset_yolo" directory structure

**Evaluation**:
- Manual prediction on train/val sets
- Accuracy, precision, recall calculations
- Confusion matrix
- Classification report
- Single image testing functionality

**Output**: Saves model as "dnn_model.h5"

### 3. Web Application (`app.py`)

**Framework**: Streamlit

**Purpose**: Web-based interface for the PhotoRank AI application

**Key Components**:
- **Face Recognition**: Uses DeepFace library with FaceNet model
- **Model Loading**: Loads the trained Keras model ("improved_model_final.h5")
- **UI Configuration**:
  - Page title: "PhotoRank AI"
  - Icon: "◈"
  - Layout: Wide
  - Sidebar: Expanded

**Libraries Used**:
- `streamlit`: Web app framework
- `deepface`: Face recognition and analysis
- `tensorflow`: Model loading

**Features** (inferred from code):
- Model preloading for performance
- Custom CSS styling (warm parchment & brown theme)
- Image quality classification interface

## Libraries and Dependencies

### Core Machine Learning Libraries

1. **TensorFlow** (>= 2.10.0)
   - Deep learning framework
   - Used for: Model building, training, evaluation
   - Includes Keras API for high-level model construction

2. **Ultralytics YOLO** (ultralytics package)
   - YOLOv8 implementation
   - Used for: Advanced classification training
   - Provides pre-trained models and training utilities

3. **DeepFace**
   - Face recognition and analysis library
   - Used for: Face detection in the web app
   - Pre-loads FaceNet model

### Data Processing and Visualization

4. **NumPy**
   - Numerical computing
   - Used for: Array operations, data manipulation

5. **Pandas**
   - Data manipulation and analysis
   - Used for: Reading training logs (YOLO results.csv)

6. **Matplotlib**
   - Plotting and visualization
   - Used for: Training curves, confusion matrices

7. **Scikit-learn**
   - Machine learning utilities
   - Used for: Metrics calculation, confusion matrix, classification reports

### Web Framework

8. **Streamlit**
   - Web application framework
   - Used for: Building the user interface

### Data Collection

9. **bing-image-downloader**
   - Image downloading utility
   - Used for: Collecting training data from Bing search

### Additional Dependencies

- **Keras Preprocessing**: Image data loading and preprocessing
- **absl-py**: Abseil Python libraries (used by TensorFlow)
- **protobuf**: Protocol buffers (used by TensorFlow)
- **grpcio**: gRPC framework (used by TensorFlow)
- **h5py**: HDF5 file format support (for saving Keras models)
- **certifi, charset-normalizer, idna**: HTTP libraries
- **cryptography, cffi**: Security and C extensions
- **flatbuffers**: FlatBuffers serialization
- **gast**: Python AST manipulation
- **google-auth**: Authentication libraries
- **typing-extensions**: Type hints extensions
- **six**: Python 2/3 compatibility

## Installation Requirements

### Python Environment

- **Python Version**: 3.10 (based on virtual environment structure)
- **Virtual Environment**: venv2/ (managed with virtualenv or venv)
- **Package Manager**: pip (requirements.txt in venv2/)

### Required Installations

To run this project, you need to install the following packages:

```bash
# Core ML frameworks
pip install tensorflow
pip install ultralytics
pip install deepface

# Data processing
pip install numpy
pip install pandas
pip install scikit-learn
pip install matplotlib

# Web framework
pip install streamlit

# Data collection
pip install bing-image-downloader
```

### System Requirements

- **Operating System**: Windows (based on PowerShell usage)
- **RAM**: At least 8GB recommended for model training
- **GPU**: NVIDIA GPU with CUDA support (optional, for faster training)
- **Storage**: Sufficient space for image datasets and model files

### Virtual Environment Setup

The project uses a virtual environment located in `venv2/`. To activate:

```powershell
# Windows PowerShell
& venv2/Scripts/Activate.ps1
```

## Model Training Workflow

1. **Data Collection**:
   - Run `download_images.py` to collect images
   - Organize images into "good" and "bad" folders

2. **Data Preparation**:
   - Split data into train/validation sets
   - Format data for different model requirements (Keras vs YOLO)

3. **Model Training**:
   - Choose appropriate training script based on model type
   - Monitor training progress and metrics
   - Adjust hyperparameters as needed

4. **Model Evaluation**:
   - Review confusion matrices and classification reports
   - Analyze training curves for overfitting/underfitting
   - Compare different model performances

5. **Model Deployment**:
   - Save trained models
   - Integrate into web application

## Usage Instructions

### Training Models

1. **TensorFlow Model**:
   ```bash
   python train.py
   ```

2. **YOLO Model**:
   ```bash
   python yolo_train.py
   ```

3. **Simple DNN Model**:
   ```bash
   python train_model.py
   ```

### Running the Web Application

```bash
streamlit run app.py
```

### Data Collection

```bash
python download_images.py
```

## Model Performance Metrics

The project evaluates models using several key metrics:

- **Accuracy**: Overall correct predictions
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed breakdown of prediction results

## Project Architecture Decisions

1. **Multiple Models**: The project implements three different approaches:
   - Transfer learning with MobileNetV2 (best performance)
   - YOLOv8 classification (modern architecture)
   - Custom DNN (baseline comparison)

2. **Data Augmentation**: Used to increase training data diversity and prevent overfitting

3. **Early Stopping and LR Scheduling**: Prevents overfitting and optimizes training

4. **Threshold Adjustment**: Uses 0.6 instead of 0.5 for binary classification to adjust sensitivity

5. **Web Interface**: Streamlit chosen for rapid prototyping and deployment

## Future Improvements

Based on the code structure, potential enhancements could include:

- More sophisticated data augmentation
- Ensemble model combining multiple approaches
- Real-time model updates
- Batch processing capabilities
- Advanced UI features (drag-and-drop, batch upload)
- Model comparison dashboard
- API endpoints for integration

## Troubleshooting

Common issues and solutions:

1. **Import Errors**: Ensure all packages are installed in the virtual environment
2. **CUDA Errors**: Install CUDA toolkit and cuDNN for GPU acceleration
3. **Memory Issues**: Reduce batch size or use smaller models
4. **Data Loading Errors**: Verify dataset directory structure
5. **Model Loading Errors**: Ensure model files exist and are compatible

This documentation provides a comprehensive overview of the image sorting project, covering all aspects from data collection to deployment. The project demonstrates a complete machine learning pipeline for image quality assessment using modern deep learning techniques.