# Fashion MNIST Image Classification Project

## 📋 Project Overview

This project implements a deep learning model for classifying fashion images from the Fashion-MNIST dataset. It uses a Convolutional Neural Network (CNN) built with TensorFlow/Keras to recognize 10 different fashion categories.

---

## 📊 Dataset: Fashion-MNIST

| Property | Value |
|----------|-------|
| **Training Samples** | 60,000 images |
| **Test Samples** | 10,000 images |
| **Image Size** | 28×28 pixels |
| **Channels** | 1 (Grayscale) |
| **Classes** | 10 |

### Class Labels

| Index | Category |
|-------|----------|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

---

## 🧠 Model Architecture

The model is a **Sequential CNN** with the following structure:

```
┌─────────────────────────────────────────────────────────────┐
│                    CNN Architecture                         │
├─────────────────────────────────────────────────────────────┤
│  Layer 1: Conv2D(32 filters, 3×3) + BatchNorm + MaxPool   │
│  → ReLU Activation, Same Padding, Dropout(0.25)           │
├─────────────────────────────────────────────────────────────┤
│  Layer 2: Conv2D(64 filters, 3×3) + BatchNorm + MaxPool   │
│  → ReLU Activation, Same Padding, Dropout(0.25)            │
├─────────────────────────────────────────────────────────────┤
│  Layer 3: Flatten()                                        │
├─────────────────────────────────────────────────────────────┤
│  Layer 4: Dense(128) + BatchNorm + Dropout(0.5)            │
│  → ReLU Activation                                         │
├─────────────────────────────────────────────────────────────┤
│  Output: Dense(10) + Softmax Activation                     │
└─────────────────────────────────────────────────────────────┘
```

### Layer Details

| Layer | Output Shape | Parameters |
|-------|---------------|-------------|
| Input | (28, 28, 1) | 0 |
| Conv2D + BatchNorm + MaxPool + Dropout | (14, 14, 32) | ~1,000 |
| Conv2D + BatchNorm + MaxPool + Dropout | (7, 7, 64) | ~18,500 |
| Flatten | (3136) | 0 |
| Dense + BatchNorm + Dropout | (128) | ~401,500 |
| Dense (Output) | (10) | ~1,290 |

**Total Parameters:** ~421,000+

---

## ⚙️ Configuration

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| **Optimizer** | Adam |
| **Loss Function** | Sparse Categorical Crossentropy |
| **Metrics** | Accuracy |
| **Batch Size** | 64 |
| **Epochs** | 25 |
| **Validation Split** | 10% |

### Data Augmentation

The model uses `ImageDataGenerator` with the following augmentations:

- **Rotation Range:** 10 degrees
- **Width Shift:** 10%
- **Height Shift:** 10%
- **Horizontal Flip:** True

### Regularization

| Technique | Rate |
|-----------|------|
| Dropout (Conv layers) | 0.25 |
| Dropout (Dense layer) | 0.5 |
| Early Stopping | patience=5 |

---

## 🔄 Data Preprocessing

### Training Data Pipeline

```python
# 1. Load Fashion-MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

# 2. Reshape to add channel dimension
x_train = x_train.reshape((-1, 28, 28, 1))

# 3. Normalize pixel values to [0, 1]
x_train = x_train.astype('float32') / 255.0
```

### Prediction Data Pipeline (Execution.py)

```
Original RGB Image
       ↓
   Convert to Grayscale
       ↓
   Pad to Square (preserve aspect ratio)
       ↓
   Resize to 28×28
       ↓
   Normalize (divide by 255)
       ↓
   Invert colors (optional, default=True)
       ↓
   Reshape to (1, 28, 28, 1)
       ↓
   Model Prediction
```

---

## 🚀 How to Run

### 1. Train the Model

Run `Model.py` to train and save the model:

```bash
python Model.py
```

This will:
- Load Fashion-MNIST dataset
- Train the CNN model for up to 25 epochs
- Evaluate on test set
- Save model as `fashion_mnist_model.keras`

### 2. Make Predictions

Run `Execution.py` to predict on a custom image:

```bash
python Execution.py
```

When prompted, enter the path to an image file:

```
Enter image path: path/to/your/image.jpg
```

The program will display:
1. Original RGB image
2. Grayscale conversion
3. Resized to 28×28
4. Normalized model input
5. Prediction result with confidence percentage

---

## 📁 File Structure

```
ML/
├── Model.py                  # Model definition & training
├── Execution.py             # Prediction & visualization
└── fashion_mnist_model.keras # Saved trained model
```

---

## 📈 Expected Performance

| Metric | Typical Value |
|--------|---------------|
| Training Accuracy | ~95% |
| Validation Accuracy | ~91-93% |
| Test Accuracy | ~90-92% |

---

## 🔧 Dependencies

```
tensorflow>=2.10.0
numpy
matplotlib
Pillow (PIL)
```

Install dependencies:

```bash
pip install tensorflow numpy matplotlib pillow
```

---

## 💡 Key Features

1. **Batch Normalization** - Stabilizes training by normalizing activations
2. **Dropout Regularization** - Prevents overfitting
3. **Data Augmentation** - Improves generalization
4. **Early Stopping** - Prevents overfitting by stopping when validation loss stops improving
5. **Visual Prediction Pipeline** - Shows step-by-step image processing

---

## 🎯 Usage Example

```python
# Load and use the model
import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model('fashion_mnist_model.keras')

# Prepare image (28x28 grayscale, normalized)
img = np.array([...]) / 255.0
img = img.reshape(1, 28, 28, 1)

# Predict
prediction = model.predict(img)
class_index = np.argmax(prediction)
confidence = np.max(prediction) * 100
```

---

## 📝 Notes

- The model expects grayscale 28×28 images
- Pixel values should be normalized to [0, 1]
- Color inversion is applied by default (white background → black)
- The model achieves ~90%+ accuracy on the Fashion-MNIST test set
