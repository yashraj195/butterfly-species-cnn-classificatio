# Butterfly Species Classification using a CNN

A Convolutional Neural Network (CNN) built with TensorFlow/Keras that classifies butterfly photos into **75 species**.

## Overview

The notebook loads butterfly images from disk, resizes them, trains a small CNN from scratch, keeps the best checkpoint during training, and then predicts the species of the unlabeled test images and of a single new image.

## Dataset

- **Source:** Kaggle butterfly image classification dataset (see [data/README.md](data/README.md)).
- **Training set:** 6,499 labelled images (`Training_set.csv` + `train/` folder), 75 species, with 71 to 131 images per species.
- **Test set:** 2,786 images (`Testing_set.csv` + `test/` folder). The test set has **no labels**, so test accuracy cannot be calculated; the validation score below is the only measured result.

## Workflow

1. **Load** the label files and look at the 75 species and their image counts.
2. **Encode** the species names to numbers with `LabelEncoder`.
3. **Load the images** with OpenCV, convert BGR to RGB, resize to **32 × 32** and scale pixel values to 0–1.
4. **Split** the training data: 5,199 images for training and 1,300 for validation.
5. **Build the CNN:**
   - 3 × (Conv2D with 16, 32, 64 filters, kernel size 2, ReLU) each followed by MaxPooling
   - Dropout 0.3, Flatten, Dense 500 (ReLU), Dropout 0.4
   - Dense 75 with softmax output
   - 560,619 parameters in total
6. **Train:** Adam optimizer, `sparse_categorical_crossentropy` loss, batch size 32, 15 epochs; `ModelCheckpoint` saves the best model by validation loss.
7. **Predict** the species of the test images, and of single images, using `le.inverse_transform` to turn class numbers back into names.

## Results

| Epoch | Train accuracy | Validation accuracy | Validation loss |
|---|---|---|---|
| 1 | 5.1% | 12.5% | 3.45 |
| 5 | 43.8% | 45.7% | 1.95 |
| 10 | 62.0% | 53.6% | 1.62 |
| 15 (best) | 72.8% | **57.5%** | **1.51** |

- The final **validation accuracy is 57.5%**, far above the roughly 1.3% expected from random guessing across 75 species.
- Validation loss was still falling at epoch 15, so the model had not finished learning.
- The gap between training accuracy (72.8%) and validation accuracy (57.5%) is growing, which is a sign of overfitting.
- Sample inference on one test image (`Image_1017.jpg`): predicted *Clouded Sulphur* with 69% confidence.

## Tech Stack

Python 3 · TensorFlow / Keras · OpenCV · NumPy · pandas · scikit-learn · Jupyter / Google Colab (GPU)

## Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/yashraj195/butterfly-species-cnn-classification.git
cd butterfly-species-cnn-classification

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset to data/ (see data/README.md)

# 5. Launch the notebook
jupyter notebook notebooks/CNN_Butterfly_Classification.ipynb
```

> **Note:** The notebook was written in Google Colab (GPU) and reads files from Google Drive
> (`/content/drive/MyDrive/archive (4)/...`). To run it locally, change the paths to
> `../data/Training_set.csv`, `../data/Testing_set.csv`, `../data/train` and `../data/test`, and remove the `%cd` and Drive-mount cells. A GPU is recommended for training.

## Project Structure

```
butterfly-species-cnn-classification/
├── notebooks/
│   └── CNN_Butterfly_Classification.ipynb
├── data/
│   └── README.md          # how to get and place the dataset
├── requirements.txt
├── .gitignore
└── README.md
```

## Possible Improvements

- **Use larger images.** 32 × 32 removes most of the fine wing patterns that separate species. Try 128 × 128 or 224 × 224, using a `tf.data` pipeline so the images are not all held in memory.
- **Use transfer learning.** A pretrained model such as MobileNetV2, EfficientNetB0 or ResNet50 usually gives a large gain over a small CNN trained from scratch on about 5,000 images.
- **Add data augmentation** (flip, rotation, zoom) to reduce overfitting.
- **Train with `EarlyStopping` and `ReduceLROnPlateau`** instead of a fixed 15 epochs, and predict with the best saved weights (the notebook currently predicts with the last-epoch model).
- **Evaluate in more detail:** use a stratified validation split, report top-5 accuracy, add a confusion matrix, and look at misclassified images.
- **Save the class names** (`le.classes_`) instead of repeating the list of 75 names in the inference cell, and save the test predictions to a CSV.
- **Build a small demo app** (for example with Gradio) that returns the top-3 species for an uploaded photo.

## Author

**Yash Raj**: [GitHub](https://github.com/yashraj195)
