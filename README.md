# Vegetable Image Classification with CNN

A Convolutional Neural Network built from scratch with TensorFlow/Keras to classify vegetable images into 15 classes.

## Dataset

[Vegetable Image Dataset](https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset) from Kaggle.

- 21,000 color images (224 x 224)
- 15 classes: Bean, Bitter Gourd, Bottle Gourd, Brinjal, Broccoli, Cabbage, Capsicum, Carrot, Cauliflower, Cucumber, Papaya, Potato, Pumpkin, Radish, Tomato
- Split: 15,000 train / 3,000 validation / 3,000 test
- Balanced: 1,000 training images per class

## Model

- 4 blocks of Conv2D + MaxPooling2D (32, 64, 128, 256 filters)
- Flatten → Dense(128) → Dropout(0.1) → Dense(15, softmax)
- Optimizer: Adam · Loss: sparse categorical crossentropy
- EarlyStopping on val_loss (patience 10, best weights restored)

## Results

| Metric | Value |
|---|---|
| Validation accuracy | 96.8% |
| Test accuracy | 96.5% |
| Best epoch | 11 |

![Loss and accuracy](images/loss_accuracy.png)

![Predictions](images/predictions.png)

## Project Structure

    Vegetable Image Dataset CNN.ipynb   -> the notebook
    models/                             -> the saved model (vegetable_cnn.keras)
    images/                             -> plots used in this README
    requirements.txt                    -> libraries needed

## How to Run

    pip install -r requirements.txt

Download the dataset from Kaggle, update the dataset path in the notebook, then run all cells.

## Author

Amr Ahmed Bakr · [LinkedIn](https://www.linkedin.com/in/amru95/) · [Kaggle](https://www.kaggle.com/amrbakr95)