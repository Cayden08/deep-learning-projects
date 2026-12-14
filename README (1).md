# Deep Learning Projects

Two deep learning projects in TensorFlow/Keras: a CNN for handwritten letter recognition and a recurrent neural network for review sentiment analysis. Both compare models step by step and explain why each change helped.

| Project | Task | Notebook |
|---|---|---|
| Handwritten Letter Recognition | Image classification (CNN) | [Part A](handwriting_recognition_cnn.ipynb) |
| Pizza Review Sentiment Analysis | Text classification (RNN / BiLSTM) | [Part B](review_sentiment_bilstm.ipynb) |

---

## Handwritten Letter Recognition

**Goal:** Classify handwritten letters from the EMNIST Letters dataset (99,040 images, 28×28 pixels) into 26 letters plus an "Unknown" class.

- **Data cleaning:** fixed invalid labels and inconsistent image orientation before training
- **Approach:** built four CNNs in sequence, changing one thing at a time:

| Model | Test accuracy |
|---|---|
| Baseline CNN | 93.33% |
| Complex CNN (deeper architecture) | 95.40% |
| Tuned Complex CNN (hyperparameter tuning) | 95.42% |
| **Augmented CNN** (data augmentation) | **95.62%** |

- **Error analysis:** most remaining mistakes are between letters that genuinely look alike when handwritten, such as *l* vs *i* and *g* vs *q*.

![CNN error analysis](handwriting_error_analysis.png)

## Pizza Review Sentiment Analysis

**Goal:** Classify 902 multilingual pizza reviews as negative, neutral or positive.

- **Data preparation:** text cleaning, tokenisation and padding; sentence-splitting augmentation doubled the training set from 546 to 1,092 reviews
- **Approach:** compared a baseline SimpleRNN with a Bidirectional LSTM, then simplified the BiLSTM to reduce overfitting on the small dataset

| Model | Test accuracy |
|---|---|
| Baseline SimpleRNN | 86.32% |
| **BiLSTM** | **92.31%** |

- **Biggest improvement: neutral reviews.** The baseline got only 21 of 33 neutral reviews right. The BiLSTM got 29, and stopped mistaking neutral reviews for positive ones.

![RNN vs BiLSTM confusion matrices](sentiment_confusion_matrices.png)

---

## Data
- **EMNIST Letters:** public handwritten character dataset (`emnist-letters.csv`, not included due to size)
- **Pizza reviews:** course-provided dataset (not included)

## Tools
Python, TensorFlow, Keras, pandas, NumPy, scikit-learn, Matplotlib, Seaborn
