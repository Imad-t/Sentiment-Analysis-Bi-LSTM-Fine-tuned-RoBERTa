# Code Explanation and Tools Used

## Overview
This document explains the structure of the `Sentiment_Analysis.ipynb` notebook and the tools utilized to solve the Sentiment Analysis assignment.

## Tools and Libraries
- **Python**: Primary programming language.
- **PyTorch**: Deep Learning framework used for building the custom LSTM model.
    - `torch.nn`: For defining neural network layers (Embedding, LSTM, Linear).
    - `torch.optim`: For the Adam optimizer.
    - `torch.utils.data`: For `Dataset` and `DataLoader` to handle batching.
- **Hugging Face Transformers**: used for loading the pre-trained BERT model (`nlptown/bert-base-multilingual-uncased-sentiment`).
- **Pandas**: For data loading and manipulation.
- **NumPy**: For numerical operations and array handling.
- **Matplotlib & Seaborn**: For Exploratory Data Analysis (EDA) and plotting (confusion matrix, distributions).
- **Scikit-learn**: For splitting the data (`train_test_split`) and evaluation metrics (`classification_report`, `confusion_matrix`, `accuracy_score`).
- **Re**: Regular expressions used for text cleaning.

## Notebook Structure
1. **Imports**: Loading necessary libraries.
2. **Q1 EDA**: 
    - Loads `sentiment_dataset.csv`.
    - Visualizes class distribution to check for imbalance.
    - Analyzes text length distribution.
3. **Q2 Preprocessing**:
    - Defines `clean_text` function to remove noise (URLs, HTML).
    - Balances the dataset to ensure equal representation of all classes.    
    - Implements a custom vocabulary builder and tokenizer.
    - Encoder converts text to integer sequences with padding (`<PAD>=0`).
4. **Q3 Train/Test Split**:
    - Splits data into 80% training and 20% testing.
    - Creates PyTorch `SentimentDataset` and `DataLoader` for efficient iteration.
5. **Q4 & Q5 Model**:
    - Defines `SentimentLSTM` class:
        - `Embedding`: Learnable dense vector representation.
        - `Bidirectional LSTM`: captures context from both past and future words.
        - `Dropout`: Prevents overfitting.
        - `Linear`: Output layer mapping to 3 classes.
    - detailed training loop with CrossEntropyLoss.
    - **Early Stopping**: Integrated to halt training if validation loss stops improving (patience=3), preventing overfitting.
    - **Note**: The model is configured to run on **CPU** only, ensuring compatibility with low-spec PCs.
6. **Q6 Evaluation**:
    - Calculates accuracy on the test set.
    - Displays detailed classification report (Precision, Recall, F1-score).
    - Plots Confusion Matrix.
7. **Q7 Error Analysis**:
    - Identifies mismatched predictions.
    - (Placeholder logic included for displaying misclassified text).
8. ### **8. Q8 Fine-tuned Transformer Model (RoBERTa):**
- Uses a pre-trained **RoBERTa** (`twitter-roberta-base-sentiment-latest`) model fine-tuned for **3-class sentiment classification** (Negative, Neutral, Positive).
- The dataset is balanced to ensure equal representation of all classes, then split into training, validation (2000 samples), and test sets (2000 samples).
- Fine-tuning is performed for **up to 8 epochs** with **early stopping** (patience=2) to prevent overfitting and save resources.
- Includes **class weights** in the loss function and a **learning rate scheduler** to improve training stability.
- Final evaluation is conducted on a held-out test set and compared with the Bi-LSTM model using accuracy and confusion matrices.

- Using RoBERTa provides a more robust language representation compared to DistilBERT.
- The use of early stopping and a balanced dataset allows for effective training without unnecessary computational cost.

9. **Q9 Discussion**:
    - Discusses deployment challenges (Latency, Resources) and strategies (Quantization, Caching).

## Instructions
To run the code, ensure `sentiment_dataset.csv` is in the same directory as the notebook, install the required libraries (pip install pandas numpy matplotlib torch transformers seaborn scikit-learn) Then run all cells sequentially.
