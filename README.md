# IMDb Movie Review Sentiment Analysis 🎬

An end-to-end Deep Learning project that classifies IMDb movie reviews as **Positive** or **Negative** using a Simple Recurrent Neural Network (Simple RNN). The project uses TensorFlow and Keras for model development and Streamlit to provide an interactive web application.

## 📌 Project Overview

The objective of this project is to build a sentiment analysis system that understands the textual content of movie reviews and predicts whether the expressed sentiment is positive or negative.

The model is trained on the IMDb Movie Reviews dataset containing 50,000 reviews.

Users can enter their own movie reviews through the Streamlit interface and instantly receive a sentiment prediction along with a prediction score.

## 🚀 Features

- Binary sentiment classification (Positive / Negative).
- IMDb dataset containing 50,000 movie reviews.
- Text encoding and sequence preprocessing.
- Pre-padding with a maximum sequence length of 500.
- Word Embedding layer for text representation.
- Simple RNN-based deep learning architecture.
- Model training using Adam optimizer.
- Binary Cross-Entropy loss function.
- Early Stopping to help prevent overfitting.
- Interactive Streamlit web application.
- Real-time sentiment prediction with confidence-style prediction scores.

## 🧠 Model Architecture

The neural network consists of the following layers:

1. **Embedding Layer:** Converts encoded words into dense vector representations.
2. **Simple RNN Layer:** Learns sequential patterns and contextual information from the review.
3. **Dense Output Layer:** Uses a Sigmoid activation function to produce a binary classification score.

### Architecture Flow

```text
Input Movie Review
        |
        v
Text Preprocessing
        |
        v
Word Encoding
        |
        v
Sequence Padding (500)
        |
        v
Embedding Layer
        |
        v
Simple RNN Layer
        |
        v
Dense Layer (Sigmoid)
        |
        v
Sentiment Prediction
        |
        v
Positive / Negative
```

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Natural Language Processing (NLP)
- Simple Recurrent Neural Network (RNN)
- Streamlit
- Jupyter Notebook

## 📂 Project Structure

```text
IMDb-Movie-Review-Sentiment-Analysis/
│
├── main.py                  # Streamlit application
├── simple_RNN_IMDb.h5       # Trained RNN model
├── prediction.ipynb         # Model prediction notebook
├── training.ipynb           # Model training notebook
├── requirements.txt         # Project dependencies
├── README.md                # Project documentation
├── .gitignore               # Git ignored files
│
└── assets/
    └── app-screenshot.png   # Application screenshot
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/IMDb-Movie-Review-Sentiment-Analysis.git
```

### 2. Navigate to the project directory

```bash
cd IMDb-Movie-Review-Sentiment-Analysis
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
streamlit run main.py
```

The application will open in your browser.

## 💡 Example Prediction

**Input Review:**

"The movie was fantastic, the acting was great, and the plot was thrilling."

**Model Output:**

- Predicted Sentiment: Positive
- Prediction Score: 0.811

## 📊 Training Configuration

| Parameter | Value |
|---|---|
| Dataset | IMDb Movie Reviews |
| Total Reviews | 50,000 |
| Maximum Sequence Length | 500 |
| Embedding Dimension | 128 |
| RNN Units | 128 |
| Optimizer | Adam |
| Loss Function | Binary Cross-Entropy |
| Batch Size | 32 |
| Epochs | 10 |
| Validation Split | 20% |
| Early Stopping | Yes |

## 🌐 Deployment

The application is built using Streamlit and is intended for deployment through **Streamlit Community Cloud**.

Deployment instructions and the live application link will be added after successful deployment.

## 🎯 Learning Outcomes

Through this project, I explored:

- Text preprocessing and numerical encoding.
- Word embeddings and vector representations.
- Sequential data processing using RNNs.
- Building and training a deep learning model.
- Model evaluation and prediction.
- Saving and loading trained Keras models.
- Integrating a deep learning model with a Streamlit application.

## 👨‍💻 Author

**Manas Mishra**

B.Tech – Computer Science and Information Technology

---

⭐ If you find this project interesting, consider giving the repository a star!
