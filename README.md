# AI Chatbot using PyTorch and NLP

## Overview

This project implements a simple **AI-powered chatbot** using **Natural Language Processing (NLP)** and **Deep Learning** with PyTorch. The chatbot is trained to classify user messages into predefined intents and respond with relevant answers.

The model learns conversational patterns from a JSON dataset containing multiple intents, example phrases, and responses. When a user enters a message, the system processes the text, predicts the most probable intent using a neural network, and returns an appropriate response.

This project demonstrates the **end-to-end pipeline of building a conversational AI system**, including text preprocessing, dataset preparation, neural network training, and real-time interaction.

---

## Features

* Intent classification using a **Deep Neural Network**
* Natural Language Processing with **NLTK**
* Text preprocessing with **tokenization and lemmatization**
* **Bag-of-Words representation** for input features
* Training using **PyTorch**
* JSON-based conversational dataset
* Confidence threshold for safer predictions
* Interactive **command-line chatbot interface**

---

## Tech Stack

| Technology | Purpose                 |
| ---------- | ----------------------- |
| Python     | Programming language    |
| PyTorch    | Deep learning framework |
| NLTK       | NLP preprocessing       |
| NumPy      | Numerical operations    |
| JSON       | Training dataset format |

---

## Project Structure

```
AI_Chatbot_Project
│
├── main.py
├── intent.json
├── chatbot_model.pth
├── dimension.json
└── README.md
```

**main.py** – Core chatbot logic, model architecture, and training
**intent.json** – Dataset containing intents, patterns, and responses
**chatbot_model.pth** – Trained neural network model
**dimension.json** – Model input/output dimensions

---

## Model Architecture

The chatbot uses a **Feedforward Neural Network** with the following architecture:

Input Layer (Bag-of-Words vector)
↓
Fully Connected Layer (128 neurons)
↓
ReLU Activation + Dropout
↓
Fully Connected Layer (64 neurons)
↓
ReLU Activation + Dropout
↓
Output Layer (Intent classification)

The model is trained using:

* **Loss Function:** CrossEntropyLoss
* **Optimizer:** Adam
* **Training Epochs:** 300

---

## How It Works

1. User enters a message.
2. Text is tokenized and lemmatized using NLTK.
3. Input is converted into a **Bag-of-Words vector**.
4. The neural network predicts the **intent class**.
5. If prediction confidence is high enough, the chatbot returns a response.
6. Otherwise, it returns a fallback response.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/ai-chatbot-pytorch.git
cd ai-chatbot-pytorch
```

Install dependencies:

```bash
pip install torch nltk numpy
```

Download NLTK resources:

```python
import nltk
nltk.download('punkt')
nltk.download('wordnet')
```

---

## Running the Chatbot

Run the chatbot using:

```bash
python main.py
```

Example interaction:

```
Enter your message: Hi
Bot: Hello!

Enter your message: What is artificial intelligence?
Bot: Artificial Intelligence is the simulation of human intelligence in machines.
```

---

## Future Improvements

* Add more training data for better accuracy
* Implement **Transformer-based NLP models**
* Deploy chatbot as a **web application**
* Integrate with **Flask or FastAPI**
* Add context-based conversations

---

## Learning Outcomes

This project helped demonstrate:

* Fundamentals of **Natural Language Processing**
* Building neural networks with **PyTorch**
* Designing an **intent-based chatbot**
* Creating a complete **ML project pipeline**

---

## License

This project is open-source and available under the MIT License.
