# 🏦 SmartBank AI  
### Intelligent Banking Issue Routing using BiRNN, BiLSTM, BiGRU & GloVe Embeddings

SmartBank AI is a Deep Learning–based Natural Language Processing system that automatically identifies and routes banking customer-support messages to the correct support category.

The project uses the **BANKING77 dataset**, containing 77 banking-related customer intents. It explores and compares multiple bidirectional recurrent neural-network architectures:

- 🔹 Bidirectional RNN (BiRNN)
- 🔹 Bidirectional GRU (BiGRU)
- 🔹 Bidirectional LSTM (BiLSTM)
- 🔹 BiLSTM with pretrained GloVe word embeddings

The primary goal is to reduce manual ticket routing and help banks or fintech companies respond to customer issues faster and more accurately.

---

## 📌 Project Overview

Banks receive thousands of customer-support messages every day. Customers may report issues related to cards, payments, bank transfers, cash withdrawals, account access, or transaction failures.

For example:

**Customer message:**

```text
My card has not arrived yet.
```

**Predicted intent:**

```text
card_arrival
```

Another example:

**Customer message:**

```text
I was charged twice for the same payment.
```

**Predicted intent:**

```text
transaction_charged_twice
```

SmartBank AI reads these messages, understands their meaning, and predicts the most suitable banking support category.

---

## 🎯 Problem Statement

Traditional customer-support routing often requires a human agent to manually read each message and send it to the correct department.

This creates several challenges:

- Delays in customer service
- High operational cost
- Inconsistent ticket categorization
- Difficulty handling large volumes of requests
- Slow resolution of common banking issues
- Increased workload for support agents

The objective of this project is to build an AI-based intent-classification system that can automatically route customer-support queries to the correct banking workflow.

---

## 💡 Proposed Solution

SmartBank AI uses Natural Language Processing and Deep Learning to classify banking messages into one of 77 intent categories.

```text
Customer Support Message
          │
          ▼
Text Preprocessing
          │
          ▼
Text Vectorization
          │
          ▼
Token IDs and Padding
          │
          ▼
Word Embedding Layer
          │
          ▼
 ┌────────┼────────┐
 │        │        │
 ▼        ▼        ▼
BiRNN    BiGRU    BiLSTM
 │        │        │
 └────────┼────────┘
          │
          ▼
Model Evaluation
          │
          ▼
Best Performing Model
          │
          ▼
Predicted Banking Intent
          │
          ▼
Confidence Score / Human Escalation
```

The final system can recommend the most likely intent, show alternative predictions, and escalate uncertain queries to a human agent.

---

## ✨ Key Features

- Classifies banking-support messages into **77 different intents**
- Uses BiRNN, BiGRU, and BiLSTM architectures
- Compares random embeddings with pretrained GloVe embeddings
- Converts raw text into machine-readable numerical sequences
- Handles variable-length messages using padding and masking
- Returns confidence scores for every predicted category
- Supports top-3 intent predictions for human review
- Enables low-confidence ticket escalation
- Can be extended into an API, chatbot, or support dashboard
- Suitable for banking, fintech, insurance, e-commerce, and IT help desks

---

## 📚 Dataset

This project uses the **BANKING77** dataset developed by PolyAI.

| Property | Value |
|---|---:|
| Domain | Online banking customer support |
| Total customer queries | 13,083 |
| Training queries | 10,003 |
| Official test queries | 3,080 |
| Number of intents | 77 |
| Language | English |

Each dataset row contains:

```text
text     → Customer support message
category → Original banking intent
label    → Numeric label from 0 to 76
```

Example:

| Text | Intent |
|---|---|
| “My transfer is still pending.” | `pending_transfer` |
| “I lost my card.” | `lost_or_stolen_card` |
| “Why was I charged twice?” | `transaction_charged_twice` |

Dataset source: [PolyAI/BANKING77](https://huggingface.co/datasets/PolyAI/banking77)

---

## 🔄 Data Preprocessing

### Step 1 — Load the Dataset

The BANKING77 dataset is loaded and separated into training, validation, and test sets.

```text
Training Data
      │
      ▼
Validation Data
      │
      ▼
Official Test Data
```

A stratified split is recommended so that all 77 banking intents are represented proportionally in each dataset split.

---

### Step 2 — Text Vectorization

Deep-learning models cannot directly understand raw text. Therefore, the `TextVectorization` layer converts words into numerical IDs.

Example:

```text
My card has not arrived
            │
            ▼
[3, 7, 19, 44, 83]
```

Each number represents a word in the learned vocabulary.

```text
my       → 3
card     → 7
has      → 19
not      → 44
arrived  → 83
```

---

### Step 3 — Padding Sequences

Customer messages have different lengths.

```text
Message 1: My card has not arrived
Message 2: Transfer pending
Message 3: I was charged twice for the same payment
```

Neural networks require fixed-size input sequences, so shorter sequences are padded with zeros.

```text
Original sequence:

[3, 7, 19, 44, 83]

Padded sequence:

[3, 7, 19, 44, 83, 0, 0, 0, ...]
```

The value `0` is padding, not a real word.

Using `mask_zero=True` tells the model to ignore padding values.

---

## 🧠 Model Architectures

The project compares three bidirectional recurrent architectures.

---

### 1. Bidirectional RNN (BiRNN)

A standard RNN processes one word at a time and maintains a hidden state containing information from previous words.

A bidirectional RNN reads the sequence in both directions.

```text
Forward direction:

My → card → has → not → arrived

Backward direction:

arrived → not → has → card → My
```

#### Advantages

- Simple architecture
- Fast to train
- Learns basic sequential patterns
- Uses information from both directions

#### Limitations

- May struggle with long-term dependencies
- Can suffer from vanishing-gradient problems
- Less effective than LSTM or GRU for complex sequences

---

### 2. Bidirectional GRU (BiGRU)

GRU stands for **Gated Recurrent Unit**.

GRU improves traditional RNNs by introducing gating mechanisms that control information flow through the network.

It mainly uses:

- Update gate
- Reset gate

#### Advantages

- Fewer parameters than LSTM
- Faster training in many cases
- Handles sequence dependencies better than simple RNN
- Suitable for efficient NLP applications

#### Limitations

- Has a simpler memory mechanism than LSTM
- May not capture some complex relationships as effectively as LSTM

---

### 3. Bidirectional LSTM (BiLSTM)

LSTM stands for **Long Short-Term Memory**.

BiLSTM is the main model architecture used in SmartBank AI.

LSTM solves many limitations of a simple RNN by using a memory cell and gating mechanisms.

An LSTM contains:

- Forget gate
- Input gate
- Cell state
- Output gate

```text
Input Sequence
      │
      ▼
Forget Gate
      │
      ▼
Input Gate
      │
      ▼
Cell State
      │
      ▼
Output Gate
      │
      ▼
Prediction
```

The model learns what information should be remembered, updated, ignored, or passed to the next step.

---

## 🚨 Why Bidirectional LSTM?

In customer messages, meaning depends on words before and after a specific term.

For example:

```text
My transfer is still pending.
```

The word `pending` becomes meaningful when the model also understands the context of `transfer` and `still`.

A BiLSTM processes the sentence from both directions:

```text
Forward:

My → transfer → is → still → pending

Backward:

pending → still → is → transfer → My
```

This allows the model to learn richer context and distinguish similar banking issues more accurately.

BiLSTM is especially useful for:

- Customer-support ticket classification
- Sentiment analysis
- Text classification
- Chatbots
- Language modeling
- Speech processing
- Time-series analysis

---

## 🏗️ BiLSTM Model Architecture

The baseline BiLSTM model uses the following structure:

```text
Input Sequence: 30 Word IDs
        │
        ▼
Embedding Layer: 100-Dimensional Vectors
        │
        ▼
Bidirectional LSTM: 64 Units Forward + 64 Units Backward
        │
        ▼
Dropout Layer: 30%
        │
        ▼
Dense Layer: 128 ReLU Units
        │
        ▼
Dropout Layer: 30%
        │
        ▼
Softmax Output Layer: 77 Intent Probabilities
```

| Layer | Configuration | Purpose |
|---|---|---|
| Input | `(sequence_length,)` | Receives padded token sequences |
| Embedding | 100 dimensions | Converts words into dense vectors |
| BiLSTM | 64 units in each direction | Learns contextual sequence patterns |
| Dropout | 0.30 | Reduces overfitting |
| Dense | 128 units with ReLU | Learns high-level intent features |
| Output | 77 units with softmax | Predicts one banking intent |

---

## 🔤 Word Embeddings

A neural network cannot understand words directly. It needs numerical representations.

A simple one-hot representation looks like this:

```text
card → [0, 0, 0, 1, 0, 0, ...]
```

However, one-hot vectors are sparse and do not express semantic relationships.

An embedding layer converts words into dense vectors:

```text
card → [0.21, -0.14, 0.73, 0.42, ...]
```

Word embeddings allow the model to learn meaningful relationships between words such as:

```text
payment
transfer
transaction
bank
cash
card
account
```

---

## 🌐 GloVe Pretrained Word Embeddings

### What Is GloVe?

**GloVe** stands for **Global Vectors for Word Representation**.

It is a pretrained word-embedding model trained on very large text corpora. GloVe learns word relationships using global word co-occurrence statistics.

For example, it can learn that words such as `payment`, `money`, `bank`, `transfer`, and `card` are semantically related.

```text
Word
  │
  ▼
Pretrained GloVe Vector
  │
  ▼
[-0.126, 0.442, 0.091, ..., 0.318]
```

Instead of starting with random word vectors, SmartBank AI can initialize its embedding layer with pretrained GloVe vectors.

---

## ⭐ Importance of GloVe in This Project

The BANKING77 dataset is strong for intent classification, but it is much smaller than the huge text corpora used to pretrain GloVe.

GloVe gives the model a useful starting point by providing general language knowledge before task-specific training begins.

### Benefits of GloVe

- Provides meaningful word representations before training
- Helps the model understand general English semantic relationships
- Can improve performance when training data is limited
- May improve convergence speed
- Can reduce the amount of data needed to learn basic word relationships
- Supports transfer learning for NLP tasks

Example semantic relationship:

```text
card      ↔ payment
transfer  ↔ money
cash      ↔ withdrawal
bank      ↔ account
```

---

## 🔬 Random Embeddings vs Pretrained GloVe

### Random Embedding Baseline

In the baseline model, embeddings are initialized randomly.

```python
Embedding(
    input_dim=len(vocabulary),
    output_dim=100,
    mask_zero=True
)
```

The model learns all word representations only from the BANKING77 dataset.

#### Advantages

- Fully trainable
- Learns task-specific representations
- Simple to implement

#### Limitation

- Requires more data to learn general language patterns

---

### Pretrained GloVe Embeddings

With GloVe, the embedding layer is initialized using a pretrained embedding matrix.

```python
Embedding(
    input_dim=len(vocabulary),
    output_dim=100,
    weights=[embedding_matrix],
    trainable=False,
    mask_zero=True
)
```

When `trainable=False`, GloVe embeddings remain fixed during model training.

When `trainable=True`, GloVe vectors are fine-tuned using banking-domain data.

| Approach | Embedding Source | Main Benefit |
|---|---|---|
| Random embeddings | Learns from BANKING77 only | Task-specific baseline |
| Frozen GloVe | General pretrained embeddings | Faster learning and stable representations |
| Fine-tuned GloVe | Pretrained + banking training | General language knowledge plus domain adaptation |

---

## 📊 GloVe vs Word2Vec vs FastText

| Method | How It Learns Word Representations | Best Use Case |
|---|---|---|
| GloVe | Global word co-occurrence statistics | Clean English NLP tasks |
| Word2Vec | Local context-window prediction | General word embedding baseline |
| FastText | Word vectors plus character subwords | Misspellings and rare words |
| BERT / DistilBERT | Context-aware transformer embeddings | Advanced NLP benchmarking |

GloVe, Word2Vec, and FastText are called **static embeddings** because each word receives one fixed vector.

For example, the word `card` always receives the same vector.

Transformer models such as BERT are contextual, meaning the representation of a word can change based on the sentence.

---

## 🧮 Prediction Process

Suppose a customer enters:

```text
I was charged twice for the same card payment.
```

The system follows these steps:

```text
Customer Message
      │
      ▼
Text Vectorization
      │
      ▼
Padded Token Sequence
      │
      ▼
Embedding Layer
      │
      ▼
BiLSTM Processing
      │
      ▼
Softmax Probability Scores
      │
      ▼
Predicted Intent
```

Example output:

```text
transaction_charged_twice → 92.4%
pending_card_payment      → 3.1%
card_payment_fee_charged  → 1.0%
```

The category with the highest probability becomes the final routing recommendation.

---

## 🔍 Confidence-Based Routing

The system can use confidence scores to determine whether to automate routing or request human review.

```text
High Confidence
      │
      ▼
Automatically route ticket

Low Confidence
      │
      ▼
Escalate to human support agent
```

Example:

```text
Customer message:

My laptop screen is broken.

Predicted banking confidence:

18%

Action:

Send for human review or classify as out-of-scope.
```

This makes SmartBank AI safer for real-world deployment.

---

## 📈 Reported BiLSTM Results

### BiLSTM Without Pretrained GloVe Embeddings

| Metric | Result |
|---|---:|
| Validation Loss | 0.8523 |
| Validation Accuracy | 76.61% |
| Test Loss | 0.8051 |
| Test Accuracy | 78.41% |

The baseline BiLSTM model contains approximately:

```text
Trainable Parameters: 335,625
Non-trainable Parameters: 0
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep-learning framework |
| Keras | Neural-network model building |
| Pandas | Data analysis |
| NumPy | Numerical computation |
| Scikit-learn | Data splitting and evaluation |
| NLTK | Optional NLP preprocessing |
| Matplotlib | Training and evaluation plots |
| Seaborn | Confusion-matrix visualization |
| GloVe | Pretrained word embeddings |
| BANKING77 | Banking intent-classification dataset |

---

## 📁 RProject Structure

```text
smartbank-ai/
│
├── data/
│   ├── banking77_train.csv
│   ├── banking77_test.csv
│   └── categories.json
│
├── notebooks/
│   └── smartbank_ai_training.ipynb
│
├── models/
│   ├── birnn_model.keras
│   |└── bilstm_glove_model.keras
|   |---vectorizer.pkl

│
├── src/
│   ├── streamlit_web_ui.py
│   ├── app_backend.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone <your-repository-url>
```

Move into the project folder:

```bash
cd smartbank-ai
```

Install required libraries:

```bash
pip install -r requirements.txt

## ▶️ Running the Project

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open the training notebook:

```text
smartbank_ai_training.ipynb
```

Run the notebook cells in order:

```text
Load Dataset
      ↓
Preprocess Text
      ↓
Vectorize and Pad Sequences
      ↓
Train BiRNN / BiGRU / BiLSTM
      ↓
Evaluate Models
      ↓
Test New Customer Messages
```

---

## 💻 Example Prediction

### Input

```text
My cash withdrawal is not showing in my account.
```

### Output

```text
cash_withdrawal_not_recognised
```

Another example:

### Input

```text
Why is my transfer still pending?
```

### Output

```text
pending_transfer
```

The exact prediction depends on the trained model, preprocessing pipeline, and selected confidence threshold.

---

## 🌍 Real-World Applications

SmartBank AI can be used as a foundation for:

- 🏦 Banking support-ticket routing
- 💳 Card and payment issue classification
- 📱 Fintech customer-service automation
- 🤖 Banking chatbots
- 📊 Customer-issue trend analysis
- 📞 Call-center support automation
- 🛡️ Fraud and transaction-support workflows
- 💼 Enterprise help-desk ticket routing

---

## ⚠️ Limitations

Although SmartBank AI demonstrates strong NLP and Deep Learning concepts, it has some limitations.

### 1. Dataset Dependency

The model is trained on BANKING77, so performance may decrease when used with a different bank, language, or customer-support style.

### 2. Out-of-Scope Messages

The model predicts one of 77 banking intents even for unrelated messages unless an out-of-scope detection mechanism is added.

### 3. Static GloVe Embeddings

GloVe assigns one fixed vector to each word, regardless of sentence context.

### 4. Ambiguous Queries

Short or unclear messages may be difficult to classify correctly.

Example:

```text
My payment issue.
```

### 5. Class Confusion

Closely related intents may be confused, such as:

```text
pending_card_payment
        vs
card_payment_not_recognised
```

---

## 🚀 Future Improvements

1. Compare BiRNN, BiGRU, and BiLSTM using identical training settings.
2. Compare random, frozen GloVe, and fine-tuned GloVe embeddings.
5. Add out-of-scope message detection.
6. Use FastText to handle spelling mistakes and rare words.
7. Add attention mechanisms for explainable intent prediction.
8. Compare recurrent models with DistilBERT or BERT.
9. Deploy the model using FastAPI .
11. Add multilingual banking intent classification.
12. Monitor real-time intent trends through a dashboard.

---

## 🧠 Core Concepts Demonstrated

### Natural Language Processing

- Text classification
- Intent detection
- Text vectorization
- Tokenization
- Vocabulary creation
- Sequence padding
- Word embeddings
- GloVe pretrained embeddings

### Deep Learning

- Embedding layers
- Recurrent Neural Networks
- Bidirectional RNN
- Bidirectional GRU
- Bidirectional LSTM
- Dense layers
- Dropout regularization
- Softmax multiclass classification.

---

## 📌 Resume Description

> Built SmartBank AI, an NLP-based banking support-ticket routing system that classifies customer messages into 77 intents. Implemented and compared BiRNN, BiGRU, and BiLSTM models using text vectorization, padded sequences, confidence-based routing, and pretrained GloVe embedding experiments. Evaluated performance using accuracy, macro F1-score, and confusion matrices.

---
## 👨‍💻 Author
MUNIRAJA BOMMISETTY
B.Tech — Artificial Intelligence & Machine Learning
GitHub: https://github.com/munirajabommisetty-cmyk
Linkedin: