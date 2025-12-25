# Financial Sentiment Analysis & LLM-based RAG Systems

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Transformers-FF6F00?style=for-the-badge)
![Ollama](https://img.shields.io/badge/Ollama-Llama--2-black?style=for-the-badge&logo=ollama)
![Groq](https://img.shields.io/badge/Groq-Llama--3-f37626?style=for-the-badge)

## 📌 Project Overview
This project focuses on advanced sentiment classification within the financial domain. We leverage a multi-faceted approach, comparing traditional transformer-based models (FinBERT) with modern Large Language Models (LLMs) both locally (Ollama) and via high-performance APIs (Groq). 

Additionally, the repository explores **Retrieval-Augmented Generation (RAG)** to enhance sentiment analysis by providing contextual grounding from financial documents.

## 🛠 Features
- **FinBERT Integration:** Specialized BERT model fine-tuned for financial sentiment detection.
- **Local LLM Inference:** Seamless integration with **Ollama** for running models like Llama-2 locally.
- **High-Performance RAG:** Utilizing **Groq Cloud API** for ultra-fast Llama-3 inference combined with a custom retrieval pipeline.
- **Data Preprocessing & EDA:** Comprehensive analysis of the Financial PhraseBank dataset.
- **Comparative Benchmarking:** Evaluates performance, latency, and accuracy across different architectures.

## 📁 Project Structure
```text
.
├── src/
│   ├── data_prep_eda.py         # Data cleaning and exploratory analysis
│   ├── topic_modeling.py        # Identifying key financial themes
│   ├── sentiment_finbert.py     # FinBERT classification logic
│   ├── sentiment_ollama.py      # Local LLM sentiment inference
│   └── sentiment_rag_groq.py    # RAG-based sentiment analysis with Groq
├── docs/                        # Project documentation and reports
├── data/                        # Datasets and processed results (ignored in git)
├── requirements.txt             # Dependency list
└── README.md                    # Main project documentation
```

## 🚀 Getting Started

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/M-Owaisis/Sentiment-Classification-And-RAG-LLM.git
cd Sentiment-Classification-And-RAG-LLM
pip install -r requirements.txt
```

### 2. Running the Models
- **FinBERT:**
  ```bash
  python src/sentiment_finbert.py
  ```
- **Local LLM (Ollama):** Ensure Ollama is running and Llama-2 is pulled.
  ```bash
  ollama pull llama2
  python src/sentiment_ollama.py
  ```
- **Groq RAG:** Set your `GROQ_API_KEY` environment variable first.
  ```bash
  export GROQ_API_KEY='your_api_key'
  python src/sentiment_rag_groq.py
  ```

## 👨‍💻 Author
**Muhammad Owais**
- GitHub: [@M-Owaisis](https://github.com/M-Owaisis)
- Repository: [Sentiment-Classification-And-RAG-LLM](https://github.com/M-Owaisis/Sentiment-Classification-And-RAG-LLM)

---
*Developed for research and educational purposes in the field of Financial NLP.*
