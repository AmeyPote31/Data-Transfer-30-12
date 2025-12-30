📘 Offline RAG Chatbot – Complete Setup Guide

This guide explains how to run the entire chatbot (RAG pipeline + ChromaDB + retrieval + reranker + Ollama) 100% offline, including:

Installing dependencies without internet

Downloading all models manually

Copying data to an offline PC

Running ingestion + chatbot servers locally

📂 Folder Structure

Your final project folder on the offline PC will look like:

chatbot_chromadb/
│
├── models/
│   ├── multi-qa-MiniLM-L6-cos-v1/        ← embedder model (offline)
│   └── ms-marco-MiniLM-L-6-v2/           ← reranker model (offline)
│
├── chatbot_chroma_db/                    ← ChromaDB persistent store
│
├── offline_packages/                     ← all dependency wheels for offline install
│
├── requirements.txt                      ← cleaned, offline-safe
│
├── Chatbot.py                            ← main chatbot (offline)
├── Chatbot2.py                           ← improved RAG chatbot (offline)
├── Insert_data_into_chroma.py            ← ingestion script (offline)
└── master.json                           ← your knowledge base

🚀 1. Create a clean Python virtual environment (Online PC)
python -m venv venv
.\venv\Scripts\Activate.ps1

📦 2. Install ONLY required dependencies

These packages support offline embedding, reranking, chromadb, and ollama:

pip install ^
  flask==3.1.1 ^
  flask-cors==6.0.1 ^
  chromadb==1.1.0 ^
  sentence-transformers==2.2.2 ^
  numpy==1.26.4 ^
  ollama==0.5.3 ^
  scikit-learn==1.5.1 ^
  pydantic==2.11.7 ^
  hnswlib==0.7.0 ^
  tqdm==4.66.4 ^
  typing_extensions==4.12.2


❗ We use sentence-transformers==2.2.2 because it includes CrossEncoder internally — no separate cross-encoder package needed.

📄 3. Generate offline-safe requirements.txt
pip freeze > requirements.txt


Make sure NO line contains cross-encoder.

📥 4. Download ALL wheels for offline installation
mkdir offline_packages
pip download -r requirements.txt -d offline_packages


This folder contains ALL .whl files required for offline installation.

Copy offline_packages/ to your offline PC.

🤖 5. Download models (embedder + reranker) from HuggingFace
Install HuggingFace CLI on online PC:
pip install huggingface_hub

Download embedder model:
huggingface-cli download sentence-transformers/multi-qa-MiniLM-L6-cos-v1 `
  --local-dir "./multi-qa-MiniLM-L6-cos-v1" `
  --local-dir-use-symlinks False

Download reranker model:
huggingface-cli download cross-encoder/ms-marco-MiniLM-L-6-v2 `
  --local-dir "./ms-marco-MiniLM-L-6-v2" `
  --local-dir-use-symlinks False


Copy both folders into:

models/
    multi-qa-MiniLM-L6-cos-v1/
    ms-marco-MiniLM-L-6-v2/

🖥️ 6. Install Ollama + Model (ON ONLINE PC FIRST)

Install Ollama from:

https://ollama.com/download


Download your model (example: gemma3, llama3, etc.):

ollama pull gemma3


Copy Ollama model files:

Located at:

C:\Users\<username>\.ollama\models\


Copy the entire models folder to the offline PC in the exact same location.

🔁 7. Transfer Everything to Offline PC

Ways that work reliably:

External HDD / SSD

LAN file sharing

Split ZIP files (if pen drive fails)

WinRAR multipart archives

Copy folder in parts (1GB chunks)

Transfer:

chatbot_chromadb folder
offline_packages folder
models folder (your embedder + reranker)
Ollama models folder
requirements.txt

🛠️ 8. Create offline venv & install dependencies (OFFLINE PC)
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install --no-index --find-links=offline_packages -r requirements.txt


Everything installs from local wheels — no internet needed.

🧬 9. Ingest your master.json into ChromaDB (Offline PC)
python Insert_data_into_chroma.py


This creates/updates:

chatbot_chroma_db/

💬 10. Run your Offline Chatbot
Chatbot 1 (basic RAG)
python Chatbot.py

Chatbot 2 (improved RAG with reranker)
python Chatbot2.py


Open it from frontend:

http://127.0.0.1:5000/chat



pip install --no-index --find-links wheels -r requirements.txt
