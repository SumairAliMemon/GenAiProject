# 🚀 GenAi Project Setup Guide

Welcome! This guide will walk you through setting up the GenAi Customer Support Chatbot project from scratch.

## 📋 Table of Contents
- [Prerequisites](#prerequisites)
- [Initial Setup](#initial-setup)
- [Installing Dependencies](#installing-dependencies)
- [Data Ingestion](#data-ingestion)
- [Running the Application](#running-the-application)
- [Testing the API](#testing-the-api)
- [Troubleshooting](#troubleshooting)

---

## ✅ Prerequisites

Before you begin, make sure you have the following installed:

### Required Software
- **Python 3.8 or higher** ([Download here](https://www.python.org/downloads/))
  - ⚠️ During installation, check "Add Python to PATH"
- **Git** (optional, for version control) ([Download here](https://git-scm.com/))
- **VS Code** (recommended) or any text editor ([Download here](https://code.visualstudio.com/))

### Verify Python Installation
Open Command Prompt (cmd) and run:
```cmd
python --version
```
You should see something like `Python 3.11.x` or higher.

---

## 🛠️ Initial Setup

### Step 1: Navigate to Project Directory

Open Command Prompt and navigate to your project folder:

```cmd
cd "d:\University\Semester 7\GenAi\GenAi_Project"
```

### Step 2: Create Virtual Environment

A virtual environment keeps your project dependencies isolated.

**Create the virtual environment:**
```cmd
python -m venv venv
```

This creates a `venv` folder in your project directory.

### Step 3: Activate Virtual Environment

**On Windows (Command Prompt):**
```cmd
venv\Scripts\activate
```

**On Windows (PowerShell):**
```powershell
venv\Scripts\Activate.ps1
```

**On macOS/Linux:**
```bash
source venv/bin/activate
```

✅ **Success indicator:** Your command prompt should now show `(venv)` at the beginning:
```
(venv) d:\University\Semester 7\GenAi\GenAi_Project>
```

---

## 📦 Installing Dependencies

### Step 4: Upgrade pip (Recommended)

```cmd
python -m pip install --upgrade pip
```

### Step 5: Install All Required Packages

Install all dependencies from `requirements.txt`:

```cmd
pip install -r requirements.txt
```

This will install:
- ✅ **FastAPI** - Web framework
- ✅ **Uvicorn** - ASGI server
- ✅ **LangChain** - LLM orchestration
- ✅ **ChromaDB** - Vector database
- ✅ **Sentence Transformers** - Embedding models
- ✅ **Transformers** - NLP models
- ✅ **Accelerate** - Model acceleration
- ✅ Other utilities (aiofiles, python-multipart)

⏳ **Note:** This may take 5-10 minutes depending on your internet speed.

### Step 6: Verify Installation

Check if key packages are installed:

```cmd
python -c "import fastapi, chromadb, sentence_transformers; print('✅ All packages installed successfully!')"
```

---

## 📊 Data Ingestion

This step processes the customer support dataset, creates text chunks, generates embeddings, and stores them in ChromaDB.

### Step 7: Verify Dataset Location

Make sure the CSV file is in the `app` folder:
```
GenAi_Project/
├── app/
│   └── Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv
```

You can check with:
```cmd
dir app\*.csv
```

### Step 8: Run Data Ingestion Script

**Run the ingestion pipeline:**
```cmd
python app\ingest_data.py
```

**What this does:**
1. ✅ Loads the CSV dataset (~27,000 customer support Q&A pairs)
2. ✅ Chunks the text into smaller pieces (500 characters per chunk)
3. ✅ Generates semantic embeddings using Sentence Transformers
4. ✅ Stores embeddings in ChromaDB vector database
5. ✅ Persists the database to `./chroma_db` folder

⏳ **Expected time:** 10-30 minutes (first run downloads the embedding model ~90MB)

**Expected output:**
```
============================================================
Starting data ingestion pipeline
============================================================
Step 1: Loading data from Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv...
✓ Loaded 27102 records
Step 2: Preparing documents for chunking...
✓ Prepared 27102 documents
Step 3: Chunking documents (size=500, overlap=50)...
✓ Created XXXX chunks
...
✅ Ingestion successful!
```

### Step 9: Verify ChromaDB

After ingestion, you should see a new `chroma_db` folder:
```cmd
dir chroma_db
```

---

## 🚀 Running the Application

### Step 10: Start the FastAPI Server

**Run the server:**
```cmd
uvicorn app.main:app --reload
```

**What the flags mean:**
- `app.main:app` - Load the `app` object from `app/main.py`
- `--reload` - Auto-reload when code changes (development mode)

**Expected output:**
```
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started reloader process [XXXX] using WatchFiles
INFO:     Started server process [XXXX]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
```

✅ **Success!** Your API is now running at `http://127.0.0.1:8000`

⚠️ **Note:** Leave this terminal window open. The server runs until you press `Ctrl+C`.

---

## 🧪 Testing the API

### Option 1: Interactive Swagger UI (Recommended for Beginners)

1. Open your web browser
2. Go to: **http://127.0.0.1:8000/docs**
3. You'll see the interactive API documentation
4. Click on `/health` → Click "Try it out" → Click "Execute"
5. You should see: `{"status": "ok"}`

**Test the chat endpoint:**
1. Click on `/chat/` → Click "Try it out"
2. Enter a query in the JSON:
   ```json
   {
     "query": "How do I cancel my order?"
   }
   ```
3. Click "Execute"
4. You should get an answer based on the knowledge base!

### Option 2: Using cURL (Command Line)

Open a **new Command Prompt window** (keep the server running in the first one):

**Test health endpoint:**
```cmd
curl http://127.0.0.1:8000/health
```

**Test chat endpoint:**
```cmd
curl -X POST "http://127.0.0.1:8000/chat/" -H "Content-Type: application/json" -d "{\"query\": \"How do I return a product?\"}"
```

### Option 3: Using Python Script

Create a test file `test_api.py`:
```python
import requests

# Test health endpoint
response = requests.get("http://127.0.0.1:8000/health")
print("Health:", response.json())

# Test chat endpoint
response = requests.post(
    "http://127.0.0.1:8000/chat/",
    json={"query": "What is your refund policy?"}
)
print("Chat response:", response.json())
```

Run it:
```cmd
python test_api.py
```

---

## 🔧 Common Commands

### Activate Virtual Environment
```cmd
venv\Scripts\activate
```

### Deactivate Virtual Environment
```cmd
deactivate
```

### Install a New Package
```cmd
pip install package-name
```

### Update requirements.txt
```cmd
pip freeze > requirements.txt
```

### Run Ingestion Script
```cmd
python app\ingest_data.py
```

### Start API Server
```cmd
uvicorn app.main:app --reload
```

### Run with Different Port
```cmd
uvicorn app.main:app --host 127.0.0.1 --port 8080 --reload
```

---

## 🐛 Troubleshooting

### Issue: `python: command not found` or `python not recognized`

**Solution:** Python is not in your PATH. 
- Reinstall Python and check "Add Python to PATH"
- Or use `py` instead of `python` on Windows:
  ```cmd
  py -m venv venv
  ```

### Issue: `ModuleNotFoundError: No module named 'fastapi'`

**Solution:** Virtual environment not activated or dependencies not installed.
```cmd
venv\Scripts\activate
pip install -r requirements.txt
```

### Issue: `ImportError: cannot import name 'app'`

**Solution:** Make sure you're in the project root directory:
```cmd
cd "d:\University\Semester 7\GenAi\GenAi_Project"
```

### Issue: Port 8000 already in use

**Solution:** Use a different port:
```cmd
uvicorn app.main:app --port 8080 --reload
```

### Issue: ChromaDB fails to load

**Solution:** Install chromadb separately:
```cmd
pip install chromadb
```

### Issue: Sentence Transformers model download fails

**Solution:** Check your internet connection and retry. The model (~90MB) is downloaded on first use.

### Issue: `UnicodeDecodeError` when loading CSV

**Solution:** Make sure the CSV file encoding is UTF-8. Open in Notepad++ or VS Code and save as UTF-8.

---

## 📁 Project Structure Overview

```
GenAi_Project/
├── venv/                    # Virtual environment (created by you)
├── chroma_db/              # ChromaDB storage (created after ingestion)
├── app/
│   ├── __init__.py
│   ├── main.py             # FastAPI application entry point
│   ├── ingest_data.py      # Data ingestion script
│   ├── Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv
│   ├── core/
│   │   ├── __init__.py
│   │   └── config.py       # Configuration settings
│   ├── routes/
│   │   ├── __init__.py
│   │   └── chat.py         # Chat API endpoint
│   ├── services/
│   │   ├── __init__.py
│   │   ├── chunker.py      # Text chunking service
│   │   ├── data_loader.py  # Data loading (CSV/TXT/PDF)
│   │   ├── embeddings.py   # Embedding generation
│   │   ├── rag_pipeline.py # RAG pipeline
│   │   └── vector_store.py # ChromaDB integration
│   └── utils/
│       ├── __init__.py
│       └── helpers.py      # Utility functions
├── requirements.txt         # Python dependencies
├── README.md               # Project overview
└── SETUP.md                # This file!
```

---

## 🎯 Next Steps

After successfully setting up:

1. ✅ **Explore the API:** Visit http://127.0.0.1:8000/docs
2. ✅ **Modify the RAG pipeline:** Edit `app/services/rag_pipeline.py`
3. ✅ **Add more data sources:** Use `app/services/data_loader.py` to load PDFs/TXT files
4. ✅ **Customize chunking:** Adjust chunk size in `app/ingest_data.py`
5. ✅ **Integrate LLMs:** Add OpenAI/Hugging Face models to `rag_pipeline.py`

---

## 📚 Additional Resources

- **FastAPI Documentation:** https://fastapi.tiangolo.com/
- **ChromaDB Documentation:** https://docs.trychroma.com/
- **LangChain Documentation:** https://python.langchain.com/
- **Sentence Transformers:** https://www.sbert.net/

---

## 💡 Tips

- **Always activate the virtual environment** before working on the project
- **Use `--reload` flag** during development for auto-reload
- **Check logs** in the terminal for debugging
- **Use Swagger UI** (`/docs`) for quick API testing
- **Keep the server running** in one terminal while testing in another

---

## 🆘 Need Help?

If you encounter issues not covered here:

1. Check the terminal output for error messages
2. Verify all dependencies are installed: `pip list`
3. Make sure you're in the correct directory
4. Ensure virtual environment is activated (look for `(venv)` prefix)
5. Try restarting the server with `Ctrl+C` and running `uvicorn app.main:app --reload` again

---

**Happy Coding! 🚀**

---

Last updated: November 2025
