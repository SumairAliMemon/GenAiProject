# GenAi Project

A FastAPI-based customer support chatbot powered by Retrieval-Augmented Generation (RAG) and LLM technologies.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [API Endpoints](#api-endpoints)
- [Configuration](#configuration)
- [Development](#development)

## 🎯 Overview

This project provides a RESTful API for a customer support chatbot that uses:
- **FastAPI** for the web framework
- **LangChain** for LLM orchestration
- **ChromaDB** for vector storage
- **Sentence Transformers** for embeddings
- **Transformers** for NLP models

The RAG (Retrieval-Augmented Generation) pipeline retrieves relevant documents and uses them as context for LLM responses.

## ✨ Features

- 🚀 Fast async API with FastAPI
- 🤖 RAG pipeline for context-aware responses
- 📊 Embeddings service with fallback support
- 🔧 Configurable via environment variables
- 📝 Logging and error handling
- 🧪 Ready to extend with real LLM/vector DB integration

## 📁 Project Structure

```
GenAi_Project/
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── app/
│   ├── __init__.py              # App package
│   ├── main.py                  # FastAPI application entrypoint
│   ├── core/
│   │   ├── __init__.py
│   │   └── config.py            # Configuration & environment variables
│   ├── routes/
│   │   ├── __init__.py
│   │   └── chat.py              # Chat endpoint
│   ├── services/
│   │   ├── __init__.py
│   │   ├── embeddings.py        # Embeddings service
│   │   └── rag_pipeline.py      # RAG pipeline implementation
│   └── utils/
│       ├── __init__.py
│       └── helpers.py           # Utility functions
└── customer-support-llm-chatbot-training-dataset/
    └── data/
        └── Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv
```

## 🔧 Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Step 1: Clone or Navigate to Project
```bash
cd "d:\University\Semester 7\GenAi\GenAi_Project"
```

### Step 2: Create Virtual Environment
```bash
python -m venv .venv
```

### Step 3: Activate Virtual Environment

**Windows (cmd):**
```cmd
.venv\Scripts\activate
```

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
source .venv/bin/activate
```

### Step 4: Install Dependencies
```bash
pip install -r requirements.txt
```

## 🚀 Usage

### Run the Application

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://127.0.0.1:8000`

### Access Interactive Documentation

- **Swagger UI**: http://127.0.0.1:8000/docs
- **ReDoc**: http://127.0.0.1:8000/redoc

## 📡 API Endpoints

### 1. Health Check
**GET** `/health`

Returns the application status.

**Response:**
```json
{
  "status": "ok"
}
```

### 2. Chat Endpoint
**POST** `/chat/`

Submit a query to the chatbot and receive an answer.

**Request:**
```json
{
  "query": "What is your return policy?"
}
```

**Response:**
```json
{
  "answer": "(demo-answer) received 32 chars; embedding_len=8"
}
```

### Example with cURL

```bash
# Health check
curl http://127.0.0.1:8000/health

# Chat query
curl -X POST "http://127.0.0.1:8000/chat/" \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"hello world\"}"
```

### Example with Python

```python
import requests

# Chat request
response = requests.post(
    "http://127.0.0.1:8000/chat/",
    json={"query": "What are your hours?"}
)
print(response.json())
```

## ⚙️ Configuration

Configuration is managed via environment variables in `app/core/config.py`.

### Available Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DEBUG` | `false` | Enable debug mode |
| `LOG_LEVEL` | `INFO` | Logging level (DEBUG, INFO, WARNING, ERROR) |
| `API_HOST` | `127.0.0.1` | API host |
| `API_PORT` | `8000` | API port |
| `LLM_MODEL_NAME` | `None` | LLM model to use (optional) |
| `EMBEDDINGS_MODEL_NAME` | `all-MiniLM-L6-v2` | Embeddings model |
| `CHROMA_PERSIST_DIR` | `None` | ChromaDB persistence directory |

### Example: Set Environment Variables

**Windows (cmd):**
```cmd
set DEBUG=true
set LOG_LEVEL=DEBUG
set API_PORT=8080
uvicorn app.main:app --reload
```

**macOS/Linux:**
```bash
export DEBUG=true
export LOG_LEVEL=DEBUG
export API_PORT=8080
uvicorn app.main:app --reload
```

## 🛠️ Development

### Project Components

#### `app/main.py`
- FastAPI application setup
- Router registration
- Health check endpoint

#### `app/routes/chat.py`
- Chat endpoint handler
- Request/response validation with Pydantic
- RAG pipeline integration

#### `app/services/embeddings.py`
- Embedding generation service
- Falls back to deterministic embeddings if `sentence-transformers` is unavailable
- Extensible for real embedding models

#### `app/services/rag_pipeline.py`
- Async RAG pipeline implementation
- Placeholder for vector search and LLM integration
- Ready to integrate ChromaDB and LLMs

#### `app/core/config.py`
- Environment configuration
- Settings management

#### `app/utils/helpers.py`
- Logging setup
- Error formatting
- Query/response logging

### Next Steps to Enhance

1. **Integrate ChromaDB:**
   ```python
   import chromadb
   client = chromadb.Client()
   collection = client.create_collection(name="documents")
   ```

2. **Add Real LLM:**
   ```python
   from langchain.llms import OpenAI
   llm = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
   ```

3. **Load Training Data:**
   ```python
   import pandas as pd
   df = pd.read_csv("customer-support-llm-chatbot-training-dataset/data/...")
   ```

4. **Add Tests:**
   ```bash
   pip install pytest pytest-asyncio
   pytest tests/
   ```

## 📦 Dependencies

- **fastapi** - Web framework
- **uvicorn[standard]** - ASGI server
- **langchain** - LLM orchestration
- **chromadb** - Vector database
- **sentence-transformers** - Embedding model
- **python-multipart** - Form data support
- **aiofiles** - Async file operations
- **transformers** - NLP models
- **accelerate** - Model acceleration

## 🐛 Troubleshooting

### Port Already in Use
```bash
# Use a different port
uvicorn app.main:app --host 127.0.0.1 --port 8080
```

### Import Errors
Make sure virtual environment is activated and dependencies are installed:
```bash
.venv\Scripts\activate  # or source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

### ModuleNotFoundError: No module named 'fastapi'
Install dependencies:
```bash
pip install -r requirements.txt
```

## 📄 License

This project uses the **Bitext Customer Support Training Dataset**. See `customer-support-llm-chatbot-training-dataset/LICENSE.txt` for details.

## 👥 Contributing

1. Create a feature branch
2. Make your changes
3. Test thoroughly
4. Submit a pull request

## 📧 Contact

For questions or issues, please open an issue on the repository.

---

**Happy coding! 🚀**
"# GenAiProject" 
