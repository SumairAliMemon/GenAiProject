# Chat API — Request & Response

This document describes the `/chat/` endpoint provided by the GenAi Project backend.
It shows the exact request and response shapes, example calls (curl + Python), and common errors.

---

## Endpoint

- Path: `/chat/`
- Method: `POST`
- Content-Type: `application/json`

This endpoint accepts a user query and returns an answer produced by the RAG pipeline.

---

## Request schema

JSON body (application/json)

```json
{
  "query": "string"
}
```

- `query` (string) — required. The user message or question to be answered.

Example request body:

```json
{
  "query": "How do I cancel my order?"
}
```

---

## Response schema

Successful response (HTTP 200)

```json
{
  "answer": "string"
}
```

- `answer` (string) — the text returned by the RAG pipeline. Currently the pipeline returns a demo response. After full RAG/LLM integration this will contain the model-generated answer.

Example response:

```json
{
  "answer": "(demo-answer) received 23 chars; embedding_len=8"
}
```

---

## Error responses

- `400 Bad Request` — sent when the `query` key is missing or empty. Example:

```json
HTTP/1.1 400 Bad Request
Content-Type: application/json

{ "detail": "query is required" }
```

- `500 Internal Server Error` — returned for unexpected server errors (model failure, DB failure, etc.). The exact JSON will depend on FastAPI/exception handlers.

---

## Example: curl

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Chat request:

```bash
curl -X POST "http://127.0.0.1:8000/chat/" \
  -H "Content-Type: application/json" \
  -d '{"query":"How do I cancel my order?"}'
```

---

## Example: Python (requests)

```python
import requests

resp = requests.post(
    "http://127.0.0.1:8000/chat/",
    json={"query": "How do I cancel my order?"}
)
print(resp.status_code)
print(resp.json())
```

---

## Debug / Extended response (suggestion)

For debugging or to inspect retrieval results, you may want to extend the response to include:

```json
{
  "answer": "...",
  "retrieved": [
    { "id": "doc_...", "text": "...", "metadata": {...}, "distance": 0.12 }
  ],
  "llm_tokens_used": 123
}
```

- `retrieved` — top-k retrieved chunks used to compose the answer (useful for provenance)
- `distance` — similarity score or distance (lower is more similar depending on store)
- `llm_tokens_used` — diagnostic information (tokens consumed) when using an LLM

If you want these fields for development, I can add them to the `ChatResponse` model and modify `RAGPipeline.answer()` to return the extra data.

---

## Notes about current implementation

- The current pipeline uses `app/services/rag_pipeline.py` which returns a demo string. Replace or extend `RAGPipeline.answer()` to:
  1. compute the query embedding
  2. run a vector search in ChromaDB
  3. assemble a context prompt from top results
  4. call an LLM (OpenAI / transformers) to produce the final answer

- The embeddings model used is `all-MiniLM-L6-v2` (Sentence Transformers). Changeable via `EMBEDDINGS_MODEL_NAME`.

- The `/chat/` route is implemented in `app/routes/chat.py`. Pydantic models used:
  - `ChatRequest` (input): { query: str }
  - `ChatResponse` (output): { answer: str }

---

## Admin / developer endpoints (not currently implemented)

You may want to add the following admin endpoints (protected by auth) in future:

- `POST /admin/ingest` — trigger ingestion of data into ChromaDB
- `GET /admin/stats` — return vector-store stats (collection name, document count)
- `POST /admin/reset` — reset the vector store collection

---

## Quick checklist for a client developer

- Send `Content-Type: application/json` header
- Send JSON body with `query` string
- Expect JSON response with `answer` string or an error JSON
- Use `/docs` to explore and test the endpoint interactively

---

If you want, I can:
- Add `retrieved` and `metadata` fields to the response for debugging
- Implement admin endpoints for ingestion/stats
- Add an example Postman collection and a simple TypeScript/JavaScript client snippet

Which would you like next?