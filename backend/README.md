# Hybrid GraphRAG Engine — Backend

Run locally:

```
cp .env.example .env   # fill in OPENAI_API_KEY
QDRANT_URL=memory uvicorn app.main:app --reload --port 8000
```
