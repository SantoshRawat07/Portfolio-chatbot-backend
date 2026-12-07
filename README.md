# Portfolio assistant (backend)

A small FastAPI chatbot for santoshrawat.com.np using Groq.
Answers in English, Romanized Nepali or Devanagari Nepali.
To change what it knows, edit `knowledge.md` and push.

## Run locally

    pip install -r requirements.txt
    cp .env.example .env        # add your GROQ_API_KEY
    uvicorn app:app --reload --port 8000

## Deploy on Render

- Language: Python 3
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
- Environment variable: `GROQ_API_KEY`
- Health check path: `/health`

A Dockerfile is included for hosts that prefer Docker.
