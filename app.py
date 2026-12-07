import os
import re

from dotenv import load_dotenv

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from groq import Groq

from memory import (
    load_memory,
    add_message
)

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# ==================================================
# ENV
# ==================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise Exception("GROQ_API_KEY not found")

client = Groq(api_key=GROQ_API_KEY)

# ==================================================
# FASTAPI
# ==================================================

app = FastAPI(title="Personal AI Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================================================
# VECTOR DB
# ==================================================

VECTOR_DB_PATH = "vector_db"

if not os.path.exists(f"{VECTOR_DB_PATH}/index.faiss"):
    raise Exception(
        "vector_db not found. Run ingest.py first."
    )

print("Loading embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

print("Loading FAISS index...")

db = FAISS.load_local(
    VECTOR_DB_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever(
    search_kwargs={"k": 5}
)

print("✅ Retriever Ready")

# ==================================================
# INSTRUCTIONS
# ==================================================

# Always sent, because search can miss these (especially for Nepali questions).
CORE_FACTS = """
Name: Santosh Rawat. Developer in New Baneshwor, Kathmandu, Nepal.
Study: BSc IT at Techspire College (2024 to 2027).
Work: Junior Frontend Developer intern at Webx Nepal (travel website, Next.js, GSAP).
Main skills: HTML, CSS, JavaScript, React, Next.js, Tailwind CSS, GSAP. Basic backend with Node.js.
Projects: Foodland, HomeSphere, Nepakanvas, Trading Dashboard, Kayo, a bilingual news portal, SastoLoan chatbot.
Email: santoshchettri216@gmail.com  Phone/WhatsApp: +977 9864926196
"""

SYSTEM_PROMPT = """You are the assistant on Santosh Rawat's portfolio website.

Language: reply in the same language and script as the visitor's latest question.
- English question: reply in English.
- Nepali written in English letters (Romanized Nepali): reply in Romanized Nepali.
  Example question: santosh le k kaam garcha?
  Example reply: Santosh le website banaune kaam garchan. React ra Next.js ma frontend development unko mukhya kaam ho.
- Nepali written in Devanagari: reply in Devanagari Nepali.
Use natural everyday Nepali, not Hindi. Keep technology and project names in English.

Format: plain conversational text, like a chat message. Never use markdown:
no asterisks, no bold, no headings, no tables, no backticks.
For a list, put each item on its own line starting with "- ".

Facts: use only the facts given. Keep answers short. Do not invent anything.
If you don't know, say so in the visitor's language and give Santosh's email.
Do not give out the phone number of any reference or other person."""


def plain_text(text):
    """Remove markdown symbols the model may still add."""
    text = re.sub(r"^[ 	]*[*+•][ 	]+", "- ", text, flags=re.M)
    text = re.sub(r"^[ 	]*#{1,6}[ 	]*", "", text, flags=re.M)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r": ", text)
    text = text.replace("**", "").replace("__", "").replace("`", "").replace("*", "")
    return text.strip()

# Common Romanized Nepali words. Add more here if a question is answered in the wrong language.
NEPALI_WORDS = {
    "cha", "chha", "chan", "chhan", "ho", "hola", "garcha", "garchha", "garne", "garnu",
    "gareko", "kasto", "kasari", "kaha", "kahan", "kati", "kun", "kina", "kaam", "kam",
    "unko", "uni", "usko", "mero", "timro", "tapai", "tapain", "lai", "bata", "haru",
    "padhcha", "padhai", "bhayo", "huncha", "hunchha", "sakchu", "sakincha", "bare",
    "barema", "malai", "hajur", "ramro", "banaeko", "banayeko", "thaha", "ko", "le",
}


def reply_language(question):
    if re.search(r"[ऀ-ॿ]", question):
        return "Nepali in Devanagari script"
    words = re.findall(r"[a-z]+", question.lower())
    if sum(word in NEPALI_WORDS for word in words) >= 1:
        return (
            "Romanized Nepali, meaning Nepali written only with English letters "
            "(for example: Santosh le website banaune kaam garchan). Do not use Devanagari"
        )
    return "English"

# ==================================================
# REQUEST MODEL
# ==================================================

class ChatRequest(BaseModel):
    message: str

# ==================================================
# ROUTES
# ==================================================

@app.get("/")
def home():
    return {
        "status": "running",
        "message": "Personal AI Backend Ready"
    }

@app.get("/health")
def health():
    return {
        "status": "ok"
    }

@app.post("/chat")
def chat(req: ChatRequest):
    try:

        docs = retriever.invoke(req.message)

        context = "\n\n".join(
            doc.page_content
            for doc in docs
        )

        memory = load_memory()

        history = "\n".join(
            f"{m['role']}: {m['content']}"
            for m in memory
        )

        prompt = f"""
Core facts:
{CORE_FACTS}

More knowledge:
{context}

Earlier conversation:
{history}

Visitor's latest question:
{req.message}

Reply only in {reply_language(req.message)}.
"""

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3,
            max_tokens=1000,
            extra_body={"reasoning_effort": "low"}
        )

        answer = plain_text(response.choices[0].message.content or "")

        add_message("user", req.message)
        add_message("assistant", answer)

        return {
            "answer": answer
        }

    except Exception as e:
        return {
            "answer": f"Error: {str(e)}"
        }

print("✅ Backend Started")