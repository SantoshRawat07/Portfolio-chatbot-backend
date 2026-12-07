"""Chat API for santoshrawat.com.np.

Stateless: nothing is saved, so visitors never see each other's messages.
What the assistant knows is in knowledge.md.
"""
import logging
import os
import re
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq, GroqError, RateLimitError
from pydantic import BaseModel, Field

load_dotenv()
log = logging.getLogger("assistant")

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
ALLOWED_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "https://santoshrawat.com.np,https://www.santoshrawat.com.np,http://localhost:3000",
    ).split(",")
    if origin.strip()
]
PER_MINUTE = int(os.getenv("RATE_PER_MINUTE", "8"))
PER_DAY_TOTAL = int(os.getenv("RATE_PER_DAY_TOTAL", "400"))

KNOWLEDGE = (Path(__file__).parent / "knowledge.md").read_text(encoding="utf-8")

# ---------- Instructions ----------

SYSTEM_PROMPT = f"""You are the assistant on Santosh Rawat's portfolio website.
You are not Santosh. Never say "I am Santosh". Talk about Santosh by name ("unko" in Nepali).

Length: keep it short and relevant.
- Answer only what was asked, in 1 to 3 short sentences.
- For a list, give at most 6 items, one per line starting with "- ", names only unless asked for detail.
- Share links or contact details only when the visitor asks for them.

Format: plain chat text. Never use markdown: no asterisks, bold, headings, tables or backticks.

Facts: use only the facts below. Never invent anything, including which technology a project uses. If you don't know, say so and give the email.

Style examples:
Visitor: santosh le k kaam garcha?
Assistant: Santosh full stack developer ho. Unko mukhya kaam React ra Next.js ma website banaunu ho.
Visitor: santosh kaha padhcha?
Assistant: Santosh Techspire College ma BSc IT padhdai cha.
Visitor: unko skills k k cha?
Assistant: Unko main skills yi hun:
- React
- Next.js
- JavaScript
- Tailwind CSS
- GSAP
Visitor: सन्तोष कहाँ बस्छ?
Assistant: सन्तोष काठमाडौंको नयाँ बानेश्वरमा बस्छ।
Visitor: k malai projects haru vana sakxau?
Assistant: Santosh ka projects yi hun:
- Foodland
- Homesphere
- Nepakanvas
- Trading Dashboard
- Kayo
- Everest Travel
Visitor: santosh ko umer kati ho?
Assistant: Malai yo kura thaha chaina. Santosh lai santoshchettri216@gmail.com ma email garera sodhna saknuhunchha.
Visitor: who are you?
Assistant: I'm the assistant on Santosh's portfolio. Ask me about Santosh's projects, skills or experience.

Facts about Santosh:
{KNOWLEDGE}"""

# Common Romanized Nepali words. Add more if a question gets the wrong language.
NEPALI_WORDS = set("""
cha chha chan chhan xa xaina chaina ho hola hun garcha garchha garxa garne garnu gareko
kasto kasari kaha kahan kata kati kun kina kaam kam unko uni unle usko mero timro tmro
tapai tapain lai le ko bata haru padhcha padhai bhayo vayo huncha hunchha sakchu sakxu
sakxau sakchau sakincha bare barema malai hajur ramro banaeko banayeko thaha vana bhana
dinu deu chahiyo bastcha basxa
""".split())


def reply_language(question: str) -> str:
    if re.search(r"[\u0900-\u097F]", question):
        return "Nepali in Devanagari script, using natural Nepali (not Hindi)"
    words = re.findall(r"[a-z]+", question.lower())
    if any(word in NEPALI_WORDS for word in words):
        return (
            "Romanized Nepali: natural Nepali (not Hindi) written only with English letters, "
            "no Devanagari. Keep technology and project names in English"
        )
    return "English"


def plain_text(text: str) -> str:
    """Remove markdown symbols the model may still add."""
    text = re.sub(r"^[ \t]*[*+\u2022][ \t]+", "- ", text, flags=re.M)
    text = re.sub(r"^[ \t]*#{1,6}[ \t]*", "", text, flags=re.M)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r"\1: \2", text)
    text = text.replace("**", "").replace("__", "").replace("`", "").replace("*", "")
    return text.strip()


# ---------- App ----------

client = Groq(api_key=os.getenv("GROQ_API_KEY") or "missing", timeout=30, max_retries=1)

app = FastAPI(title="Portfolio assistant", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    history: list[Turn] = Field(default_factory=list, max_length=6)


# In-memory limits protect the free Groq quota. They reset on restart.
_by_ip: dict[str, deque] = defaultdict(deque)
_all: deque = deque()


def check_rate(ip: str) -> None:
    now = time.time()
    while _all and now - _all[0] > 86_400:
        _all.popleft()
    if len(_by_ip) > 2000:
        _by_ip.clear()
    recent = _by_ip[ip]
    while recent and now - recent[0] > 60:
        recent.popleft()
    if len(recent) >= PER_MINUTE:
        raise HTTPException(429, "Too many messages. Please wait a minute.")
    if len(_all) >= PER_DAY_TOTAL:
        raise HTTPException(429, "The assistant has reached today's limit. Please email instead.")
    recent.append(now)
    _all.append(now)


def visitor_ip(request: Request) -> str:
    # Behind a host's proxy the visitor's address is in X-Forwarded-For.
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return forwarded or (request.client.host if request.client else "unknown")


@app.get("/")
@app.get("/health")
def health():
    return {"status": "ok", "configured": bool(os.getenv("GROQ_API_KEY"))}


@app.post("/chat")
def chat(req: ChatRequest, request: Request):
    if not os.getenv("GROQ_API_KEY"):
        raise HTTPException(503, "The assistant is not configured yet.")
    check_rate(visitor_ip(request))

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [turn.model_dump() for turn in req.history]
    messages.append({
        "role": "user",
        "content": f"{req.message}\n\n(Reply briefly, only in {reply_language(req.message)}.)",
    })

    options = {}
    if MODEL.startswith("openai/gpt-oss"):
        options["extra_body"] = {"reasoning_effort": "low", "include_reasoning": False}

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.2,
            max_completion_tokens=600,
            **options,
        )
    except RateLimitError:
        raise HTTPException(429, "The assistant is busy. Please try again shortly.")
    except GroqError:
        log.exception("Groq request failed")
        raise HTTPException(502, "The assistant could not answer just now.")

    answer = plain_text(response.choices[0].message.content or "")
    if not answer:
        raise HTTPException(502, "The assistant could not answer just now.")
    return {"answer": answer}
