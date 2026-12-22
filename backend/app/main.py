"""Extract the published FAQ answers and retain the original PDF line coordinates."""
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import fitz
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from .config import settings


def read_faq(path):
    entries = []
    with fitz.open(path) as doc:
        for page in doc:
            current = None
            for block in page.get_text("dict", flags=0)["blocks"]:
                for line in block.get("lines", []):
                    text = "".join(s["text"] for s in line["spans"]).strip()
                    if text.startswith("Q:"):
                        current = dict(question=text[2:].strip(), page=page.number + 1,
                                       heading=line["bbox"], lines=[], boxes=[])
                        entries.append(current)
                    elif current and text and (text.startswith("A:") or current["lines"]):
                        current["lines"].append(text)
                        current["boxes"].append(line["bbox"])
    if len(entries) != 16 or any(not e["lines"] for e in entries):
        raise ValueError("Unexpected KLH FAQ layout")
    return entries[:10]


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def features(text):
    words = normalize(text).split()
    return {w for w in words if w not in "can i a the how what is my for to do and are there on in of".split()}


class QuestionIndex:
    """Fit binary TF-IDF on the PDF questions. Reject weak or ambiguous matches."""
    def __init__(self, rows):
        self.rows = rows
        self.exact = {normalize(row["question"]): i for i, row in enumerate(rows)}
        counts = Counter(w for row in rows for w in features(row["question"]))
        self.weights = {w: (1 + math.log((len(rows)+1)/(n+1)))**2 for w,n in counts.items()}
        self.terms = [features(row["question"]) for row in rows]

    def match(self, question):
        key = normalize(question)
        if key in self.exact:
            return self.exact[key]
        query = features(question)
        if not query:
            return None

        def weight(words):
            return sum(self.weights.get(w, 10) for w in words)

        scores = sorted(((weight(query & terms) / math.sqrt(weight(query)*weight(terms)), i)
                         for i, terms in enumerate(self.terms)), reverse=True)
        score, i = scores[0]
        if score >= 0.90 and score - scores[1][0] >= 0.15 and query <= self.terms[i]:
            return i
        return None


def render_evidence(path, row):
    with fitz.open(path) as doc:
        page = doc[row["page"] - 1]
        region = fitz.Rect(row["heading"])
        for box in row["boxes"]:
            rect = fitz.Rect(box)
            region |= rect
            page.draw_rect(rect, color=None, fill=(1, .86, .18), fill_opacity=.42, overlay=True)
        clip = (region + (-6, -4, 6, 4)) & page.rect
        return page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=clip).tobytes("png")


@lru_cache(maxsize=1)
def index():
    return QuestionIndex(read_faq(settings.regulations_pdf))


app = FastAPI(title="ACADEMIA AI API", version="2.0.0")
allowed_origins = [settings.frontend_origin]
if "localhost" in settings.frontend_origin:
    allowed_origins.append(settings.frontend_origin.replace("localhost", "127.0.0.1"))
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1200)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("Question must not be blank.")
        return question


@app.get("/api/health")
def health() -> dict:
    rows = index().rows
    return {"status": "ready", "document": settings.regulations_pdf.name,
            "indexed": True, "message": None, "faq_count": len(rows),
            "questions": [row["question"] for row in rows]}


@app.post("/api/ask")
def ask(request: AskRequest) -> dict:
    number = index().match(request.question)
    if number is None:
        return {"answer": "I couldn't match this to a question in the KLH PDF FAQs. Please choose a listed question.",
                "answer_type": "document", "sources": [], "follow_up_questions": []}
    row = index().rows[number]
    answer = " ".join(row["lines"])[2:].strip()
    return {"answer": answer, "answer_type": "document", "follow_up_questions": [],
            "sources": [{"type": "document", "document": settings.regulations_pdf.name,
                         "page": row["page"], "section": f"FAQs · Q{number+1}",
                         "source_number": 1, "faq_id": number+1, "excerpt": row["question"],
                         "chunk": row["question"] + "\n" + "\n".join(row["lines"])}]}


@app.get("/api/evidence/{number}.png")
def evidence(number: int):
    if not 1 <= number <= len(index().rows):
        raise HTTPException(status_code=404, detail="Unknown FAQ")
    return Response(render_evidence(settings.regulations_pdf, index().rows[number-1]),
                    media_type="image/png")


@app.get("/api/source")
def source() -> FileResponse:
    pdf_path: Path = settings.regulations_pdf
    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="The regulations PDF is not available.")
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=pdf_path.name,
        headers={"Content-Disposition": "inline"},
    )
