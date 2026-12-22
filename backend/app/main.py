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
    return entries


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


def keywords(text):
    ignore = set("please explain tell me about give more details information rule rules my can could would should must have has how many much need do does if below get with an for per as required requirement requirements at university klh student students from by will this that which when any available".split())
    aliases = {"exams": "exam", "examination": "exam", "examinations": "exam",
               "attendence": "attendance",  "credits": "credit",
               "internships": "internship", "courses": "course", "calculated": "calculation",
               "calculate": "calculation", "grades": "grade", "register": "registration",
               "waive": "waiver", "switch": "transfer", "change": "transfer"}
    return {aliases.get(w, w) for w in features(text) - ignore if len(w) > 1}


class PassageIndex:
    """Rank original text blocks locally so search never calls a metered service."""
    def __init__(self, path, faqs):
        self.rows = list(faqs)
        with fitz.open(path) as doc:
            for page in doc:
                if page.number + 1 in {faq["page"] for faq in faqs}:
                    continue
                for block in page.get_text("dict", flags=0)["blocks"]:
                    lines = []
                    for line in block.get("lines", []):
                        text = "".join(s["text"] for s in line["spans"]).strip()
                        if text and 40 <= line["bbox"][1] < page.rect.height - 41:
                            lines.append((text, line["bbox"]))
                    if not lines or (len(lines) == 1 and len(lines[0][0]) < 43 and ":" not in lines[0][0]):
                        continue
                    self.rows.append(dict(page=page.number+1, heading=lines[0][1],
                                          lines=[t for t, _ in lines], boxes=[b for _, b in lines]))
        self.terms = [keywords(r.get("question", "") + " " + " ".join(r["lines"])) for r in self.rows]
        counts = Counter(w for terms in self.terms for w in terms)
        self.idf = {w: math.log(1 + len(self.rows)/n) for w,n in counts.items()}

    def search(self, text):
        query = keywords(text)
        if not query:
            return []
        scores = []
        for i, terms in enumerate(self.terms):
            hits = query & terms
            if query & {"cgpa","sgpa","attendance"} and not hits & {"cgpa","sgpa","attendance"}:
                continue
            if not hits or len(hits) < len(query) * .45:
                continue
            row = self.rows[i]
            lead = row["lines"][0].partition(":")
            focus = keywords(row.get("question", lead[0] if lead[1] else ""))
            score = sum(self.idf[w] * (1.65 if w in focus else 1) for w in hits)
            scores.append((score * len(hits) / (1 + .006 * len(terms)), i))
        scores.sort(reverse=True)
        return [i for score,i in scores[:3] if score >= scores[0][0] * .68]


@lru_cache(maxsize=1)
def passages():
    return PassageIndex(settings.regulations_pdf, index().rows)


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
            "indexed": True, "message": None, "faq_count": len(rows), "passage_count": len(passages().rows),
            "questions": [row["question"] for row in rows[:10]]}


@app.post("/api/ask")
def ask(request: AskRequest) -> dict:
    number = index().match(request.question)
    matches = [number] if number is not None else passages().search(request.question)
    sources, answers = [], []
    for i in matches:
        row = passages().rows[i]
        question = row.get("question")
        answer = " ".join(row["lines"])
        if question:
            answer = answer[2:].strip()
        if answer in answers:
            continue
        answers.append(answer)
        sources.append({"type": "document", "document": settings.regulations_pdf.name,
                        "page": row["page"], "section": f"FAQs · Q{i+1}" if question else "KLH regulations",
                        "source_number": len(sources)+1, "faq_id": i+1,
                        "excerpt": question or answer[:180],
                        "chunk": (question + "\n" if question else "") + "\n".join(row["lines"])})
    if number is not None:
        answer = answers[0]
    elif answers:
        answer = "Related passages from the KLH PDF\n\n" + "\n\n".join(
            f"[{i}] {text}" for i, text in enumerate(answers, 1))
    else:
        answer = "I couldn't find a matching passage in the KLH PDF. Try a specific topic such as attendance, credits or internships."
    return {"answer": answer, "answer_type": "document", "sources": sources, "follow_up_questions": []}


@app.get("/api/evidence/{number}.png")
def evidence(number: int):
    if not 1 <= number <= len(passages().rows):
        raise HTTPException(status_code=404, detail="Unknown FAQ")
    return Response(render_evidence(settings.regulations_pdf, passages().rows[number-1]),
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
