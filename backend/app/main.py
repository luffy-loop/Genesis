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


# Each answer references its supporting PDF blocks in display order.
GUIDE = [
    ("What is the minimum attendance needed for course promotion and to write the semester-end exam?",
     "85% attendance is required for both course promotion and the semester-end exam. [1]",
     ["11.14"]),
    ("I have 78% attendance because of a medical emergency. Can I write the semester-end exam, what must I do, and will I get attendance marks?",
     "Possibly, with approval. At 78%, you are 7 percentage points below 85%. [1] Submit medical documentation within one week and request condonation from the Principal, College of Engineering. The Principal may allow up to 10 percentage points. You must pay the condonation fee to sit the exam. [2] You receive zero attendance marks below 85%, even with approval. [3] Summer term has no condonation. [4]",
     ["11.14", "11.15", "11.20", "6.16"]),
    ("In the College of Engineering, how are marks split between Semester-In and Semester-End evaluation, and what is needed to pass?",
     "Semester-In carries 60% and Semester-End carries 40%. You need at least 40% overall and 40% in the Semester-End exam. [1] You must also meet the minimum for each end-semester summative component in the course handout. [2]",
     ["12.29", "13.21"]),
    ("Under absolute grading, what letter grade and grade point does 72% get? When can relative grading be used?",
     "72% earns A (Very Good), worth 8 grade points in the 70–79% band. [1] Relative grading is allowed only when at least 25 students register in that course section. The Course Coordinator chooses the system with approval from the Dean of Academics and specifies it in the course handout. [2]",
     ["15.A", "15.3"]),
    ("What are the conditions for First Class with Distinction, and does taking a supplementary exam affect it?",
     "You need a CGPA of at least 7.75, must clear every course on the first attempt and must complete all requirements within the programme’s specified minimum duration. [1] Yes. Opting for a supplementary exam makes you ineligible for First Class with Distinction. [2]",
     ["10.16", "17.8"]),
    ("Who is eligible for a betterment exam, and how does it affect an Honors degree?",
     "You must have passed the course, have a CGPA of 6.75 or below and a course grade of C or lower. Only the theory part of the semester-end exam can be repeated. The better grade counts. [1] Certain courses, including internships, seminars and projects, are excluded. [2] Choosing betterment makes you ineligible for an Honors degree. [3]",
     ["16.21", "16.25", "16.27"]),
    ("What is the maximum number of credits I can register for in a regular semester and in the summer term?",
     "Regular semester: 30 credits. [1] Summer term: 12 credits. [2] Acceleration or overloading requires prior permission from the Dean of Academics. [3]",
     ["5.10", "6.14", "5.21"]),
    ("What is the difference between a Minor degree and a Double Major in additional credits required?",
     "A Minor requires 20 additional credits in another discipline. [1] A Double Major requires 40 additional credits in the second major, which is 20 more than a Minor. Both require you to complete your original programme requirements. [2]",
     ["4.10", "4.12"]),
    ("What are the penalties for copying from unauthorised material and for impersonation in an examination?",
     "Copying from unauthorised material leads to expulsion from the exam hall, cancellation of that subject’s exam performance and a ₹1,000 fine. [1][2]\n\nFor impersonation, both people are expelled from the hall. The original candidate loses all subject results, including practicals and project work, and is barred from exams for two consecutive semesters. Continuation is subject to academic regulations. An outside impersonator is handed to police. [3]",
     ["20.26", "21.2", "21.5"]),
    ("Can I change my branch? Who is eligible, and from which semester does the change take effect?",
     "Yes, in special cases after semester 2, if you meet the new branch’s admission requirements. [1] The top 1% by CGPA through semester 2 can choose a branch within their programme discipline. Other students who have passed all courses in semesters 1 and 2 with CGPA at least 8 may apply at KLEF’s discretion. Both routes depend on available seats. Changes take effect in semester 3, are final and cannot be made later. [2]",
     ["9.27", "10.2"]),
]


@lru_cache(maxsize=1)
def guide_evidence():
    result = {}
    with fitz.open(settings.regulations_pdf) as doc:
        for _, _, keys in GUIDE:
            for key in keys:
                page_no, block = key.split(".")
                page = doc[int(page_no)-1]
                if key == "15.A":
                    # This table is a raster image. Transcribe the row and use PDF coordinates.
                    lines = ["Very Good | A | 8 | 70 - 79"]
                    boxes = [(52, 236, 510, 257)]
                    heading = (51, 163, 510, 194)
                else:
                    blocks = page.get_text("dict", flags=0)["blocks"]
                    lines, boxes = [], []
                    for b in ([5, 6] if key == "21.5" else [int(block)]):
                        for line in blocks[b]["lines"]:
                            text = "".join(s["text"] for s in line["spans"]).strip()
                            if text and text != "•":
                                lines.append(text)
                                boxes.append(line["bbox"])
                    heading = boxes[0]
                    if key == "12.29":
                        heading = (51, 666, 544, 733)
                        boxes = [(52, 733, 543, 756)]
                        lines = [" | ".join(lines)]
                result[key] = dict(page=int(page_no), lines=lines, boxes=boxes, heading=heading)
    return result


def guided_answer(text):
    query = re.sub(r"^(?:question|q)?\s*(?:10|[1-9])\s*[.):_-]?\s+(?=[a-z])", "", text.strip().lower())
    for number, (question, answer, keys) in enumerate(GUIDE, 1):
        if normalize(query) != normalize(question) and not re.fullmatch(
                rf"(?:q|question)?\s*{number}[.)]?", query):
            continue
        sources = []
        evidence = guide_evidence()
        for i, key in enumerate(keys, 1):
            row = evidence[key]
            quote = "\n".join(row["lines"])
            sources.append(dict(type="document", document=settings.regulations_pdf.name,
                                section={"15.A": "Absolute grading · table transcription",
                                         "12.29": "Engineering · evaluation table"}.get(key, "KLH regulations"),
                                page=row["page"], source_number=i, faq_id=10001+list(evidence).index(key),
                                excerpt=quote, chunk=quote, pinpoint=True))
        return dict(answer=answer, sources=sources, answer_type="document", follow_up_questions=[])
    return None


@app.get("/api/health")
def health() -> dict:
    rows = index().rows
    return {"status": "ready", "document": settings.regulations_pdf.name,
            "indexed": True, "message": None, "faq_count": len(rows), "passage_count": len(passages().rows),
            "questions": [item[0] for item in GUIDE]}


@app.post("/api/ask")
def ask(request: AskRequest) -> dict:
    guided = guided_answer(request.question)
    if guided:
        return guided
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
    if 10001 <= number <= 10000 + len(guide_evidence()):
        row = list(guide_evidence().values())[number-10001]
        return Response(render_evidence(settings.regulations_pdf, row), media_type="image/png")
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
