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
    # PDF line rectangles in points, extracted from KLH_Document.pdf (Git blob 2f0c5f61).
    # Block numbering varies across PyMuPDF releases. Keep the verified page coordinates.
    return {
        "11.14": {
            "page": 11,
            "lines": ["Minimum Attendance: 85% attendance is required for course promotion and appearing for the semester-end exam."],
            "boxes": [[81,413.34,534.54,423.09]],
            "heading": [81,413.34,534.54,423.09],
        },
        "11.15": {
            "page": 11,
            "lines": ["Condonation: Up to 10% condonation by Principal, College of Engineering, is possible for medical emergencies with","proper documentation submitted within a week. Students will be levied a condonation fee to appear for the semester-","end exam."],
            "boxes": [[81,427.14,546.44,436.89],[81,440.94,544,450.69],[81,454.74,121.07,464.49]],
            "heading": [81,427.14,546.44,436.89],
        },
        "11.20": {
            "page": 11,
            "lines": ["Mark Distribution: Marks are awarded based on attendance ranges: 85-88% = 1 mark, 89-91% = 2 marks, and so on.","Below 85% results in zero marks, even with condonation."],
            "boxes": [[81,556.74,546.44,566.49],[81,570.54,306.3,580.29]],
            "heading": [81,556.74,546.44,566.49],
        },
        "6.16": {
            "page": 6,
            "lines": ["Attendance & Promotion: The same policies apply as in regular semesters, except that attendance condonation is","not available in the summer."],
            "boxes": [[81,382.36,546.5,392.36],[81,396.15,194.6,406.15]],
            "heading": [81,382.36,546.5,392.36],
        },
        "12.29": {
            "page": 12,
            "lines": ["College of Engineering | 60 | 40 | 40 | 40"],
            "boxes": [[52,733,543,756]],
            "heading": [51,666,544,733],
        },
        "13.21": {
            "page": 13,
            "lines": ["To pass in a course, student must meet or exceed the minimum passing marks specified for each end semester","summative assessment component mentioned in the course handout."],
            "boxes": [[81,582.55,546.53,592.55],[81,596.35,354.31,606.35]],
            "heading": [81,582.55,546.53,592.55],
        },
        "15.A": {
            "page": 15,
            "lines": ["Very Good | A | 8 | 70 - 79"],
            "boxes": [[52,236,510,257]],
            "heading": [51,163,510,194],
        },
        "15.3": {
            "page": 15,
            "lines": ["At the end of all evaluation components based on the performance of the student, each student is awarded based on","absolute/relative grading system. Relative grading is only applicable to a section of a course in which the number of","registered students is greater than or equal to 25. Choice of grading system is decided by the Course Coordinator with due","approval of Dean Academics and is specified in the course handout."],
            "boxes": [[51,67.76,546.45,77.76],[51,81.56,546.58,91.56],[51,95.36,546.5,105.36],[51,109.16,322.88,119.16]],
            "heading": [51,67.76,546.45,77.76],
        },
        "10.16": {
            "page": 10,
            "lines": ["First class with Distinction: CGPA greater than or equal to 7.75, provided the student has cleared all the courses","in first attempt and must have fulfilled all the program requirements in program specified minimum years duration."],
            "boxes": [[81,443.15,546.5,453.15],[81,456.95,541.78,466.95]],
            "heading": [81,443.15,546.5,453.15],
        },
        "17.8": {
            "page": 17,
            "lines": ["A student is not eligible for the award of a degree with first class with Distinction, if they opt for the","Supplementary option."],
            "boxes": [[81,264.56,546.44,274.56],[81,278.36,172.11,288.36]],
            "heading": [81,264.56,546.44,274.56],
        },
        "16.21": {
            "page": 16,
            "lines": ["A student may reappear for the semester-end examination for betterment, only in the theory part of a course to","improve their grade, provided that the student has passed the course, his/her CGPA is less than or equal to 6.75 and","the grade in the respective course is equal to or lower than a 'C'. In case of reappearing for a course, the best of the","two grades will be considered."],
            "boxes": [[81,469.75,546.57,479.75],[81,483.55,546.5,493.55],[81,497.35,546.5,507.35],[81,511.15,202.92,521.15]],
            "heading": [81,469.75,546.57,479.75],
        },
        "16.25": {
            "page": 16,
            "lines": ["A student cannot reappear for the semester-end examination in courses with an L-T-P-S structure such as 0-0-X-X,","0-0-X-0, 0-0-0-X, Social Internship, Technical Internship, Seminar, Term Paper, Project, Capstone Project,","Practice School, Industrial Internship."],
            "boxes": [[81,591.35,546.5,601.35],[81,605.15,546.47,615.15],[81,618.95,232.37,628.95]],
            "heading": [81,591.35,546.5,601.35],
        },
        "16.27": {
            "page": 16,
            "lines": ["A student is not eligible for the award of a Degree with Honors if they opt for the betterment option."],
            "boxes": [[81,644.75,482.05,654.75]],
            "heading": [81,644.75,482.05,654.75],
        },
        "5.10": {
            "page": 5,
            "lines": ["The maximum credit load per semester is 30."],
            "boxes": [[111,267.96,291.53,277.96]],
            "heading": [111,267.96,291.53,277.96],
        },
        "6.14": {
            "page": 6,
            "lines": ["Credit Limit: The maximum credit load for the summer term is 12."],
            "boxes": [[81,328.76,353.19,338.76]],
            "heading": [81,328.76,353.19,338.76],
        },
        "5.21": {
            "page": 5,
            "lines": ["Acceleration & Overloading: Students can accelerate their progress by taking courses from the next semester in","advance, or overload by taking more credits than the standard limit. Prior permission from the Dean of Academics","is required for either of these."],
            "boxes": [[81,644.35,546.5,654.35],[81,658.15,546.5,668.15],[81,671.95,199.3,681.95]],
            "heading": [81,644.35,546.5,654.35],
        },
        "4.10": {
            "page": 4,
            "lines": ["Minor: Minor degree can be awarded if student fulfills all the program requirements of their discipline and are","successful in completing a specified set of courses from another discipline through which they earn an additional 20","credits are eligible to get minor degree in that discipline."],
            "boxes": [[81,357.39,546.49,367.14],[81,370.23,546.44,379.98],[81,383.07,301.43,392.82]],
            "heading": [81,357.39,546.49,367.14],
        },
        "4.12": {
            "page": 4,
            "lines": ["Double Major: Double Major degree can be awarded if student earns 40 additional credits from the selected second","major stream in addition to fulfilling the requirements of their first major."],
            "boxes": [[81,405.66,546.44,415.41],[81,418.5,368.06,428.25]],
            "heading": [81,405.66,546.44,415.41],
        },
        "20.26": {
            "page": 20,
            "lines": ["Clause 3: Copying from any unauthorized material (e.g., paper, books, programmable calculators, palm computers) during","the exam."],
            "boxes": [[51,761.95,546.5,771.95],[51,775.75,89.88,785.75]],
            "heading": [51,761.95,546.5,771.95],
        },
        "21.2": {
            "page": 21,
            "lines": ["Penalty: Expulsion from the examination hall, cancellation of the exam performance in that subject, and a fine of Rs.","1000."],
            "boxes": [[51,47.76,546.48,57.76],[51,61.56,73.5,71.56]],
            "heading": [51,47.76,546.48,57.76],
        },
        "21.5": {
            "page": 21,
            "lines": ["Clause 6: Impersonation during the examination.","Penalty: Both the impersonator and the original candidate will be expelled from the exam hall. The original candidate's","performance will be cancelled in all subjects, including practical and project work, and they will be barred from exams for","two consecutive semesters. Continuation in the course is subject to academic regulations. The impersonator (if an outsider)","will be handed over to the police."],
            "boxes": [[51,237.36,248.76,247.36],[51,260.36,546.5,270.36],[51,274.16,546.5,284.16],[51,287.96,546.5,297.96],[51,301.76,184.59,311.76]],
            "heading": [51,237.36,248.76,247.36],
        },
        "9.27": {
            "page": 9,
            "lines": ["A student admitted to a particular Branch of the B.Tech. Program will normally continue studying in that branch until the","completion of the program. However, in special cases the KLEF may permit a student to change from one branch to","another after the second semester, provided s/he has fulfilled admission requirement for the branch into which the change","is requested."],
            "boxes": [[51,697.95,546.5,707.95],[51,711.75,546.46,721.75],[51,725.55,546.5,735.55],[51,739.35,100.99,749.35]],
            "heading": [51,697.95,546.5,707.95],
        },
        "10.2": {
            "page": 10,
            "lines": ["(a) Top 1% (based on CGPA until 2ndsemester) students will be permitted to change to any branch of their choice","within the program discipline.","(b) Apart from students mentioned in above clause, those who have successfully completed all the first and second","semester courses and with CGPA greater than or equal to 8 are also eligible to apply, but the change of Branch in","such case is purely at the discretion of the KLEF.","(c) All changes of Branch will be effective from third semester. Change of branch shall not be permitted thereafter.","(d) Change of branch once made will be final and binding on the student. No student will be permitted, under any","circumstances, to refuse the change of branch offered.","(e) Students in clause (a) and (b) may be permitted subject to the availability of seats in the desired branch."],
            "boxes": [[81,47.76,546.5,57.76],[81,61.56,201.55,71.56],[81,75.36,542.31,85.36],[81,89.16,536.75,99.16],[81,101.46,281.19,113.46],[81,115.26,544.44,127.26],[81,130.56,537.88,140.56],[81,142.86,300.31,154.86],[81,156.66,511.7,168.66]],
            "heading": [81,47.76,546.5,57.76],
        },
    }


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
