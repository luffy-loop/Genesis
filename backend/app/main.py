from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from google import genai
from pydantic import BaseModel, Field, field_validator

from .config import settings
from .rag import AcademicAssistant
from .vector_store import RegulationsIndex


assistant: AcademicAssistant | None = None
initialization_error: str | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global assistant, initialization_error
    if not settings.gemini_api_key:
        initialization_error = "GEMINI_API_KEY is not configured. Add it to the project .env file."
    else:
        try:
            client = genai.Client(api_key=settings.gemini_api_key)
            index = RegulationsIndex(
                client=client,
                pdf_path=settings.regulations_pdf,
                index_dir=settings.index_dir,
                embedding_model=settings.gemini_embedding_model,
            )
            index.load_or_build()
            assistant = AcademicAssistant(client, settings.gemini_model, index)
            initialization_error = None
        except Exception as error:
            initialization_error = str(error)
    yield


app = FastAPI(title="ACADEMIA AI API", version="1.0.0", lifespan=lifespan)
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
    return {
        "status": "ready" if assistant else "setup_required",
        "document": settings.regulations_pdf.name,
        "indexed": bool(assistant and assistant.index.ready),
        "message": initialization_error,
    }


@app.post("/api/ask")
def ask(request: AskRequest) -> dict:
    if assistant is None:
        raise HTTPException(
            status_code=503,
            detail=initialization_error or "The academic regulations assistant is not ready.",
        )
    try:
        return assistant.answer(request.question.strip())
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Unable to generate an answer: {error}") from error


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
