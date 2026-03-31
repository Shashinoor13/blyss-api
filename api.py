from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from chatbot import ChatBot, ConversationState
from recommend import RecommendationService

PROJECT_ROOT = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_ROOT / "static"
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "recommendation_model.pkl"
DATA_PATH = PROJECT_ROOT / "outputs" / "data" / "customer_data_cleaned.csv"
README_PATH = PROJECT_ROOT / "Readme.md"
REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "customer_analysis.pdf"

app = FastAPI(title="Blyss Recommendation API", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

recommendation_service = RecommendationService(MODEL_PATH, DATA_PATH)
chatbot_engine = ChatBot()
chat_sessions: dict[str, ConversationState] = {}
chat_sessions_lock = Lock()


class RecommendRequest(BaseModel):
    customer_id: int = Field(..., description="Customer ID")
    top_n: int = Field(default=5, ge=1, le=10, description="Number of recommendations")


class ChatbotRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User query/message")
    session_id: str = Field(default="default", description="Conversation session identifier")
    reset: bool = Field(
        default=False, description="Reset conversation state for this session before handling message"
    )


class ChatbotResponse(BaseModel):
    session_id: str
    response: str
    active_intent: str | None = None
    awaiting_confirmation: bool = False
    missing_slots: list[str] = Field(default_factory=list)
    service_options: list[str] = Field(default_factory=list)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/view/readme")
def readme_view():
    return FileResponse(STATIC_DIR / "readme_view.html")


@app.get("/view/cleaned-data")
def cleaned_data_view():
    return FileResponse(STATIC_DIR / "data_view.html")


@app.post("/recommend")
def recommend(payload: RecommendRequest):
    try:
        recommendations = recommendation_service.recommend_for_customer(
            payload.customer_id, payload.top_n
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {
        "customer_id": payload.customer_id,
        "recommended_services": recommendations,
        "model_metrics": recommendation_service.model_metrics(),
    }


@app.post("/chatbot", response_model=ChatbotResponse)
def chatbot(payload: ChatbotRequest):
    session_id = payload.session_id.strip() or "default"
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="message must not be empty")

    with chat_sessions_lock:
        if payload.reset or session_id not in chat_sessions:
            chat_sessions[session_id] = ConversationState()

        chatbot_engine.state = chat_sessions[session_id]
        bot_response = chatbot_engine.handle_message(message)
        chat_sessions[session_id] = chatbot_engine.state

        state = chat_sessions[session_id]
        service_options: list[str] = []
        if state.active_intent == "booking" and "service" in state.missing_slots:
            service_options = sorted(chatbot_engine.service_names)

        return ChatbotResponse(
            session_id=session_id,
            response=bot_response,
            active_intent=state.active_intent,
            awaiting_confirmation=state.awaiting_confirmation,
            missing_slots=state.missing_slots,
            service_options=service_options,
        )


@app.get("/services")
def services():
    return {"services": sorted(chatbot_engine.service_names)}


@app.get("/resources/readme")
def get_readme():
    return PlainTextResponse(README_PATH.read_text(encoding="utf-8"))


@app.get("/resources/cleaned-data")
def get_cleaned_data():
    return PlainTextResponse(DATA_PATH.read_text(encoding="utf-8"))


@app.get("/resources/customer-analysis")
def get_customer_analysis_pdf():
    return FileResponse(
        REPORT_PATH,
        media_type="application/pdf",
    )
