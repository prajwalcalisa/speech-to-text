import asyncio
import io
import os
import tempfile
from datetime import timezone
from typing import List, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session
from faster_whisper import WhisperModel
from gtts import gTTS

from database import Transcription, init_db, get_db

app = FastAPI(title="Multilingual Real-Time Speech-to-Text")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_SIZE = os.getenv("WHISPER_MODEL", "small")
whisper_model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")


@app.on_event("startup")
def on_startup():
    init_db()


class TranscriptionCreate(BaseModel):
    title: Optional[str] = "Live Session"
    content: str
    language_hint: Optional[str] = "Auto (Hindi/English)"


class TranscriptionUpdate(BaseModel):
    title: Optional[str] = None
    content: Optional[str] = None


class TranscriptionOut(BaseModel):
    id: int
    title: str
    content: str
    language_hint: str
    created_at: str

    class Config:
        from_attributes = True


def serialize_transcription(item: Transcription) -> TranscriptionOut:
    dt = item.created_at
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return TranscriptionOut(
        id=item.id,
        title=item.title,
        content=item.content,
        language_hint=item.language_hint,
        created_at=dt.isoformat(),
    )


def transcribe_file_sync(path: str):
    segments, info = whisper_model.transcribe(
        path,
        beam_size=1,
        vad_filter=False,
        initial_prompt="नमस्ते, welcome! Let's talk in Hindi and English together.",
    )
    text = " ".join(seg.text.strip() for seg in segments).strip()
    return text, info.language


@app.get("/")
def serve_ui():
    return FileResponse("../frontend/index.html")


@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    await websocket.accept()
    audio_buffer = bytearray()

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"]:
                audio_buffer.extend(message["bytes"])

                if len(audio_buffer) < 4000:
                    continue

                with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp:
                    tmp.write(audio_buffer)
                    tmp_path = tmp.name

                try:
                    full_text, detected_lang = await asyncio.to_thread(
                        transcribe_file_sync, tmp_path
                    )
                    if full_text:
                        await websocket.send_json({
                            "type": "partial",
                            "text": full_text,
                            "detected_language": detected_lang,
                        })
                except (WebSocketDisconnect, RuntimeError):
                    break
                except Exception as e:
                    print("Transcribe error:", repr(e), flush=True)
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

            elif message.get("text") == "RESET":
                audio_buffer.clear()

    except (WebSocketDisconnect, RuntimeError):
        pass


@app.post("/api/transcriptions", response_model=TranscriptionOut)
def create_transcription(payload: TranscriptionCreate, db: Session = Depends(get_db)):
    item = Transcription(
        title=payload.title or "Live Session",
        content=payload.content,
        language_hint=payload.language_hint or "Auto (Multilingual)",
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    return serialize_transcription(item)


@app.get("/api/transcriptions", response_model=List[TranscriptionOut])
def list_transcriptions(db: Session = Depends(get_db)):
    items = db.query(Transcription).order_by(Transcription.created_at.desc()).all()
    return [serialize_transcription(i) for i in items]


@app.put("/api/transcriptions/{item_id}", response_model=TranscriptionOut)
def update_transcription(item_id: int, payload: TranscriptionUpdate, db: Session = Depends(get_db)):
    item = db.query(Transcription).filter(Transcription.id == item_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Transcription not found")
    if payload.title is not None:
        item.title = payload.title
    if payload.content is not None:
        item.content = payload.content
    db.commit()
    db.refresh(item)
    return serialize_transcription(item)


@app.delete("/api/transcriptions/{item_id}")
def delete_transcription(item_id: int, db: Session = Depends(get_db)):
    item = db.query(Transcription).filter(Transcription.id == item_id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Transcription not found")
    db.delete(item)
    db.commit()
    return {"status": "deleted", "id": item_id}


@app.get("/api/tts")
def text_to_speech(text: str, lang: str = "hi"):
    tts = gTTS(text=text, lang=lang)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return StreamingResponse(buf, media_type="audio/mpeg")