"""FastAPI entrypoint for AI Vision Assist."""

import cv2
import httpx
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import config
from .detector import Detector

app = FastAPI(title='AI Vision Assist')
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ORIGINS,
    allow_methods=['*'],
    allow_headers=['*'],
)
detector = Detector()


@app.get('/api/health')
def health():
    return {'status': 'ok'}


@app.post('/api/detect')
async def detect(frame: UploadFile = File(...)):
    # Decode uploaded JPEG/PNG bytes directly in memory (stateless).
    data = np.frombuffer(await frame.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail='Invalid image')
    return detector.run(img)


class SOS(BaseModel):
    lat: float
    lng: float
    note: str = 'Pedestrian distress'


@app.post('/api/sos')
async def sos(body: SOS):
    link = f'https://www.google.com/maps?q={body.lat},{body.lng}'
    text = f'SOS from AI Vision Assist. {body.note}. Location: {link}'
    if not config.TELEGRAM_TOKEN:
        return {'sent': False, 'reason': 'Telegram not configured', 'text': text}
    url = f'https://api.telegram.org/bot{config.TELEGRAM_TOKEN}/sendMessage'
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.post(url, json={'chat_id': config.TELEGRAM_CHAT_ID, 'text': text})
    return {'sent': r.status_code == 200}
