# AI Vision Assist: Zero-to-Deployment Build Guide

*Phase II developer guide for Elangovan P and team, December 2026*

## 1. What you are building

A web app that runs on an Android phone. The camera sends a small frame 3 to 4 times per second to a FastAPI server. YOLOv8 finds obstacles, the server estimates distance and direction, scores the risk (Low, Medium, High), and returns a short sentence. The phone speaks it and vibrates. Two extra features: GPS walking navigation and an SOS button.

```
Phone camera -> frame (JPEG, 640px) -> POST /api/detect -> YOLOv8
  -> distance + direction -> risk score -> advice text
  -> phone speaks (Web Speech) + vibrates
```

Design rules: keep the backend stateless (one frame in, one JSON out), keep the frontend thin, keep every secret in environment variables.

## 2. Team split (4 members)

| Member | Owns |
| --- | --- |
| 1 | Backend: detector, distance, risk engine, API |
| 2 | Frontend: camera loop, speech, vibration, accessible UI |
| 3 | Navigation (Leaflet + routing) and SOS (Telegram) |
| 4 | Model training, testing, metrics, deployment, report |

Everyone must be able to explain the whole pipeline in the viva, so review each other’s pull requests.

## 3. Day-1 setup

Install Python 3.11, Node.js 20 LTS, Git and VS Code. Create a GitHub repo (private until submission).

```bash
git clone <your-repo-url> vision-assist && cd vision-assist
mkdir backend frontend
git checkout -b dev
```

Workflow: `ma``in` is always demo-ready, work happens on `dev`, each person uses a branch like `feat/risk-engine` and opens a pull request into `dev`.

## 4. Repository layout

```
vision-assist/
  backend/
    app/
      __init__.py
      config.py
      distance.py
      risk.py
      detector.py
      main.py
    tests/test_risk.py
    requirements.txt
    Dockerfile
    README.md
  frontend/
    src/ (App.jsx, api.js, speech.js, useAssistant.js, navigation.js)
  .gitignore
```

Put `.env`, `venv/`, `node_modules/` and `*.pt` model files (except small ones you need) in `.gitignore`.

## 5. Backend, step by step

### 5.1 Install

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install fastapi uvicorn[standard] ultralytics opencv-python-headless python-multipart httpx numpy pytest
pip freeze > requirements.txt
```

Use `opencv-python-headless` (no GUI libraries), which also makes the Docker image smaller.

### 5.2 `app/config.py`

```python
import os

FOCAL_PX = float(os.getenv('FOCAL_PX', '700'))   # calibrate, see 5.7
CONF = float(os.getenv('CONF', '0.35'))
MODEL_PATH = os.getenv('MODEL_PATH', 'yolov8n.pt')
ORIGINS = os.getenv('ALLOWED_ORIGINS', 'http://localhost:5173').split(',')
TELEGRAM_TOKEN = os.getenv('TELEGRAM_TOKEN', '')
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID', '')
```

### 5.3 `app/distance.py`

A single camera cannot measure depth, so estimate it with the pinhole formula: `distance = real_height x focal_length / box_height_in_pixels`.

```python
KNOWN_HEIGHT_M = {
    'person': 1.7, 'chair': 0.9, 'car': 1.5, 'bus': 3.0, 'truck': 3.0,
    'bicycle': 1.0, 'motorcycle': 1.1, 'dog': 0.5, 'bench': 0.9,
    'fire hydrant': 0.8, 'stop sign': 0.75, 'traffic light': 0.8,
}


def estimate_distance(class_name, box_height_px, focal_px):
    real = KNOWN_HEIGHT_M.get(class_name)
    if real is None or box_height_px <= 0:
        return None
    return real * focal_px / box_height_px


def direction(x1, x2, frame_w):
    centre = (x1 + x2) / 2 / frame_w
    if centre < 0.4:
        return 'left'
    if centre > 0.6:
        return 'right'
    return 'center'
```

Limitation to state honestly in the report: accuracy drops when an object is cut off at the frame edge or the person is sitting. Mention it under future work (depth models such as MiDaS).

### 5.4 `app/risk.py`

This matches your report: below 30 is Low, 30 to 69 is Medium, 70 and above is High, and anything under 1 m or a vehicle in your path is an emergency (100).

```python
VEHICLES = {'car', 'bus', 'truck', 'motorcycle'}
SEVERITY = {
    'car': 40, 'bus': 40, 'truck': 40, 'motorcycle': 35, 'bicycle': 30,
    'person': 15, 'dog': 15, 'chair': 10, 'bench': 10,
}
DIST_POINTS = [(2, 35), (3, 25), (5, 15)]      # (below metres, points)
DIR_POINTS = {'center': 25, 'left': 5, 'right': 5}


def level(score):
    if score >= 70:
        return 'High'
    if score >= 30:
        return 'Medium'
    return 'Low'


def score_obstacle(cls, dist, side):
    if dist is not None and dist < 1.0:
        return 100
    if cls in VEHICLES and side == 'center' and (dist is None or dist < 6):
        return 100
    pts = SEVERITY.get(cls, 10)
    if dist is None:
        pts += 10
    else:
        pts += next((p for limit, p in DIST_POINTS if dist < limit), 5)
    return min(100, pts + DIR_POINTS[side])


def advise(obstacles):
    if not obstacles:
        return 'Path clear'
    top = obstacles[0]
    if top['risk_level'] == 'Low':
        return 'Continue'
    if top['distance_m'] is not None and top['distance_m'] < 1.0:
        return 'Stop'
    if top['direction'] == 'center':
        left = sum(o['direction'] == 'left' for o in obstacles)
        right = sum(o['direction'] == 'right' for o in obstacles)
        return 'Move right' if left > right else 'Move left'
    return 'Continue with care'


def build_message(top, advice):
    if top is None:
        return 'Path clear'
    side = top['direction']
    where = 'ahead' if side == 'center' else 'on your ' + side
    dist = '' if top['distance_m'] is None else str(top['distance_m']) + ' metres '
    return top['object'] + ' ' + dist + where + '. ' + advice
```

### 5.5 `app/detector.py`

```python
import time

import numpy as np
from ultralytics import YOLO

from .config import CONF, FOCAL_PX, MODEL_PATH
from .distance import direction, estimate_distance
from .risk import advise, build_message, level, score_obstacle


class Detector:
    def __init__(self):
        self.model = YOLO(MODEL_PATH)

    def run(self, frame: np.ndarray) -> dict:
        start = time.perf_counter()
        h, w = frame.shape[:2]
        result = self.model(frame, conf=CONF, imgsz=640, verbose=False)[0]
        obstacles = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            name = self.model.names[int(box.cls[0])]
            dist = estimate_distance(name, y2 - y1, FOCAL_PX)
            side = direction(x1, x2, w)
            score = score_obstacle(name, dist, side)
            obstacles.append({
                'object': name,
                'confidence': round(float(box.conf[0]), 2),
                'distance_m': None if dist is None else round(dist, 1),
                'direction': side,
                'risk_score': score,
                'risk_level': level(score),
                'bbox': [round(v) for v in (x1, y1, x2, y2)],
            })
        obstacles.sort(key=lambda o: o['risk_score'], reverse=True)
        top = obstacles[0] if obstacles else None
        advice = advise(obstacles)
        return {
            'overall_risk': top['risk_level'] if top else 'Low',
            'advice': advice,
            'message': build_message(top, advice),
            'obstacles': obstacles[:5],
            'inference_ms': round((time.perf_counter() - start) * 1000, 1),
        }
```

### 5.6 `app/main.py` (also create an empty `app/__init__.py`)

```python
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
```

Sending a JPEG as multipart is lighter than base64 JSON, which matters on mobile data.

### 5.7 Run, test, calibrate

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/docs`, use the `/api/detect` form to upload any photo of a person, and check the JSON.

Calibrate the focal length once: stand a person exactly 3 m from the phone, photograph them head to toe, read the box height in pixels (`bbox` y2 minus y1), then compute `FOCAL_PX = box_height_px x 3 / 1.7`. Put the result in your `.env`. Repeat at 1, 2, 3 and 5 m and record the error for your report.

### 5.8 Unit tests: `tests/test_risk.py`

```python
from app.risk import level, score_obstacle


def test_close_object_is_emergency():
    assert score_obstacle('chair', 0.8, 'left') == 100


def test_vehicle_in_path_is_emergency():
    assert score_obstacle('car', 4, 'center') == 100


def test_person_centre_two_metres_is_medium():
    assert level(score_obstacle('person', 2.1, 'center')) == 'Medium'


def test_far_side_object_is_low():
    assert level(score_obstacle('chair', 8, 'left')) == 'Low'
```

Run with `pytest` from the `backend` folder. Tests like these are strong evidence for the report’s testing chapter.

## 6. Frontend, step by step

```bash
cd ../frontend
npm create vite@latest . -- --template react
npm install
npm install react-leaflet leaflet
```

Create `frontend/.env`: `VITE_API_URL=http://localhost:8000`

### 6.1 `src/api.js`

```js
const API = import.meta.env.VITE_API_URL || 'http://localhost:8000';

export async function detect(blob) {
  const form = new FormData();
  form.append('frame', blob, 'frame.jpg');
  const res = await fetch(API + '/api/detect', { method: 'POST', body: form });
  if (!res.ok) throw new Error('Detection failed: ' + res.status);
  return res.json();
}

export async function sendSOS(lat, lng) {
  const res = await fetch(API + '/api/sos', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ lat, lng }),
  });
  return res.json();
}
```

### 6.2 `src/speech.js`

Alert fatigue is a real problem for blind users, so repeated messages are suppressed and urgent ones interrupt.

```js
let lastText = '';
let lastTime = 0;

export function speak(text, urgent = false) {
  const now = Date.now();
  if (!urgent && text === lastText && now - lastTime < 4000) return;
  if (urgent) window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = 1.05;
  window.speechSynthesis.speak(utterance);
  lastText = text;
  lastTime = now;
}

export function vibrate(level) {
  if (!('vibrate' in navigator)) return;
  if (level === 'High') navigator.vibrate([400, 120, 400]);
  else if (level === 'Medium') navigator.vibrate(150);
}
```

### 6.3 `src/useAssistant.js` (camera and detection loop)

The loop waits for each response before sending the next frame, so requests never pile up.

```js
import { useCallback, useEffect, useRef, useState } from 'react';
import { detect } from './api';
import { speak, vibrate } from './speech';

const INTERVAL_MS = 300;

export function useAssistant() {
  const videoRef = useRef(null);
  const canvasRef = useRef(document.createElement('canvas'));
  const running = useRef(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');

  const loop = useCallback(async () => {
    if (!running.current) return;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const started = Date.now();
    try {
      canvas.width = 640;
      canvas.height = Math.round((640 * video.videoHeight) / video.videoWidth);
      canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise((ok) => canvas.toBlob(ok, 'image/jpeg', 0.7));
      const data = await detect(blob);
      setResult(data);
      setError('');
      if (data.overall_risk !== 'Low') {
        speak(data.message, data.overall_risk === 'High');
      }
      vibrate(data.overall_risk);
    } catch (e) {
      setError(e.message);
    }
    setTimeout(loop, Math.max(0, INTERVAL_MS - (Date.now() - started)));
  }, []);

  const start = async () => {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment' },
      audio: false,
    });
    videoRef.current.srcObject = stream;
    await videoRef.current.play();
    speak('Assistance started');
    running.current = true;
    loop();
  };

  const stop = () => {
    running.current = false;
    videoRef.current?.srcObject?.getTracks().forEach((t) => t.stop());
  };

  useEffect(() => stop, []);
  return { videoRef, result, error, start, stop };
}
```

Speech and vibration only work after a user tap, which is why `start` is bound to a button.

### 6.4 `src/App.jsx`

```jsx
import { useAssistant } from './useAssistant';

export default function App() {
  const { videoRef, result, error, start, stop } = useAssistant();
  return (
    <main>
      <video ref={videoRef} playsInline muted />
      <button onClick={start}>Start assistance</button>
      <button onClick={stop}>Stop</button>
      <p aria-live='assertive'>{result?.message}</p>
      {error && <p role='alert'>{error}</p>}
    </main>
  );
}
```

Accessibility checklist for the UI: very large buttons (at least 64 px), high contrast, `aria-live` on result text, no feature that needs the screen to be seen, and a screen-reader-friendly SOS button placed at the bottom edge.

## 7. Navigation

Use Leaflet with OpenStreetMap tiles for the map and a free walking-route service for directions. The FOSSGIS walking server is a good fit for demos (verify it is still available and respect its fair-use policy).

```js
// src/navigation.js
export async function getRoute(from, to) {
  const url =
    'https://routing.openstreetmap.de/routed-foot/route/v1/foot/' +
    from.lng + ',' + from.lat + ';' + to.lng + ',' + to.lat +
    '?overview=full&geometries=geojson&steps=true';
  const res = await fetch(url);
  const data = await res.json();
  const route = data.routes[0];
  return { distance: route.distance, line: route.geometry, steps: route.legs[0].steps };
}

export function metres(a, b) {
  const R = 6371000;
  const rad = (d) => (d * Math.PI) / 180;
  const dLat = rad(b.lat - a.lat);
  const dLng = rad(b.lng - a.lng);
  const h =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(rad(a.lat)) * Math.cos(rad(b.lat)) * Math.sin(dLng / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(h));
}
```

How it works: call `navigator.geolocation.watchPosition` to get the live position. Keep an index of the current step. Each step has `maneuver.location` as \[lng, lat\], `maneuver.modifier` such as left or right, and `name`. When `metres(position, nextStepLocation)` is under 20, speak the instruction (for example, turn left onto Main Walkway) and move to the next step. Obstacle alerts always take priority over route instructions, so call `speak(..., true)` only for High risk.

## 8. SOS with Telegram (free, real)

1. In Telegram open **@BotFather**, send `/newbot`, copy the **token**.
2. Send any message to your new bot, then open `https://api.telegram.org/bot<TOKEN>/getUpdates` and copy your **chat id** (a family member can create a group with the bot and use that group id).
3. Put both in `backend/.env` as `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID`.
4. The frontend calls `sendSOS(lat, lng)` when the SOS button is held for 2 seconds, then speaks the confirmation.

Never commit the token. If it leaks, revoke it in BotFather. Also keep the real emergency number (112) as a dial link on the SOS screen, because a prototype must not be the only path to help.

## 9. Custom model for potholes, stairs and kerbs

Pretrained YOLOv8n knows 80 COCO classes (person, car, chair...), but not potholes or stairs.

1. Download a dataset in YOLOv8 format from Roboflow Universe or Kaggle (search pothole, stairs, kerb). Keep the licence notes for the report.
2. Train in Google Colab (free GPU):

```python
!pip install ultralytics
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
model.train(data='/content/dataset/data.yaml', epochs=50, imgsz=640, batch=16)
metrics = model.val()
print('mAP50:', metrics.box.map50)
```

3. Download `runs/detect/train/weights/best.pt` and save it as `backend/models/hazards.pt`.
4. Fine-tuned models forget the old classes, so run **two models** and merge the detections: the COCO model for people and vehicles, and your hazard model for potholes and stairs. In `Detector`, load both and loop over both result lists.
5. Add hazard classes to `SEVERITY` and `KNOWN_HEIGHT_M` (stairs ahead should score 85, pothole under 2 m about 65, as in your risk chart).

Report precision, recall and mAP50 per class, plus the training set size.

## 10. Testing and the numbers your report needs

Collect real evidence; Phase I only claimed that all tests passed.

| Metric | How to measure |
| --- | --- |
| Detection accuracy | `model.val()` on at least 200 labelled campus images: precision, recall, mAP50 |
| Latency | Log `inference_ms` plus total round trip; report median and 95th percentile |
| Throughput | Frames per second end to end on a real phone and network |
| Distance error | Objects at 1, 2, 3, 5 m, 10 samples each: mean absolute error |
| Risk correctness | 50 labelled scenes with expected level: confusion matrix and accuracy |
| Alert correctness | Checklist: each level gives the right speech and vibration |
| Robustness | Day, evening, indoor, outdoor, motion blur: note failures |

Targets that are realistic on a free CPU server: 3 to 5 FPS and 300 to 700 ms round trip. If it is slower, lower the frame width to 480 or move inference into the browser later with ONNX Runtime Web.

User acceptance: have 3 to 5 classmates walk a short route blindfolded-safe (supervised, in a safe area) or simply review recorded clips, and collect a 5-question feedback form. Say clearly that this is not a clinical evaluation.

## 11. Deployment

Backend on Hugging Face Spaces (Docker, free CPU tier), frontend on Vercel or Netlify (free, HTTPS built in). Free-tier limits change, so check the current limits before the demo day.

### 11.1 `backend/Dockerfile`

```dockerfile
FROM python:3.11-slim
RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .
USER user
ENV YOLO_CONFIG_DIR=/tmp/yolo
EXPOSE 7860
CMD ['uvicorn', 'app.main:app', '--host', '0.0.0.0', '--port', '7860']
```

Important: in a real Dockerfile the CMD list must use double quotes (JSON form), so retype that last line with double quotes in your file.

Test locally: `docker build -t vision-api . && docker run -p 7860:7860 vision-api`.

### 11.2 Hugging Face Space

1. Create a Space, choose **Docker**.
2. Put this at the top of `backend/README.md`:

```
---
title: AI Vision Assist API
sdk: docker
app_port: 7860
---
```

3. Push the `backend` folder contents to the Space repo with git.
4. In Space **Settings, Variables and secrets** add `ALLOWED_ORIGINS` (your Vercel URL), `FOCAL_PX`, `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`.
5. Your API will be at `https://<user>-<space>.hf.space`. Check `/api/health`.

### 11.3 Frontend on Vercel

1. Push to GitHub, import the repo in Vercel, set root directory to `frontend`.
2. Add the environment variable `VITE_API_URL` with the Space URL.
3. Deploy. You get an HTTPS URL, which camera, GPS and vibration require.
4. Add that URL to the backend `ALLOWED_ORIGINS` and restart the Space.

### 11.4 Backup plan for demo day

Free services can sleep or slow down. Prepare: (a) run the backend on your laptop and expose it with `cloudflared tunnel --url http://localhost:8000` (HTTPS, free), (b) a recorded demo video, (c) screenshots. A paid VPS is not needed.

## 12. Phone test checklist

- Use **Android Chrome**. iPhone Safari does not support the Vibration API.
- The page must be HTTPS and you must tap Start before audio and vibration work.
- Set Chrome site permissions for camera and location to Allow.
- Test with earphones in one ear so ambient sound is still audible; mention this safety point in the report.
- Test with a full battery and then at 30 percent (battery drain from camera plus GPS is a finding to report).
- Try slow mobile data, because latency changes.

## 13. Viva preparation

Be ready to answer:

1. **Why YOLOv8n?** Smallest and fastest variant, enough accuracy for a phone-camera prototype, easy to deploy on CPU.
2. **How do you get distance from one camera?** Pinhole model with known object heights and a calibrated focal length; errors reported in the results.
3. **How is risk decided?** Class severity plus distance plus direction, thresholds 30 and 70, emergency rule under 1 m or a vehicle in path.
4. **Why a web app, not a mobile app?** No install, works on any phone, faster to iterate; limitations are iOS vibration and browser background restrictions.
5. **What if the network drops?** Say what happens (the app reports the error and speaks a warning); name offline inference as future work.
6. **What are the safety limits?** Prototype only, not a replacement for a cane, not clinically validated.
7. **What is your contribution?** Each member explains the module they owned.

## 14. Order of work

1. Repo, backend skeleton, `/api/health`, first test passing.
2. `/api/detect` returning real JSON from an uploaded photo.
   1. Frontend camera loop speaking messages on a laptop webcam.
3. Calibrate distance, write the risk tests.
4. Deploy a first version early (week 3), then keep improving. Deploying late is the most common reason demos fail.
5. Navigation, SOS, custom hazard model.
6. Run the measurements in section 10, then write results into the report.
7. Freeze features two weeks before the review, fix bugs only, record the backup video.
