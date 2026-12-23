---
title: AI Vision Assist API
sdk: docker
app_port: 7860
---

# AI Vision Assist Backend

FastAPI + YOLOv8 stateless API for obstacle detection, distance/direction estimation, risk scoring, and Telegram SOS alerts.

## Local run

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Tests

```bash
pytest
```
