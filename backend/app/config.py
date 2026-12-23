"""Environment-based configuration for the AI Vision Assist backend."""

import os

FOCAL_PX = float(os.getenv('FOCAL_PX', '700'))  # calibrate using GUIDE.md section 5.7
CONF = float(os.getenv('CONF', '0.35'))
MODEL_PATH = os.getenv('MODEL_PATH', 'yolov8n.pt')
ORIGINS = os.getenv('ALLOWED_ORIGINS', 'http://localhost:5173').split(',')
TELEGRAM_TOKEN = os.getenv('TELEGRAM_TOKEN', '')
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID', '')
