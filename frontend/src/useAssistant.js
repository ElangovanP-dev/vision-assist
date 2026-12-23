import { useCallback, useEffect, useRef, useState } from 'react';
import { detect } from './api';
import { speak, vibrate } from './speech';

const INTERVAL_MS = 300;

export function useAssistant() {
  const videoRef = useRef(null);
  const canvasRef = useRef(document.createElement('canvas'));
  const running = useRef(false);
  const [active, setActive] = useState(false);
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
      setResult({ ...data, frameW: canvas.width, frameH: canvas.height });
      setError('');
      if (data.overall_risk !== 'Low') speak(data.message, data.overall_risk === 'High');
      vibrate(data.overall_risk);
    } catch (e) {
      setError(e.message);
    }
    setTimeout(loop, Math.max(0, INTERVAL_MS - (Date.now() - started)));
  }, []);

  const start = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
        audio: false,
      });
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      speak('Assistance started');
      running.current = true;
      setActive(true);
      loop();
    } catch (e) {
      setError('Camera not available. Allow camera access and use HTTPS.');
    }
  };

  const stop = useCallback(() => {
    running.current = false;
    setActive(false);
    videoRef.current?.srcObject?.getTracks().forEach((t) => t.stop());
  }, []);

  useEffect(() => stop, [stop]);
  return { videoRef, active, result, error, start, stop };
}
