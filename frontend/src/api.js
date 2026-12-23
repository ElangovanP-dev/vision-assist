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
