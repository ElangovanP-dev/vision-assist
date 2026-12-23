let lastText = '';
let lastTime = 0;

export function speak(text, urgent = false) {
  if (!('speechSynthesis' in window)) return;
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
