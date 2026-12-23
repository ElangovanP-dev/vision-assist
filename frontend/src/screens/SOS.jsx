import { useRef, useState } from 'react';
import { sendSOS } from '../api';
import { speak } from '../speech';

const HOLD_MS = 2000;
const CONTACTS = ['Guardian', 'Campus security', 'Emergency services 112'];

export default function SOS({ go }) {
  const timer = useRef(null);
  const [holding, setHolding] = useState(false);
  const [status, setStatus] = useState('Hold the red button for 2 seconds.');

  const trigger = () => {
    setStatus('Getting your location...');
    navigator.geolocation.getCurrentPosition(
      async (pos) => {
        try {
          const r = await sendSOS(pos.coords.latitude, pos.coords.longitude);
          const msg = r.sent ? 'SOS sent' : 'SOS could not be sent. Call 112';
          setStatus(msg);
          speak(msg, true);
        } catch (e) {
          setStatus('SOS failed. Call 112');
          speak('SOS failed. Call 112', true);
        }
      },
      () => { setStatus('Location unavailable. Call 112'); speak('Location unavailable. Call 112', true); },
      { enableHighAccuracy: true, timeout: 8000 },
    );
  };

  const press = () => {
    setHolding(true);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => { setHolding(false); trigger(); }, HOLD_MS);
  };
  const release = () => { setHolding(false); clearTimeout(timer.current); };
  const onKeyDown = (e) => { if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) press(); };
  const onKeyUp = (e) => { if (e.key === ' ' || e.key === 'Enter') release(); };

  return (
    <main className="screen">
      <h1>Emergency SOS</h1>
      <button
        className={'sos-big' + (holding ? ' holding' : '')}
        onPointerDown={press} onPointerUp={release} onPointerLeave={release}
        onKeyDown={onKeyDown} onKeyUp={onKeyUp}
        aria-label="Send SOS. Press and hold for 2 seconds."
      >
        {holding ? 'Hold...' : 'SOS'}
      </button>
      <p className="message" aria-live="assertive" style={{ textAlign: 'center', margin: 0 }}>{status}</p>
      <div className="card">
        <strong>Trusted contacts</strong>
        <ul className="contacts">{CONTACTS.map((c) => <li key={c}>{c}</li>)}</ul>
      </div>
      <a className="btn primary link" href="tel:112">Call 112</a>
      <button className="btn outline" onClick={go('home')}>Cancel</button>
    </main>
  );
}
