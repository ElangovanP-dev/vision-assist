import { useState } from 'react';
import { speak } from '../speech';

const PLACES = ['Main gate', 'Admin block', 'Library', 'Canteen'];

export default function Navigation({ go }) {
  const [dest, setDest] = useState(PLACES[1]);
  const [started, setStarted] = useState(false);

  const begin = () => {
    setStarted(true);
    speak('Route to ' + dest + ' will appear here once routing is connected');
  };

  return (
    <main className="screen">
      <div className="bar">
        <h1>Navigation</h1>
        <button className="btn sos" onClick={go('sos')}>SOS</button>
      </div>
      <label className="field">
        Where do you want to go?
        <select value={dest} onChange={(e) => setDest(e.target.value)}>
          {PLACES.map((p) => <option key={p}>{p}</option>)}
        </select>
      </label>
      <button className="btn primary" onClick={begin}>Start navigation</button>
      <div className="map" role="img" aria-label="Map area">Map comes next (Leaflet)</div>
      <div className="card">
        <p className="message" aria-live="polite">
          {started ? 'Walk to ' + dest : 'Choose a destination to begin.'}
        </p>
      </div>
      <button className="btn outline" onClick={go('home')}>Back to home</button>
    </main>
  );
}
