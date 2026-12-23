import { useAssistant } from '../useAssistant';

export default function Live({ go }) {
  const { videoRef, active, result, error, start, stop } = useAssistant();
  const top = result?.obstacles?.[0];
  const level = result?.overall_risk || 'Low';
  const box = top && result.frameW ? {
    left: (top.bbox[0] / result.frameW) * 100 + '%',
    top: (top.bbox[1] / result.frameH) * 100 + '%',
    width: ((top.bbox[2] - top.bbox[0]) / result.frameW) * 100 + '%',
    height: ((top.bbox[3] - top.bbox[1]) / result.frameH) * 100 + '%',
  } : null;
  const dist = top && top.distance_m != null ? top.distance_m + ' m ' : '';

  return (
    <main className="screen">
      <div className="bar">
        <h1>Live assistance</h1>
        <button className="btn sos" onClick={() => { stop(); go('sos')(); }}>SOS</button>
      </div>
      <div className="camera">
        <video ref={videoRef} playsInline muted aria-label="Camera view" />
        {!active && <div className="hint">Camera is off</div>}
        {box && (
          <div className={'box ' + top.risk_level} style={box}>
            <span className="chip">{top.object}{dist && ' · ' + dist}</span>
          </div>
        )}
      </div>
      <div className={'risk ' + level}>
        <span className="lvl">{level} risk</span>
        <span className="dist">{top ? (dist + (top.direction === 'center' ? 'ahead' : top.direction)) : 'Path clear'}</span>
      </div>
      <div className="card">
        <p className="message" aria-live="assertive">{result?.message || 'Press Start to begin.'}</p>
        {error && <p className="error" role="alert">{error}</p>}
      </div>
      <div className="row">
        <button className="btn primary grow2" onClick={start} disabled={active}>Start</button>
        <button className="btn outline grow1" onClick={stop}>Stop</button>
      </div>
      <button className="btn outline" onClick={() => { stop(); go('home')(); }}>Back to home</button>
    </main>
  );
}
