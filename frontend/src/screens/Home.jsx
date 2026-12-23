export default function Home({ go }) {
  return (
    <main className="screen">
      <h1>Vision Assist</h1>
      <div className="card">
        <p>Camera, voice and vibration guide you around obstacles.</p>
      </div>
      <button className="btn primary" onClick={go('live')}>Start assistance</button>
      <button className="btn outline" onClick={go('nav')}>Navigation</button>
      <div style={{ flex: 1 }} />
      <button className="btn sos" style={{ minHeight: 68 }} onClick={go('sos')}>Emergency SOS</button>
    </main>
  );
}
