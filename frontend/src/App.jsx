import { useEffect, useState } from 'react';
import Home from './screens/Home';
import Live from './screens/Live';
import Navigation from './screens/Navigation';
import SOS from './screens/SOS';
import { speak } from './speech';

const NAMES = { home: 'Home', live: 'Live assistance', nav: 'Navigation', sos: 'Emergency SOS' };

export default function App() {
  const [screen, setScreen] = useState('home');

  useEffect(() => {
    if (screen !== 'home') speak(NAMES[screen]);
  }, [screen]);

  const go = (name) => () => setScreen(name);
  if (screen === 'live') return <Live go={go} />;
  if (screen === 'nav') return <Navigation go={go} />;
  if (screen === 'sos') return <SOS go={go} />;
  return <Home go={go} />;
}
