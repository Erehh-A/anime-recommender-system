import React, { useEffect, useState } from 'react';
import CyberAtmosphere from './components/CyberAtmosphere';
import Navbar from './components/Navbar';
import Footer from './components/Footer';
import MadaraEye from './components/MadaraEye';
import Home from './pages/Home';
import BeginnerMode from './pages/BeginnerMode';
import ExperiencedMode from './pages/ExperiencedMode';
import Discovery from './pages/Discovery';
import RecommendationResults from './pages/RecommendationResults';
import Methodology from './pages/Methodology';

const VALID_PAGES = ['home', 'discover', 'beginner', 'experienced', 'results', 'about'];

function getPageFromHash() {
  const hash = window.location.hash.replace(/^#\/?/, '').toLowerCase();
  if (hash === 'methodology') return 'about';
  return VALID_PAGES.includes(hash) ? hash : 'home';
}

export default function App() {
  const [activePage, setActivePage] = useState(getPageFromHash);
  const [resultState, setResultState] = useState(null);

  useEffect(() => {
    const onHashChange = () => {
      setActivePage(getPageFromHash());
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  const navigate = (pageId) => {
    const target = VALID_PAGES.includes(pageId) ? pageId : 'home';
    window.location.hash = target === 'home' ? '#/' : `#/${target}`;
    setActivePage(target);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleResults = (newResultState) => {
    setResultState(newResultState);
    navigate('results');
  };

  return (
    <div className="app-shell">
      <CyberAtmosphere activePage={activePage} />
      <Navbar activePage={activePage} onNavigate={navigate} />

      <main className="main-content" key={activePage}>
        {activePage === 'home' && <Home onNavigate={navigate} />}
        {activePage === 'discover' && <Discovery />}
        {activePage === 'beginner' && <BeginnerMode onResults={handleResults} />}
        {activePage === 'experienced' && <ExperiencedMode onResults={handleResults} />}
        {activePage === 'results' && (
          <RecommendationResults resultState={resultState} onNavigate={navigate} />
        )}
        {activePage === 'about' && <Methodology onNavigate={navigate} />}
      </main>

      <Footer onNavigate={navigate} />
      <MadaraEye />
    </div>
  );
}
