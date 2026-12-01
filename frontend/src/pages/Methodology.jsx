import React from 'react';

export default function Methodology({ onNavigate }) {
  const highlights = [
    {
      title: '1. Built around your taste',
      desc: 'We look at the anime you enjoy and help you discover other titles you might love — whether you pick a single starter pack or blend several favourites together.',
    },
    {
      title: '2. Story, mood, and style',
      desc: 'Instead of guessing at random, AniTwist looks at themes, genres, storylines, and studios to find shows that share the atmosphere you are drawn to.',
    },
    {
      title: '3. Room for fresh discoveries',
      desc: 'We keep your results balanced so sequels and spin-offs do not crowd out brand-new series you have never tried before.',
    },
  ];

  return (
    <section className="page-section">
      <div className="container">
        <div className="page-header">
          <div className="jp-caption">
            <span className="jp-text">好きな作品から、新しい作品へ</span>
            <span className="jp-translation">From the anime you love to something new.</span>
          </div>
          <h1 className="page-title">About AniTwist</h1>
          <p className="page-subtitle">
            We look at the anime you enjoy and help you discover other titles you might love.
          </p>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
            gap: '20px',
            marginBottom: '36px',
          }}
        >
          {highlights.map((item) => (
            <div key={item.title} className="panel" style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
              <h2 style={{ fontSize: '1.08rem', fontWeight: 600, color: 'var(--text-primary)' }}>{item.title}</h2>
              <p style={{ fontSize: '0.9rem', color: 'var(--text-secondary)', lineHeight: 1.65 }}>
                {item.desc}
              </p>
            </div>
          ))}
        </div>

        <div
          className="panel"
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '16px',
          }}
        >
          <div>
            <h3 style={{ fontSize: '1.05rem', fontWeight: 600 }}>Ready to find your next watch?</h3>
            <p style={{ fontSize: '0.88rem', color: 'var(--text-secondary)', marginTop: '4px' }}>
              Start with a themed pack or build a profile from your favourite shows.
            </p>
          </div>
          <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
            <button type="button" className="btn btn-secondary" onClick={() => onNavigate('beginner')}>
              Beginner Mode
            </button>
            <button type="button" className="btn btn-primary" onClick={() => onNavigate('experienced')}>
              Experienced Mode
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}
