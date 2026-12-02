import React from 'react';
import './Methodology.css';

const CHAPTERS = [
  {
    num: 'CHAPTER 01',
    tone: 'cyan',
    title: 'Built around your taste',
    desc: 'We look at the anime you enjoy and help you discover other titles you might love — whether you pick a single starter pack or blend several favourites together.',
  },
  {
    num: 'CHAPTER 02',
    tone: 'crimson',
    title: 'Story, mood, and style',
    desc: 'Instead of guessing at random, AniTwist looks at themes, genres, storylines, and studios to find shows that share the atmosphere you are drawn to.',
  },
  {
    num: 'CHAPTER 03',
    tone: 'amber',
    title: 'Room for fresh discoveries',
    desc: 'We keep your results balanced so sequels and spin-offs do not crowd out brand-new series you have never tried before.',
  },
];

export default function Methodology({ onNavigate }) {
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
            A calm, thoughtful space built for discovering anime that actually fits your mood.
          </p>
        </div>

        <div className="about-lead">
          <p className="about-lead-quote">
            Every great anime leaves behind a feeling — a pacing, a world, a tension you want to experience again without watching the exact same show twice.
          </p>
        </div>

        <div className="about-chapters">
          {CHAPTERS.map((item) => (
            <article key={item.num} className="about-chapter" data-tone={item.tone}>
              <div className="chapter-num">{item.num}</div>
              <div className="chapter-content">
                <h2>{item.title}</h2>
                <p>{item.desc}</p>
              </div>
            </article>
          ))}
        </div>

        <div className="about-cta-strip">
          <div>
            <h3>Ready to find your next watch?</h3>
            <p>Start with a themed pack or build a profile from your favourite shows.</p>
          </div>
          <div className="about-cta-actions">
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
