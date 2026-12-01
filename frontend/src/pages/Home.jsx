import React from 'react';
import './Home.css';

export default function Home({ onNavigate }) {
  return (
    <div className="home-page">
      {/* Cinematic Full-Width Hero */}
      <section className="hero-banner">
        <img
          src="/images/Hiromi%20Higuruma%20-%204k%20pc%20wallpaper.jpg"
          alt="AniTwist atmospheric anime hero artwork"
          className="hero-bg-image"
        />
        <div className="hero-overlay" aria-hidden="true" />

        <div className="container hero-inner">
          <div className="hero-copy">
            <div className="jp-caption hero-jp">
              <span className="jp-text">アニメの世界へようこそ</span>
              <span className="jp-translation">Welcome to the world of anime.</span>
            </div>

            <h1 className="hero-title">Welcome to the anime world</h1>
            <p className="hero-subtitle">
              Discover anime that matches your taste.
            </p>

            <div className="hero-actions">
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => onNavigate('experienced')}
              >
                Find My Anime
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => onNavigate('discover')}
              >
                Explore Anime
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* How to find your next anime */}
      <section className="home-section">
        <div className="container">
          <div className="section-head">
            <h2 className="section-title">How to find your next anime</h2>
            <p className="section-subtitle">
              Three simple steps to uncover stories tailored to what you love.
            </p>
          </div>

          <div className="steps-grid">
            <div className="step-card">
              <span className="step-badge">1</span>
              <h3 className="step-title">Choose what you like.</h3>
              <p className="step-desc">
                Pick a curated starter pack if you&rsquo;re just getting started, or add your all-time favourite anime.
              </p>
            </div>

            <div className="step-card">
              <span className="step-badge">2</span>
              <h3 className="step-title">Tell us your preferences.</h3>
              <p className="step-desc">
                Choose genres you&rsquo;re in the mood for, set episode lengths, and hide anything you&rsquo;ve already watched.
              </p>
            </div>

            <div className="step-card">
              <span className="step-badge">3</span>
              <h3 className="step-title">Discover your next favourite anime.</h3>
              <p className="step-desc">
                Browse personalized picks ranked for your taste and find something memorable to watch tonight.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Three Experiences */}
      <section className="home-section section-bordered">
        <div className="container">
          <div className="section-head">
            <h2 className="section-title">Explore AniTwist</h2>
            <p className="section-subtitle">
              Choose the way that fits your mood.
            </p>
          </div>

          <div className="modes-grid">
            <div className="mode-panel">
              <div className="mode-top">
                <h3 className="mode-title">Beginner Mode</h3>
                <p className="mode-desc">
                  For when you don&rsquo;t know what to watch. Start with a themed pack and a few simple filters.
                </p>
              </div>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => onNavigate('beginner')}
              >
                Try Beginner Mode
              </button>
            </div>

            <div className="mode-panel mode-featured">
              <div className="mode-top">
                <h3 className="mode-title">Experienced Mode</h3>
                <p className="mode-desc">
                  For when you already know your favourites. Combine multiple anime you love into one personal recommendation list.
                </p>
              </div>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => onNavigate('experienced')}
              >
                Try Experienced Mode
              </button>
            </div>

            <div className="mode-panel">
              <div className="mode-top">
                <h3 className="mode-title">Discover</h3>
                <p className="mode-desc">
                  Explore upcoming, releasing and recently released anime across our collection.
                </p>
              </div>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => onNavigate('discover')}
              >
                Explore Anime
              </button>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
