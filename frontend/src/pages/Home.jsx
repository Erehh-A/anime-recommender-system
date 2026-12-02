import React from 'react';
import './Home.css';

const HERO_ARTWORK_SRC = '/images/c34507b097cb6a4ac3356c80e657e599.jpg';

export default function Home({ onNavigate }) {
  return (
    <div className="home-page">
      {/* Full-Width Cinematic Artwork Hero */}
      <section className="hero-cinema">
        <div className="hero-media-frame">
          <img
            src={HERO_ARTWORK_SRC}
            alt="Featured anime key visual"
            className="hero-media-img"
          />
          <div className="hero-vignette" aria-hidden="true" />
          <div className="hero-depth-sweep" aria-hidden="true" />
        </div>

        <div className="container hero-overlay-content">
          <div className="hero-text-stack">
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

      {/* Editorial How-To-Use Band (No repetitive rounded dashboard cards) */}
      <section className="home-band home-steps-band">
        <div className="container">
          <div className="editorial-head">
            <span className="editorial-kicker">THREE SIMPLE STEPS</span>
            <h2 className="section-title">How to find your next anime</h2>
          </div>

          <ol className="steps-timeline">
            <li className="timeline-item item-blue">
              <div className="timeline-num">01</div>
              <div className="timeline-body">
                <h3>Choose what you like.</h3>
                <p>
                  Pick a curated starter pack if you&rsquo;re just getting started, or add your all-time favourite anime.
                </p>
              </div>
            </li>

            <li className="timeline-item item-violet">
              <div className="timeline-num">02</div>
              <div className="timeline-body">
                <h3>Tell us your preferences.</h3>
                <p>
                  Choose genres you&rsquo;re in the mood for, set episode lengths, and hide anything you&rsquo;ve already watched.
                </p>
              </div>
            </li>

            <li className="timeline-item item-teal">
              <div className="timeline-num">03</div>
              <div className="timeline-body">
                <h3>Discover your next favourite anime.</h3>
                <p>
                  Browse personalized picks ranked for your taste and find something memorable to watch tonight.
                </p>
              </div>
            </li>
          </ol>
        </div>
      </section>

      {/* Distinctive Entry Points Band */}
      <section className="home-band home-modes-band">
        <div className="container">
          <div className="editorial-head">
            <span className="editorial-kicker kicker-crimson">CHOOSE YOUR PATH</span>
            <h2 className="section-title">Explore AniTwist</h2>
          </div>

          <div className="modes-showcase">
            <article className="mode-feature mode-feature-primary">
              <div className="mode-feature-meta">
                <span className="mode-tag tag-crimson">PERSONAL PROFILE</span>
                <h3>Experienced Mode</h3>
                <p>
                  For when you already know your favourites. Combine multiple anime you love into one personal recommendation list, filter out watched shows, and fine-tune every pick.
                </p>
              </div>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => onNavigate('experienced')}
              >
                Try Experienced Mode
              </button>
            </article>

            <div className="modes-secondary-stack">
              <article className="mode-row row-teal">
                <div>
                  <span className="mode-tag tag-teal">CURATED STARTERS</span>
                  <h3>Beginner Mode</h3>
                  <p>
                    Not sure where to begin? Start with a themed pack and a few simple filters.
                  </p>
                </div>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => onNavigate('beginner')}
                >
                  Try Beginner Mode
                </button>
              </article>

              <article className="mode-row row-amber">
                <div>
                  <span className="mode-tag tag-amber">SEASONAL CATALOG</span>
                  <h3>Discover</h3>
                  <p>
                    Explore currently airing, upcoming, and recently released anime across our collection.
                  </p>
                </div>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => onNavigate('discover')}
                >
                  Explore Anime
                </button>
              </article>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
