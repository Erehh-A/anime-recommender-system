import React, { useEffect, useState } from 'react';
import { fetchDiscoveryAnime, getDisplayTitle, getBestScore, parseGenres } from '../api/anime';
import AnimeCard from '../components/AnimeCard';
import AnimeDetailModal from '../components/AnimeDetailModal';
import LoadingState from '../components/LoadingState';
import EmptyState from '../components/EmptyState';
import ErrorState from '../components/ErrorState';
import './Discovery.css';

const CATEGORIES = [
  {
    id: 'Releasing',
    label: 'Releasing',
    badge: 'ON AIR NOW',
    tone: 'teal',
    desc: 'Currently airing series featured in our anime collection.',
  },
  {
    id: 'Upcoming',
    label: 'Upcoming',
    badge: 'COMING SOON',
    tone: 'violet',
    desc: 'Announced upcoming releases to keep on your radar.',
  },
  {
    id: 'Recent',
    label: 'Recently Released',
    badge: 'NEWLY AIRED',
    tone: 'amber',
    desc: 'Recent seasonal anime from our collection.',
  },
];

export default function Discovery() {
  const [category, setCategory] = useState('Releasing');
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [selectedAnime, setSelectedAnime] = useState(null);

  const loadCategory = async (cat) => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchDiscoveryAnime(cat, 24);
      setItems(data && Array.isArray(data.results) ? data.results : []);
    } catch (err) {
      setError(err.message || 'Could not load anime right now.');
      setItems([]);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadCategory(category);
  }, [category]);

  const activeCategoryMeta = CATEGORIES.find((c) => c.id === category) || CATEGORIES[0];
  const spotlight = items.length > 0 ? items[0] : null;
  const spotlightScore = spotlight ? getBestScore(spotlight) : null;
  const spotlightGenres = spotlight ? parseGenres(spotlight.Genres).slice(0, 4) : [];

  return (
    <section className="page-section">
      <div className="container">
        <div className="page-header">
          <div className="jp-caption">
            <span className="jp-text">新しい物語を見つけよう</span>
            <span className="jp-translation">Let&rsquo;s discover a new story.</span>
          </div>
          <h1 className="page-title">Discover Anime</h1>
          <p className="page-subtitle">
            Explore releasing, upcoming, and recently released anime across our curated collection.
          </p>
        </div>

        {/* Editorial Underline Tabs */}
        <div className="discover-tabs-bar">
          <div className="discover-tabs" role="tablist" aria-label="Discovery categories">
            {CATEGORIES.map((cat) => {
              const isActive = cat.id === category;
              return (
                <button
                  key={cat.id}
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  data-tone={cat.tone}
                  onClick={() => setCategory(cat.id)}
                  className={`discover-tab ${isActive ? 'active' : ''}`}
                >
                  {cat.label}
                </button>
              );
            })}
          </div>

          <span className="discover-count">
            {loading ? 'Loading...' : `${items.length} titles`}
          </span>
        </div>

        {loading && <LoadingState message="Gathering anime from our collection..." />}

        {!loading && error && (
          <ErrorState
            title="Unable to load anime"
            message={error}
            onRetry={() => loadCategory(category)}
          />
        )}

        {!loading && !error && items.length === 0 && (
          <EmptyState
            title="Nothing here right now"
            message="No anime matched this category."
          />
        )}

        {!loading && !error && items.length > 0 && (
          <>
            {spotlight && (
              <div className="discover-spotlight" data-tone={activeCategoryMeta.tone}>
                <div className="spotlight-poster-wrap">
                  {spotlight['Image URL'] ? (
                    <img
                      src={spotlight['Image URL']}
                      alt={`${getDisplayTitle(spotlight)} poster`}
                      className="spotlight-poster"
                    />
                  ) : (
                    <div className="anime-poster-fallback">
                      <span className="fallback-title">{getDisplayTitle(spotlight)}</span>
                    </div>
                  )}
                </div>

                <div>
                  <span className="spotlight-badge">
                    {activeCategoryMeta.badge} · SPOTLIGHT
                  </span>
                  <h2 className="spotlight-title">{getDisplayTitle(spotlight)}</h2>
                  {spotlight.Synopsis && (
                    <p className="spotlight-synopsis">{spotlight.Synopsis}</p>
                  )}
                  <div className="spotlight-meta">
                    {spotlight.Type && <span>{spotlight.Type}</span>}
                    {spotlightScore && <span>★ {spotlightScore.value} ({spotlightScore.label})</span>}
                    {spotlightGenres.length > 0 && <span>{spotlightGenres.join(' · ')}</span>}
                  </div>
                  <div className="spotlight-actions">
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => setSelectedAnime(spotlight)}
                    >
                      View Details
                    </button>
                  </div>
                </div>
              </div>
            )}

            <div className="discover-section-label">
              <h2>{activeCategoryMeta.label} Collection</h2>
              <span>{activeCategoryMeta.desc}</span>
            </div>

            <div className="anime-grid">
              {items.map((anime) => (
                <AnimeCard
                  key={`${anime.anime_id || ''}-${anime.anilist_id || ''}-${anime.Name}`}
                  anime={anime}
                  onSelect={setSelectedAnime}
                />
              ))}
            </div>
          </>
        )}
      </div>

      <AnimeDetailModal anime={selectedAnime} onClose={() => setSelectedAnime(null)} />
    </section>
  );
}
