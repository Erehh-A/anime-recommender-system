import React, { useEffect, useState } from 'react';
import { fetchDiscoveryAnime } from '../api/anime';
import AnimeCard from '../components/AnimeCard';
import AnimeDetailModal from '../components/AnimeDetailModal';
import LoadingState from '../components/LoadingState';
import EmptyState from '../components/EmptyState';
import ErrorState from '../components/ErrorState';

const CATEGORIES = [
  {
    id: 'Releasing',
    label: 'Releasing',
    badge: 'ON AIR',
    desc: 'Currently airing series featured in our anime collection.',
  },
  {
    id: 'Upcoming',
    label: 'Upcoming',
    badge: 'COMING SOON',
    desc: 'Announced upcoming releases to keep on your radar.',
  },
  {
    id: 'Recent',
    label: 'Recently Released',
    badge: 'NEWLY AIRED',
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

        {/* Category Tabs */}
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '16px',
            marginBottom: '20px',
          }}
        >
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }} role="tablist" aria-label="Discovery categories">
            {CATEGORIES.map((cat) => {
              const isActive = cat.id === category;
              return (
                <button
                  key={cat.id}
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  onClick={() => setCategory(cat.id)}
                  className={`btn btn-sm ${isActive ? 'btn-primary' : 'btn-secondary'}`}
                >
                  {isActive ? `✦ ${cat.label}` : cat.label}
                </button>
              );
            })}
          </div>

          <span style={{ fontSize: '0.84rem', color: 'var(--text-muted)' }}>
            {loading ? 'Loading...' : `${items.length} anime shown`}
          </span>
        </div>

        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '10px',
            marginBottom: '26px',
            padding: '10px 14px',
            borderRadius: 'var(--radius-sm)',
            backgroundColor: 'var(--surface)',
            border: '1px solid var(--border-subtle)',
          }}
        >
          <span
            style={{
              fontSize: '0.72rem',
              fontWeight: 600,
              letterSpacing: '0.05em',
              color: 'var(--lavender)',
              padding: '2px 8px',
              borderRadius: '4px',
              backgroundColor: 'var(--lavender-dim)',
              border: '1px solid var(--lavender-border)',
            }}
          >
            {activeCategoryMeta.badge}
          </span>
          <p style={{ fontSize: '0.88rem', color: 'var(--text-secondary)' }}>
            {activeCategoryMeta.desc}
          </p>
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
          <div className="anime-grid">
            {items.map((anime) => (
              <AnimeCard
                key={`${anime.anime_id || ''}-${anime.anilist_id || ''}-${anime.Name}`}
                anime={anime}
                onSelect={setSelectedAnime}
              />
            ))}
          </div>
        )}
      </div>

      <AnimeDetailModal anime={selectedAnime} onClose={() => setSelectedAnime(null)} />
    </section>
  );
}
