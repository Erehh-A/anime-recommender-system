import React, { useEffect, useState } from 'react';
import {
  fetchGenres,
  fetchFormats,
  generateExperiencedRecommendations,
  getDisplayTitle,
} from '../api/anime';
import AnimeSearch from '../components/AnimeSearch';
import GenreSelector from '../components/GenreSelector';
import './ExperiencedMode.css';

export default function ExperiencedMode({ onResults }) {
  const [genres, setGenres] = useState([]);
  const [formats, setFormats] = useState([]);

  const [favorites, setFavorites] = useState([]);
  const [watched, setWatched] = useState([]);
  const [disliked, setDisliked] = useState([]);

  const [selectedGenres, setSelectedGenres] = useState([]);
  const [preferredType, setPreferredType] = useState('');
  const [minEpisodes, setMinEpisodes] = useState('');
  const [maxEpisodes, setMaxEpisodes] = useState('');
  const [topK, setTopK] = useState(12);
  const [diversify, setDiversify] = useState(true);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    Promise.all([fetchGenres(), fetchFormats()])
      .then(([g, f]) => {
        setGenres(g || []);
        setFormats(f || []);
      })
      .catch(() => {
        // Non-blocking
      });
  }, []);

  const allAssignedIds = [
    ...favorites.map((a) => a.anime_id),
    ...watched.map((a) => a.anime_id),
    ...disliked.map((a) => a.anime_id),
  ];

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (favorites.length === 0) {
      setError('Add at least one favourite anime so we know what you enjoy.');
      return;
    }

    const minEp = minEpisodes !== '' ? parseInt(minEpisodes, 10) : null;
    const maxEp = maxEpisodes !== '' ? parseInt(maxEpisodes, 10) : null;
    if (minEp !== null && maxEp !== null && minEp > maxEp) {
      setError('Minimum episodes cannot be greater than maximum episodes.');
      return;
    }

    setSubmitting(true);
    setError(null);
    try {
      const payload = {
        favorite_anime_ids: favorites.map((a) => Math.round(a.anime_id)),
        genre_filter: selectedGenres.length > 0 ? selectedGenres : null,
        min_episodes: minEp,
        max_episodes: maxEp,
        preferred_type: preferredType || null,
        watched_anime_ids: watched.length > 0 ? watched.map((a) => Math.round(a.anime_id)) : null,
        disliked_anime_ids: disliked.length > 0 ? disliked.map((a) => Math.round(a.anime_id)) : null,
        top_k: Number(topK) || 12,
        max_franchise_items: 3,
        diversify,
      };
      const response = await generateExperiencedRecommendations(payload);
      onResults({
        mode: 'experienced',
        request: payload,
        favoriteItems: favorites,
        response,
      });
    } catch (err) {
      setError(err.message || 'Could not generate recommendations right now.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <section className="page-section">
      <div className="container">
        <div className="page-header">
          <div className="jp-caption">
            <span className="jp-text">あなたの好みを教えて</span>
            <span className="jp-translation">Tell us what you like.</span>
          </div>
          <h1 className="page-title">Experienced Mode</h1>
          <p className="page-subtitle">
            Choose anime you love. We&rsquo;ll combine your favourites to find new titles that match your taste.
          </p>
        </div>

        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '26px' }}>
          {/* Visual Favorite Collection Builder */}
          <div className="exp-fav-builder">
            <div className="exp-fav-header">
              <span className="exp-fav-kicker">YOUR FAVOURITE COLLECTION</span>
              <span className="exp-fav-count">
                {favorites.length} {favorites.length === 1 ? 'anime' : 'anime'} selected
              </span>
            </div>

            <AnimeSearch
              label="Add anime you love"
              placeholder="Search by title (e.g. Cowboy Bebop, Steins;Gate, Jujutsu Kaisen)..."
              helperText="Add as many favourites as you like — we blend them together into one taste profile."
              selectedItems={[]}
              excludedIds={allAssignedIds}
              onSelect={(anime) => setFavorites((prev) => [...prev, anime])}
              onRemove={(id) => setFavorites((prev) => prev.filter((a) => a.anime_id !== id))}
              chipTone="accent"
            />

            {favorites.length > 0 && (
              <div className="exp-poster-collection" aria-label="Selected favourite anime">
                {favorites.map((anime) => {
                  const title = getDisplayTitle(anime);
                  return (
                    <div key={anime.anime_id} className="exp-fav-tile">
                      {anime['Image URL'] ? (
                        <img
                          src={anime['Image URL']}
                          alt={`${title} poster`}
                          className="exp-fav-tile-poster"
                        />
                      ) : (
                        <div className="exp-fav-tile-fallback">{title}</div>
                      )}
                      <button
                        type="button"
                        className="exp-fav-remove"
                        onClick={() => setFavorites((prev) => prev.filter((a) => a.anime_id !== anime.anime_id))}
                        aria-label={`Remove ${title} from favourites`}
                        title={`Remove ${title}`}
                      >
                        ×
                      </button>
                      <div className="exp-fav-tile-info">
                        <span className="exp-fav-tile-title" title={title}>{title}</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Exclusions */}
          <div className="exp-exclusions-grid">
            <div className="panel">
              <AnimeSearch
                label="Already Watched (Optional)"
                placeholder="Hide anime you have already seen..."
                selectedItems={watched}
                excludedIds={allAssignedIds}
                onSelect={(anime) => setWatched((prev) => [...prev, anime])}
                onRemove={(id) => setWatched((prev) => prev.filter((a) => a.anime_id !== id))}
                chipTone="muted"
              />
            </div>

            <div className="panel">
              <AnimeSearch
                label="Not My Style (Optional)"
                placeholder="Exclude anime you didn't enjoy..."
                selectedItems={disliked}
                excludedIds={allAssignedIds}
                onSelect={(anime) => setDisliked((prev) => [...prev, anime])}
                onRemove={(id) => setDisliked((prev) => prev.filter((a) => a.anime_id !== id))}
                chipTone="danger"
              />
            </div>
          </div>

          {/* Preferences */}
          <div className="panel" style={{ display: 'flex', flexDirection: 'column', gap: '22px' }}>
            <div>
              <h2 style={{ fontSize: '1.1rem', fontWeight: 600 }}>Filters &amp; Preferences</h2>
              <p style={{ fontSize: '0.86rem', color: 'var(--text-secondary)', marginTop: '4px' }}>
                Optionally narrow your results by genre, format, or episode length.
              </p>
            </div>

            <div className="field-group">
              <div className="field-label">
                <span>Preferred Genres (Optional)</span>
                {selectedGenres.length > 0 && (
                  <button
                    type="button"
                    className="btn-ghost btn-sm"
                    onClick={() => setSelectedGenres([])}
                    style={{ border: 'none', cursor: 'pointer', fontSize: '0.8rem' }}
                  >
                    Clear ({selectedGenres.length})
                  </button>
                )}
              </div>
              <GenreSelector genres={genres} selected={selectedGenres} onChange={setSelectedGenres} />
            </div>

            <div className="exp-filters-grid">
              <div className="field-group">
                <label className="field-label" htmlFor="exp-format">Format</label>
                <select
                  id="exp-format"
                  className="select"
                  value={preferredType}
                  onChange={(e) => setPreferredType(e.target.value)}
                >
                  <option value="">Any format</option>
                  {formats.map((fmt) => (
                    <option key={fmt} value={fmt}>
                      {fmt}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="exp-min-ep">Min Episodes</label>
                <input
                  id="exp-min-ep"
                  type="number"
                  min="1"
                  className="input"
                  placeholder="Any"
                  value={minEpisodes}
                  onChange={(e) => setMinEpisodes(e.target.value)}
                />
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="exp-max-ep">Max Episodes</label>
                <input
                  id="exp-max-ep"
                  type="number"
                  min="1"
                  className="input"
                  placeholder="Any"
                  value={maxEpisodes}
                  onChange={(e) => setMaxEpisodes(e.target.value)}
                />
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="exp-topk">Number of Picks</label>
                <select
                  id="exp-topk"
                  className="select"
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                >
                  <option value={8}>8 anime</option>
                  <option value={12}>12 anime</option>
                  <option value={20}>20 anime</option>
                  <option value={30}>30 anime</option>
                </select>
              </div>
            </div>

            <label
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '10px',
                cursor: 'pointer',
                fontSize: '0.88rem',
                color: 'var(--text-secondary)',
                paddingTop: '4px',
              }}
            >
              <input
                type="checkbox"
                checked={diversify}
                onChange={(e) => setDiversify(e.target.checked)}
                style={{ accentColor: 'var(--crimson)', width: '16px', height: '16px' }}
              />
              <span>
                Keep results varied across different series (limit sequels from the same franchise)
              </span>
            </label>
          </div>

          {error && (
            <div
              role="alert"
              style={{
                padding: '12px 16px',
                borderRadius: 'var(--radius-md)',
                border: '1px solid var(--crimson-border)',
                backgroundColor: 'var(--crimson-dim)',
                color: 'var(--text-primary)',
                fontSize: '0.9rem',
              }}
            >
              {error}
            </div>
          )}

          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '12px' }}>
            <button type="submit" className="btn btn-primary" disabled={submitting || favorites.length === 0}>
              {submitting ? 'Finding your anime...' : 'Find My Anime'}
            </button>
          </div>
        </form>
      </div>
    </section>
  );
}
