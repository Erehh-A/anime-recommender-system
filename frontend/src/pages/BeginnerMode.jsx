import React, { useEffect, useState } from 'react';
import {
  fetchStarterPacks,
  fetchGenres,
  fetchFormats,
  generateBeginnerRecommendations,
} from '../api/anime';
import GenreSelector from '../components/GenreSelector';
import LoadingState from '../components/LoadingState';
import ErrorState from '../components/ErrorState';

export default function BeginnerMode({ onResults }) {
  const [starterPacks, setStarterPacks] = useState([]);
  const [genres, setGenres] = useState([]);
  const [formats, setFormats] = useState([]);
  const [loadingInit, setLoadingInit] = useState(true);
  const [initError, setInitError] = useState(null);

  const [selectedPackId, setSelectedPackId] = useState('');
  const [selectedGenres, setSelectedGenres] = useState([]);
  const [preferredType, setPreferredType] = useState('');
  const [minEpisodes, setMinEpisodes] = useState('');
  const [maxEpisodes, setMaxEpisodes] = useState('');
  const [topK, setTopK] = useState(12);

  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState(null);

  const loadMetadata = async () => {
    setLoadingInit(true);
    setInitError(null);
    try {
      const [packsData, genresData, formatsData] = await Promise.all([
        fetchStarterPacks(),
        fetchGenres(),
        fetchFormats(),
      ]);
      setStarterPacks(packsData || []);
      setGenres(genresData || []);
      setFormats(formatsData || []);
      if (packsData && packsData.length > 0 && !selectedPackId) {
        setSelectedPackId(packsData[0].id);
      }
    } catch (err) {
      setInitError(err.message || 'Failed to load starter packs and filters.');
    } finally {
      setLoadingInit(false);
    }
  };

  useEffect(() => {
    loadMetadata();
  }, []);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!selectedPackId) {
      setSubmitError('Please choose a starter pack first.');
      return;
    }

    const minEp = minEpisodes !== '' ? parseInt(minEpisodes, 10) : null;
    const maxEp = maxEpisodes !== '' ? parseInt(maxEpisodes, 10) : null;
    if (minEp !== null && maxEp !== null && minEp > maxEp) {
      setSubmitError('Minimum episodes cannot be greater than maximum episodes.');
      return;
    }

    setSubmitting(true);
    setSubmitError(null);
    try {
      const payload = {
        starter_pack_id: selectedPackId,
        preferred_genres: selectedGenres.length > 0 ? selectedGenres : null,
        min_episodes: minEp,
        max_episodes: maxEp,
        preferred_type: preferredType || null,
        top_k: Number(topK) || 12,
      };
      const response = await generateBeginnerRecommendations(payload);
      onResults({
        mode: 'beginner',
        request: payload,
        response,
      });
    } catch (err) {
      setSubmitError(err.message || 'Could not generate recommendations right now.');
    } finally {
      setSubmitting(false);
    }
  };

  if (loadingInit) {
    return (
      <section className="page-section">
        <div className="container">
          <LoadingState message="Preparing starter packs and genres..." />
        </div>
      </section>
    );
  }

  if (initError) {
    return (
      <section className="page-section">
        <div className="container">
          <ErrorState title="Could not load Beginner Mode" message={initError} onRetry={loadMetadata} />
        </div>
      </section>
    );
  }

  return (
    <section className="page-section">
      <div className="container">
        <div className="page-header">
          <div className="jp-caption">
            <span className="jp-text">ここから冒険を始めよう</span>
            <span className="jp-translation">Let&rsquo;s begin the adventure here.</span>
          </div>
          <h1 className="page-title">Beginner Mode</h1>
          <p className="page-subtitle">
            Not sure where to begin? Pick a themed starter pack that sounds appealing, add any genre or episode preferences, and we&rsquo;ll find great anime for you.
          </p>
        </div>

        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '30px' }}>
          {/* Step 1: Starter Packs */}
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: '14px' }}>
              <label className="field-label">1. Choose a starter pack</label>
              <span style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                {starterPacks.length} packs
              </span>
            </div>

            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fill, minmax(300px, 1fr))',
                gap: '14px',
              }}
            >
              {starterPacks.map((pack) => {
                const isSelected = pack.id === selectedPackId;
                return (
                  <button
                    key={pack.id}
                    type="button"
                    onClick={() => setSelectedPackId(pack.id)}
                    aria-pressed={isSelected}
                    style={{
                      textAlign: 'left',
                      padding: '18px',
                      borderRadius: 'var(--radius-md)',
                      border: `1px solid ${isSelected ? 'var(--lavender-border)' : 'var(--border-subtle)'}`,
                      backgroundColor: isSelected ? 'var(--surface-elevated)' : 'var(--surface)',
                      boxShadow: isSelected ? 'var(--shadow-hover)' : 'var(--shadow-soft)',
                      transform: isSelected ? 'translateY(-2px)' : 'none',
                      cursor: 'pointer',
                      display: 'flex',
                      flexDirection: 'column',
                      justifyContent: 'space-between',
                      gap: '14px',
                      transition: 'all var(--transition-fast)',
                    }}
                  >
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
                        <span style={{ fontWeight: 600, fontSize: '1.02rem', color: 'var(--text-primary)' }}>
                          {pack.name}
                        </span>
                        {isSelected && (
                          <span style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--lavender)' }}>
                            ✦ Selected
                          </span>
                        )}
                      </div>
                      <p style={{ fontSize: '0.86rem', color: 'var(--text-secondary)', marginTop: '6px', lineHeight: 1.55 }}>
                        {pack.description}
                      </p>
                    </div>

                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '10px' }}>
                      <div style={{ display: 'flex', gap: '6px' }}>
                        {(pack.seed_anime || []).map((seed) => (
                          <div
                            key={seed.anime_id}
                            title={seed['English name'] || seed.Name}
                            style={{
                              width: '32px',
                              height: '44px',
                              borderRadius: '4px',
                              overflow: 'hidden',
                              border: '1px solid var(--border)',
                              backgroundColor: 'var(--bg)',
                            }}
                          >
                            {seed['Image URL'] && (
                              <img
                                src={seed['Image URL']}
                                alt={seed['English name'] || seed.Name}
                                style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                              />
                            )}
                          </div>
                        ))}
                      </div>
                      <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                        {(pack.tags || []).slice(0, 2).join(' · ')}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Step 2: Optional Preferences */}
          <div className="panel" style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
            <div>
              <h2 style={{ fontSize: '1.1rem', fontWeight: 600 }}>2. Fine-tune your mood (optional)</h2>
              <p style={{ fontSize: '0.86rem', color: 'var(--text-secondary)', marginTop: '4px' }}>
                Leave these blank for broader picks, or narrow down by genre, format, and episode count.
              </p>
            </div>

            <div className="field-group">
              <div className="field-label">
                <span>Preferred Genres</span>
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

            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
                gap: '16px',
              }}
            >
              <div className="field-group">
                <label className="field-label" htmlFor="beg-format">Preferred Format</label>
                <select
                  id="beg-format"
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
                <label className="field-label" htmlFor="beg-min-ep">Min Episodes</label>
                <input
                  id="beg-min-ep"
                  type="number"
                  min="1"
                  className="input"
                  placeholder="e.g. 1"
                  value={minEpisodes}
                  onChange={(e) => setMinEpisodes(e.target.value)}
                />
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="beg-max-ep">Max Episodes</label>
                <input
                  id="beg-max-ep"
                  type="number"
                  min="1"
                  className="input"
                  placeholder="e.g. 26"
                  value={maxEpisodes}
                  onChange={(e) => setMaxEpisodes(e.target.value)}
                />
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="beg-topk">Number of Picks</label>
                <select
                  id="beg-topk"
                  className="select"
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                >
                  <option value={6}>6 anime</option>
                  <option value={12}>12 anime</option>
                  <option value={20}>20 anime</option>
                  <option value={30}>30 anime</option>
                </select>
              </div>
            </div>
          </div>

          {submitError && (
            <div
              role="alert"
              style={{
                padding: '12px 16px',
                borderRadius: 'var(--radius-md)',
                border: '1px solid var(--secondary-border)',
                backgroundColor: 'var(--secondary-dim)',
                color: 'var(--text-primary)',
                fontSize: '0.9rem',
              }}
            >
              {submitError}
            </div>
          )}

          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '12px' }}>
            <button type="submit" className="btn btn-primary" disabled={submitting}>
              {submitting ? 'Finding your anime...' : 'Find My Anime'}
            </button>
          </div>
        </form>
      </div>
    </section>
  );
}
