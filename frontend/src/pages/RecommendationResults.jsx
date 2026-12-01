import React, { useMemo, useState } from 'react';
import AnimeCard from '../components/AnimeCard';
import AnimeDetailModal from '../components/AnimeDetailModal';
import EmptyState from '../components/EmptyState';
import { getDisplayTitle } from '../api/anime';

export default function RecommendationResults({ resultState, onNavigate }) {
  const [sortOrder, setSortOrder] = useState('recommended'); // 'recommended' | 'highest' | 'lowest'
  const [selectedAnime, setSelectedAnime] = useState(null);

  const results = useMemo(() => {
    if (!resultState || !resultState.response || !Array.isArray(resultState.response.results)) {
      return [];
    }
    return resultState.response.results;
  }, [resultState]);

  const sortedResults = useMemo(() => {
    if (sortOrder === 'recommended') {
      return results;
    }

    const copy = [...results];
    copy.sort((a, b) => {
      const scoreA = typeof a.Score === 'number' && !Number.isNaN(a.Score) ? a.Score : null;
      const scoreB = typeof b.Score === 'number' && !Number.isNaN(b.Score) ? b.Score : null;

      if (scoreA === null && scoreB === null) {
        return (a.final_rank || 0) - (b.final_rank || 0);
      }
      if (scoreA === null) return 1;
      if (scoreB === null) return -1;

      if (scoreA !== scoreB) {
        return sortOrder === 'highest' ? scoreB - scoreA : scoreA - scoreB;
      }
      return (a.final_rank || 0) - (b.final_rank || 0);
    });
    return copy;
  }, [results, sortOrder]);

  if (!resultState || !resultState.response) {
    return (
      <section className="page-section">
        <div className="container">
          <EmptyState
            title="No recommendations yet"
            message="Choose Beginner Mode or Experienced Mode to get personalized anime picks."
            action={
              <div style={{ display: 'flex', gap: '10px', justifyContent: 'center', flexWrap: 'wrap' }}>
                <button type="button" className="btn btn-primary btn-sm" onClick={() => onNavigate('experienced')}>
                  Open Experienced Mode
                </button>
                <button type="button" className="btn btn-secondary btn-sm" onClick={() => onNavigate('beginner')}>
                  Open Beginner Mode
                </button>
              </div>
            }
          />
        </div>
      </section>
    );
  }

  const { mode, response, favoriteItems } = resultState;
  const backTarget = mode === 'beginner' ? 'beginner' : 'experienced';

  return (
    <section className="page-section">
      <div className="container">
        {/* Header */}
        <div
          className="page-header"
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'space-between',
            alignItems: 'flex-end',
            gap: '20px',
          }}
        >
          <div>
            <div className="jp-caption">
              <span className="jp-text">次のお気に入りを見つけよう</span>
              <span className="jp-translation">Find your next favourite.</span>
            </div>
            <h1 className="page-title">Recommended for you</h1>
            <p className="page-subtitle">
              {mode === 'beginner' && response.starter_pack
                ? `Curated from the "${response.starter_pack.name}" starter pack.`
                : response.user_profile
                  ? `Tailored from ${response.user_profile.favorite_count} favourite ${response.user_profile.favorite_count === 1 ? 'anime' : 'anime'} in your taste profile.`
                  : 'Personalized anime picks tailored to your preferences.'}
            </p>
          </div>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => onNavigate(backTarget)}
          >
            Adjust preferences
          </button>
        </div>

        {/* Seed Summary Strip */}
        {mode === 'experienced' && favoriteItems && favoriteItems.length > 0 && (
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              alignItems: 'center',
              gap: '8px',
              marginBottom: '22px',
              padding: '12px 16px',
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-md)',
            }}
          >
            <span style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginRight: '4px' }}>
              Based on:
            </span>
            {favoriteItems.map((item) => (
              <span
                key={item.anime_id}
                style={{
                  fontSize: '0.82rem',
                  fontWeight: 500,
                  padding: '3px 10px',
                  borderRadius: 'var(--radius-sm)',
                  backgroundColor: 'var(--lavender-dim)',
                  border: '1px solid var(--lavender-border)',
                  color: 'var(--text-primary)',
                }}
              >
                ✦ {getDisplayTitle(item)}
              </span>
            ))}
          </div>
        )}

        {/* Controls Bar: Count + Rating Sort Filter */}
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: '14px',
            marginBottom: '24px',
          }}
        >
          <span style={{ fontSize: '0.9rem', color: 'var(--text-secondary)' }}>
            ✦ {sortedResults.length} {sortedResults.length === 1 ? 'pick' : 'picks'} ready for you
          </span>

          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
            <label htmlFor="rating-sort" style={{ fontSize: '0.84rem', color: 'var(--text-muted)' }}>
              Sort by:
            </label>
            <select
              id="rating-sort"
              className="select"
              value={sortOrder}
              onChange={(e) => setSortOrder(e.target.value)}
              style={{ width: 'auto', minWidth: '210px', height: '36px', fontSize: '0.86rem' }}
            >
              <option value="recommended">Recommended (default)</option>
              <option value="highest">Highest Rated (MAL Rating)</option>
              <option value="lowest">Lowest Rated (MAL Rating)</option>
            </select>
          </div>
        </div>

        {/* Results Grid */}
        {sortedResults.length === 0 ? (
          <EmptyState
            title="No matches found for these filters"
            message={
              response.message ||
              'Try widening your genre, format, or episode range preferences and searching again.'
            }
            action={
              <button type="button" className="btn btn-primary btn-sm" onClick={() => onNavigate(backTarget)}>
                Modify preferences
              </button>
            }
          />
        ) : (
          <div className="anime-grid">
            {sortedResults.map((anime) => (
              <AnimeCard
                key={`${anime.anime_id || ''}-${anime.anilist_id || ''}-${anime.final_rank}`}
                anime={anime}
                rank={anime.final_rank}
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
