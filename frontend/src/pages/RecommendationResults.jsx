import React, { useMemo, useState } from 'react';
import AnimeCard from '../components/AnimeCard';
import AnimeDetailModal from '../components/AnimeDetailModal';
import EmptyState from '../components/EmptyState';
import { getDisplayTitle } from '../api/anime';
import './RecommendationResults.css';

const SORT_OPTIONS = [
  { id: 'recommended', label: 'Recommended' },
  { id: 'highest', label: 'Highest Rated (MAL)' },
  { id: 'lowest', label: 'Lowest Rated (MAL)' },
];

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

  const { mode, request, response, favoriteItems } = resultState;
  const backTarget = mode === 'beginner' ? 'beginner' : 'experienced';
  const requestedTopK = request && typeof request.top_k === 'number' ? request.top_k : null;
  const hasShortfall = requestedTopK !== null && sortedResults.length > 0 && sortedResults.length < requestedTopK;

  return (
    <section className="page-section">
      <div className="container">
        <div className="results-hero-bar">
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
            <div className="results-count-pill">
              <span className="results-count-num">{sortedResults.length}</span>
              <span className="results-count-label">
                {sortedResults.length === 1 ? 'anime pick' : 'anime picks'} in your collection
              </span>
            </div>
          </div>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => onNavigate(backTarget)}
          >
            Adjust preferences
          </button>
        </div>

        {hasShortfall && (
          <div className="results-shortfall-note" role="status">
            Showing {sortedResults.length} of {requestedTopK} requested recommendations — only {sortedResults.length} matching titles met all selected filters.
          </div>
        )}

        {mode === 'experienced' && favoriteItems && favoriteItems.length > 0 && (
          <div className="results-seeds-strip">
            <span className="seeds-label">Based on your favourites:</span>
            {favoriteItems.map((item) => (
              <span key={item.anime_id} className="seed-chip">
                {getDisplayTitle(item)}
              </span>
            ))}
          </div>
        )}

        <div className="results-controls-bar">
          <span style={{ fontSize: '0.86rem', color: 'var(--text-muted)' }}>
            Click any poster to inspect full details &amp; synopsis
          </span>

          <div className="sort-segmented" role="group" aria-label="Sort recommendations">
            {SORT_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className={`sort-pill-btn ${sortOrder === opt.id ? 'active' : ''}`}
                aria-pressed={sortOrder === opt.id}
                onClick={() => setSortOrder(opt.id)}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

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
