import React, { useState } from 'react';
import { getDisplayTitle, getSecondaryTitle, getBestScore, parseGenres } from '../api/anime';
import './AnimeCard.css';

export default function AnimeCard({
  anime,
  rank = null,
  onSelect = null,
}) {
  const [imgError, setImgError] = useState(false);

  const title = getDisplayTitle(anime);
  const secondaryTitle = getSecondaryTitle(anime);
  const bestScore = getBestScore(anime);
  const genres = parseGenres(anime.Genres).slice(0, 3);
  const imageUrl = anime['Image URL'];
  const showImage = Boolean(imageUrl) && !imgError;

  const episodesLabel =
    typeof anime.Episodes === 'number' && !Number.isNaN(anime.Episodes)
      ? `${Math.round(anime.Episodes)} ep`
      : null;

  const metaParts = [anime.Type, episodesLabel].filter(Boolean);

  return (
    <article
      className={`anime-card ${onSelect ? 'clickable' : ''}`}
      onClick={onSelect ? () => onSelect(anime) : undefined}
      onKeyDown={
        onSelect
          ? (e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                onSelect(anime);
              }
            }
          : undefined
      }
      tabIndex={onSelect ? 0 : undefined}
      role={onSelect ? 'button' : undefined}
      aria-label={onSelect ? `View details for ${title}` : undefined}
    >
      <div className="anime-poster-wrap">
        {showImage ? (
          <img
            src={imageUrl}
            alt={`${title} poster`}
            className="anime-poster"
            loading="lazy"
            onError={() => setImgError(true)}
          />
        ) : (
          <div className="anime-poster-fallback" aria-label="Artwork unavailable">
            <span className="fallback-star" aria-hidden="true">✦</span>
            <span className="fallback-title">{title}</span>
          </div>
        )}

        {rank !== null && (
          <div className="rank-badge" title={`Pick #${rank}`}>
            #{rank}
          </div>
        )}

        {bestScore && (
          <div className="score-badge" title={`${bestScore.label} Rating`}>
            ★ {bestScore.value}
          </div>
        )}
      </div>

      <div className="anime-card-body">
        <div className="anime-card-header">
          <h3 className="anime-title" title={title}>
            {title}
          </h3>
          {secondaryTitle && (
            <p className="anime-subtitle" title={secondaryTitle}>
              {secondaryTitle}
            </p>
          )}
        </div>

        {metaParts.length > 0 && (
          <div className="anime-meta">
            {metaParts.join(' · ')}
          </div>
        )}

        {genres.length > 0 && (
          <div className="anime-genres">
            {genres.map((g) => (
              <span key={g} className="genre-tag">
                {g}
              </span>
            ))}
          </div>
        )}
      </div>
    </article>
  );
}
