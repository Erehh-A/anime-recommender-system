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
          <div className="anime-poster-fallback" aria-label={title}>
            <div className="fallback-energy-ring" aria-hidden="true" />
            <svg
              className="fallback-emblem"
              viewBox="0 0 64 36"
              fill="none"
              xmlns="http://www.w3.org/2000/svg"
              aria-hidden="true"
            >
              <path
                d="M17.5 29C10.6 29 5 24.4 5 18.7C5 13.7 9.4 9.5 15.1 8.6C17.2 4.7 21.8 2 27.2 2C33.1 2 38.2 5.2 40.3 9.8C41.8 9.2 43.5 8.9 45.3 8.9C52.9 8.9 59 13.9 59 20.1C59 25.5 54.1 29 47.4 29H17.5Z"
                fill="rgba(57, 139, 255, 0.25)"
                stroke="#55C5FF"
                strokeWidth="2.1"
                strokeLinejoin="round"
              />
            </svg>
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
