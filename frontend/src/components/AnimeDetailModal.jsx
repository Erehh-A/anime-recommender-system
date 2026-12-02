import React, { useEffect, useState } from 'react';
import { getDisplayTitle, getSecondaryTitle, getBestScore, parseGenres } from '../api/anime';

export default function AnimeDetailModal({ anime, onClose }) {
  const [imgError, setImgError] = useState(false);

  useEffect(() => {
    setImgError(false);
    if (!anime) return;
    const handleKey = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [anime, onClose]);

  if (!anime) return null;

  const title = getDisplayTitle(anime);
  const secondary = getSecondaryTitle(anime);
  const score = getBestScore(anime);
  const genres = parseGenres(anime.Genres);
  const episodes =
    typeof anime.Episodes === 'number' && !Number.isNaN(anime.Episodes)
      ? Math.round(anime.Episodes)
      : null;

  const showImage = Boolean(anime['Image URL']) && !imgError;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={title}
      onClick={onClose}
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 100,
        backgroundColor: 'rgba(5, 9, 18, 0.84)',
        backdropFilter: 'blur(8px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '20px',
      }}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        style={{
          width: '100%',
          maxWidth: '680px',
          maxHeight: '88vh',
          overflowY: 'auto',
          backgroundColor: 'var(--surface)',
          border: '1px solid var(--cyan-border)',
          borderRadius: 'var(--radius-md)',
          padding: '26px',
          boxShadow: '0 26px 60px rgba(3, 7, 16, 0.8), 0 0 30px rgba(57, 139, 255, 0.18)',
          animation: 'pageFadeIn 220ms cubic-bezier(0.2, 0, 0, 1)',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '16px' }}>
          <div>
            <h2 style={{ fontSize: '1.35rem', fontWeight: 700 }}>{title}</h2>
            {secondary && (
              <p style={{ fontSize: '0.9rem', color: 'var(--text-secondary)', marginTop: '3px' }}>{secondary}</p>
            )}
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={onClose}>
            Close
          </button>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: '155px 1fr',
            gap: '20px',
            marginTop: '20px',
          }}
        >
          <div
            style={{
              aspectRatio: '2 / 3',
              backgroundColor: 'var(--bg-secondary)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-sm)',
              overflow: 'hidden',
              boxShadow: '0 10px 24px rgba(3, 7, 16, 0.55)',
            }}
          >
            {showImage ? (
              <img
                src={anime['Image URL']}
                alt={`${title} poster`}
                style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                onError={() => setImgError(true)}
              />
            ) : (
              <div className="anime-poster-fallback">
                <div className="fallback-energy-ring" aria-hidden="true" />
                <span className="fallback-title">{title}</span>
              </div>
            )}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '18px' }}>
              {anime.Type && (
                <div>
                  <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>Format</div>
                  <div style={{ fontSize: '0.92rem', fontWeight: 500 }}>{anime.Type}</div>
                </div>
              )}
              {episodes !== null && (
                <div>
                  <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>Episodes</div>
                  <div style={{ fontSize: '0.92rem', fontWeight: 500 }}>{episodes}</div>
                </div>
              )}
              {score && (
                <div>
                  <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>{score.label} Rating</div>
                  <div style={{ fontSize: '0.92rem', fontWeight: 600, color: 'var(--cyan)' }}>★ {score.value}</div>
                </div>
              )}
            </div>

            {genres.length > 0 && (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                {genres.map((g) => (
                  <span key={g} className="genre-tag">
                    {g}
                  </span>
                ))}
              </div>
            )}

            {anime.Synopsis && (
              <p style={{ fontSize: '0.9rem', color: 'var(--text-secondary)', lineHeight: 1.65 }}>
                {anime.Synopsis}
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
