import React, { useEffect } from 'react';
import { getDisplayTitle, getSecondaryTitle, getBestScore, parseGenres } from '../api/anime';

export default function AnimeDetailModal({ anime, onClose }) {
  useEffect(() => {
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
        backgroundColor: 'rgba(20, 27, 39, 0.8)',
        backdropFilter: 'blur(4px)',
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
          border: '1px solid var(--border)',
          borderRadius: 'var(--radius-md)',
          padding: '24px',
          boxShadow: 'var(--shadow-hover)',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '16px' }}>
          <div>
            <h2 style={{ fontSize: '1.35rem', fontWeight: 600 }}>{title}</h2>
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
              backgroundColor: 'var(--surface-elevated)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-sm)',
              overflow: 'hidden',
            }}
          >
            {anime['Image URL'] ? (
              <img
                src={anime['Image URL']}
                alt={`${title} poster`}
                style={{ width: '100%', height: '100%', objectFit: 'cover' }}
              />
            ) : (
              <div
                style={{
                  width: '100%',
                  height: '100%',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  color: 'var(--lavender)',
                }}
              >
                ✦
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
                  <div style={{ fontSize: '0.92rem', fontWeight: 600, color: 'var(--lavender)' }}>★ {score.value}</div>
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
