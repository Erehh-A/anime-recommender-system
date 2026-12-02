import React from 'react';

export default function GenreSelector({
  genres = [],
  selected = [],
  onChange,
  maxSelect = null,
}) {
  const toggleGenre = (genre) => {
    const exists = selected.includes(genre);
    if (exists) {
      onChange(selected.filter((g) => g !== genre));
    } else {
      if (maxSelect && selected.length >= maxSelect) return;
      onChange([...selected, genre]);
    }
  };

  if (!genres.length) {
    return (
      <span className="field-hint">Loading genres...</span>
    );
  }

  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }} role="group" aria-label="Genre selection">
      {genres.map((genre) => {
        const isSelected = selected.includes(genre);
        return (
          <button
            key={genre}
            type="button"
            onClick={() => toggleGenre(genre)}
            aria-pressed={isSelected}
            style={{
              padding: '6px 12px',
              fontSize: '0.82rem',
              fontWeight: 500,
              borderRadius: 'var(--radius-sm)',
              border: `1px solid ${isSelected ? 'var(--lavender-border)' : 'var(--border)'}`,
              backgroundColor: isSelected ? 'var(--lavender-dim)' : 'var(--surface)',
              color: isSelected ? 'var(--text-primary)' : 'var(--text-secondary)',
              cursor: 'pointer',
              boxShadow: isSelected ? '0 0 12px rgba(57, 139, 255, 0.28)' : 'none',
              transform: isSelected ? 'translateY(-1px)' : 'none',
              transition: 'all var(--transition-fast)',
            }}
          >
            {genre}
          </button>
        );
      })}
    </div>
  );
}
