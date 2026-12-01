import React, { useState, useEffect, useRef } from 'react';
import { searchAnime, getDisplayTitle, getBestScore } from '../api/anime';
import './AnimeSearch.css';

export default function AnimeSearch({
  label = 'Search anime',
  placeholder = 'Type an anime title (e.g. Cowboy Bebop, Death Note)...',
  selectedItems = [],
  excludedIds = [],
  onSelect,
  onRemove,
  chipTone = 'accent', // 'accent' | 'muted' | 'danger'
  helperText = null,
}) {
  const [query, setQuery] = useState('');
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [open, setOpen] = useState(false);
  const containerRef = useRef(null);

  useEffect(() => {
    const handleClickOutside = (e) => {
      if (containerRef.current && !containerRef.current.contains(e.target)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  useEffect(() => {
    const trimmed = query.trim();
    if (trimmed.length < 2) {
      setResults([]);
      setLoading(false);
      setError(null);
      return;
    }

    const controller = new AbortController();
    const timer = setTimeout(async () => {
      setLoading(true);
      setError(null);
      try {
        const data = await searchAnime(trimmed, {
          limit: 8,
          signal: controller.signal,
        });
        setResults(Array.isArray(data) ? data : []);
        setOpen(true);
      } catch (err) {
        if (err.name !== 'AbortError') {
          setError(err.message || 'Search failed');
          setResults([]);
          setOpen(true);
        }
      } finally {
        setLoading(false);
      }
    }, 280);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [query]);

  const selectedIdSet = new Set([
    ...selectedItems.map((item) => item.anime_id),
    ...excludedIds,
  ]);

  const handleChoose = (anime) => {
    if (!anime || anime.anime_id == null) return;
    if (selectedIdSet.has(anime.anime_id)) return;
    onSelect(anime);
    setQuery('');
    setResults([]);
    setOpen(false);
  };

  return (
    <div className="anime-search-root" ref={containerRef}>
      <div className="field-group">
        <label className="field-label">{label}</label>
        {helperText && <span className="field-hint">{helperText}</span>}

        <div className="search-input-wrap">
          <input
            type="text"
            className="input search-input"
            value={query}
            placeholder={placeholder}
            onChange={(e) => {
              setQuery(e.target.value);
              if (e.target.value.trim().length >= 2) {
                setOpen(true);
              }
            }}
            onFocus={() => {
              if (results.length > 0 || error) setOpen(true);
            }}
            onKeyDown={(e) => {
              if (e.key === 'Escape') setOpen(false);
            }}
            aria-label={label}
            aria-expanded={open}
            autoComplete="off"
          />
          {loading && <span className="search-spinner" aria-label="Searching..." />}
        </div>

        {open && query.trim().length >= 2 && (
          <div className="search-dropdown" role="listbox">
            {loading && results.length === 0 && (
              <div className="search-status">Searching anime...</div>
            )}

            {!loading && error && (
              <div className="search-status search-error">{error}</div>
            )}

            {!loading && !error && results.length === 0 && (
              <div className="search-status">No matching titles found for &ldquo;{query.trim()}&rdquo;.</div>
            )}

            {results.map((anime) => {
              const title = getDisplayTitle(anime);
              const score = getBestScore(anime);
              const isDisabled = selectedIdSet.has(anime.anime_id);
              const epText =
                typeof anime.Episodes === 'number' && !Number.isNaN(anime.Episodes)
                  ? `${Math.round(anime.Episodes)} ep`
                  : null;

              return (
                <button
                  key={`${anime.anime_id}-${anime.anilist_id || ''}`}
                  type="button"
                  className={`search-option ${isDisabled ? 'disabled' : ''}`}
                  onClick={() => handleChoose(anime)}
                  disabled={isDisabled}
                  role="option"
                  aria-selected={isDisabled}
                >
                  <div className="search-thumb-wrap">
                    {anime['Image URL'] ? (
                      <img
                        src={anime['Image URL']}
                        alt=""
                        className="search-thumb"
                        loading="lazy"
                      />
                    ) : (
                      <div className="search-thumb-empty">✦</div>
                    )}
                  </div>

                  <div className="search-option-info">
                    <div className="search-option-title">{title}</div>
                    <div className="search-option-meta">
                      {[anime.Type, epText, score ? `★ ${score.value}` : null].filter(Boolean).join(' · ')}
                    </div>
                  </div>

                  <span className="search-option-action">
                    {isDisabled ? 'Added' : '+ Add'}
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {selectedItems.length > 0 && (
        <div className="selected-chips" aria-label="Selected anime">
          {selectedItems.map((item) => {
            const title = getDisplayTitle(item);
            return (
              <div key={item.anime_id} className={`selected-chip tone-${chipTone}`}>
                {item['Image URL'] && (
                  <img src={item['Image URL']} alt="" className="chip-thumb" />
                )}
                <span className="chip-title">{title}</span>
                <button
                  type="button"
                  className="chip-remove"
                  onClick={() => onRemove(item.anime_id)}
                  aria-label={`Remove ${title}`}
                  title="Remove"
                >
                  ×
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
