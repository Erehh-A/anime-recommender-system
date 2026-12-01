import { apiRequest } from './client';

export function fetchHealth() {
  return apiRequest('/health');
}

export function fetchGenres() {
  return apiRequest('/api/genres');
}

export function fetchFormats() {
  return apiRequest('/api/formats');
}

export function fetchStarterPacks() {
  return apiRequest('/api/starter-packs');
}

export function searchAnime(query, { limit = 10, preferredType = null, signal = null } = {}) {
  const params = new URLSearchParams();
  params.set('q', query);
  params.set('limit', String(limit));
  if (preferredType) {
    params.set('preferred_type', preferredType);
  }
  return apiRequest(`/api/anime/search?${params.toString()}`, { signal });
}

export function fetchAnimeById(animeId) {
  return apiRequest(`/api/anime/${animeId}`);
}

export function generateBeginnerRecommendations(payload) {
  return apiRequest('/api/recommendations/beginner', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function generateExperiencedRecommendations(payload) {
  return apiRequest('/api/recommendations/experienced', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function fetchDiscoveryAnime(category = 'Releasing', limit = 24) {
  const params = new URLSearchParams();
  params.set('category', category);
  params.set('limit', String(limit));
  return apiRequest(`/api/discovery/latest?${params.toString()}`);
}

/**
 * Helper to format anime display fields safely without undefined / NaN.
 */
export function getDisplayTitle(anime) {
  if (!anime) return 'Untitled';
  return anime['English name'] || anime.Name || 'Untitled';
}

export function getSecondaryTitle(anime) {
  if (!anime) return null;
  if (anime['English name'] && anime.Name && anime['English name'] !== anime.Name) {
    return anime.Name;
  }
  return null;
}

export function getBestScore(anime) {
  if (!anime) return null;
  if (typeof anime.Score === 'number' && !Number.isNaN(anime.Score)) {
    return { value: anime.Score.toFixed(2), label: 'MAL' };
  }
  if (typeof anime['AniList Score'] === 'number' && !Number.isNaN(anime['AniList Score'])) {
    return { value: `${Math.round(anime['AniList Score'])}%`, label: 'AL' };
  }
  return null;
}

export function parseGenres(genresStr) {
  if (!genresStr || typeof genresStr !== 'string') return [];
  return genresStr
    .split(',')
    .map((g) => g.trim())
    .filter(Boolean);
}
