import React from 'react';

export default function ErrorState({
  title = 'Something went wrong',
  message = 'We could not load that right now. Please try again in a moment.',
  onRetry = null,
}) {
  return (
    <div className="state-box" role="alert" style={{ borderColor: 'var(--secondary-border)' }}>
      <h3 className="state-title" style={{ color: 'var(--secondary-accent)' }}>{title}</h3>
      <p className="state-desc">{message}</p>
      {onRetry && (
        <button type="button" className="btn btn-secondary btn-sm" onClick={onRetry} style={{ marginTop: 8 }}>
          Try again
        </button>
      )}
    </div>
  );
}
