import React from 'react';

export default function LoadingState({ message = 'Finding your anime...' }) {
  return (
    <div className="state-box" role="status" aria-live="polite">
      <div className="spinner" aria-hidden="true" />
      <p className="state-desc">{message}</p>
    </div>
  );
}
