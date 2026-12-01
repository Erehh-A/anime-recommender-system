import React from 'react';

export default function EmptyState({
  title = 'No anime found',
  message = 'Try adjusting your filters or search criteria.',
  action = null,
}) {
  return (
    <div className="state-box">
      <span style={{ color: 'var(--lavender)', fontSize: '1.1rem' }} aria-hidden="true">✦</span>
      <h3 className="state-title">{title}</h3>
      <p className="state-desc">{message}</p>
      {action && <div style={{ marginTop: 8 }}>{action}</div>}
    </div>
  );
}
