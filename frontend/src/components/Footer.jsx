import React from 'react';

export default function Footer({ onNavigate }) {
  return (
    <footer
      style={{
        position: 'relative',
        zIndex: 1,
        borderTop: '1px solid var(--border-subtle)',
        padding: '28px 0',
        marginTop: 'auto',
        backgroundColor: 'rgba(10, 13, 18, 0.94)',
      }}
    >
      <div
        className="container"
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '16px',
        }}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
          <span style={{ fontWeight: 700, fontSize: '0.98rem', color: 'var(--text-primary)' }}>
            AniTwist
          </span>
          <span style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
            A cozy space to discover anime that matches your taste.
          </span>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '10px', fontSize: '0.84rem' }}>
          <button
            type="button"
            className="btn-ghost btn-sm"
            onClick={() => onNavigate('home')}
            style={{ border: 'none', cursor: 'pointer', padding: '6px 10px', borderRadius: 6 }}
          >
            Home
          </button>
          <button
            type="button"
            className="btn-ghost btn-sm"
            onClick={() => onNavigate('discover')}
            style={{ border: 'none', cursor: 'pointer', padding: '6px 10px', borderRadius: 6 }}
          >
            Discover
          </button>
          <button
            type="button"
            className="btn-ghost btn-sm"
            onClick={() => onNavigate('beginner')}
            style={{ border: 'none', cursor: 'pointer', padding: '6px 10px', borderRadius: 6 }}
          >
            Beginner Mode
          </button>
          <button
            type="button"
            className="btn-ghost btn-sm"
            onClick={() => onNavigate('experienced')}
            style={{ border: 'none', cursor: 'pointer', padding: '6px 10px', borderRadius: 6 }}
          >
            Experienced Mode
          </button>
          <button
            type="button"
            className="btn-ghost btn-sm"
            onClick={() => onNavigate('about')}
            style={{ border: 'none', cursor: 'pointer', padding: '6px 10px', borderRadius: 6 }}
          >
            About AniTwist
          </button>
        </div>
      </div>
    </footer>
  );
}
