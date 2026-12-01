import React, { useState } from 'react';
import './Navbar.css';

const NAV_ITEMS = [
  { id: 'home', label: 'Home' },
  { id: 'discover', label: 'Discover' },
  { id: 'beginner', label: 'Beginner Mode' },
  { id: 'experienced', label: 'Experienced Mode' },
];

export default function Navbar({ activePage, onNavigate }) {
  const [menuOpen, setMenuOpen] = useState(false);

  const handleNav = (pageId) => {
    setMenuOpen(false);
    onNavigate(pageId);
  };

  return (
    <header className="navbar">
      <div className="container navbar-inner">
        <button
          type="button"
          className="navbar-brand"
          onClick={() => handleNav('home')}
          aria-label="AniTwist Home"
        >
          <svg
            className="brand-star"
            viewBox="0 0 24 24"
            fill="currentColor"
            aria-hidden="true"
          >
            <path d="M12 2L14.5 9.5L22 12L14.5 14.5L12 22L9.5 14.5L2 12L9.5 9.5L12 2Z" />
          </svg>
          <span className="brand-name">AniTwist</span>
        </button>

        <nav className={`navbar-links ${menuOpen ? 'open' : ''}`} aria-label="Main navigation">
          {NAV_ITEMS.map((item) => {
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className={`nav-link ${isActive ? 'active' : ''}`}
                onClick={() => handleNav(item.id)}
                aria-current={isActive ? 'page' : undefined}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        <button
          type="button"
          className="mobile-menu-btn"
          onClick={() => setMenuOpen((prev) => !prev)}
          aria-expanded={menuOpen}
          aria-label="Toggle navigation menu"
        >
          <span className="menu-icon-line" />
          <span className="menu-icon-line" />
        </button>
      </div>
    </header>
  );
}
