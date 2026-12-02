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
          {/* Crimson-accented Akatsuki-style cloud symbol */}
          <svg
            className="akatsuki-cloud"
            viewBox="0 0 64 36"
            fill="none"
            xmlns="http://www.w3.org/2000/svg"
            aria-hidden="true"
          >
            <path
              d="M17.5 29C10.6 29 5 24.4 5 18.7C5 13.7 9.4 9.5 15.1 8.6C17.2 4.7 21.8 2 27.2 2C33.1 2 38.2 5.2 40.3 9.8C41.8 9.2 43.5 8.9 45.3 8.9C52.9 8.9 59 13.9 59 20.1C59 25.5 54.1 29 47.4 29H17.5Z"
              fill="#E03E52"
              stroke="#F2F5FC"
              strokeWidth="2.1"
              strokeLinejoin="round"
            />
            <path
              d="M18 19.5C18 17.2 20.1 15.4 22.7 15.4C24.8 15.4 26.5 16.8 26.5 18.6C26.5 20.1 25.2 21.3 23.6 21.3C22.4 21.3 21.5 20.5 21.5 19.5"
              stroke="#070B16"
              strokeWidth="1.9"
              strokeLinecap="round"
            />
            <path
              d="M45.5 20.2C45.5 17.7 43.3 15.8 40.5 15.8C38.2 15.8 36.3 17.4 36.3 19.4C36.3 21.1 37.8 22.3 39.6 22.3C40.9 22.3 41.9 21.4 41.9 20.2"
              stroke="#070B16"
              strokeWidth="1.9"
              strokeLinecap="round"
            />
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
