import React from 'react';
import './AtmosphereEffects.css';

const STARS = [
  { top: '9%', left: '8%', size: 10, delay: '0s', duration: '4.8s', tone: 'lavender' },
  { top: '16%', left: '84%', size: 8, delay: '1.2s', duration: '5.5s', tone: 'silver' },
  { top: '28%', left: '92%', size: 11, delay: '2.1s', duration: '4.2s', tone: 'lavender' },
  { top: '34%', left: '5%', size: 7, delay: '0.6s', duration: '6.0s', tone: 'silver' },
  { top: '52%', left: '89%', size: 9, delay: '1.8s', duration: '5.1s', tone: 'silver' },
  { top: '68%', left: '7%', size: 10, delay: '2.9s', duration: '4.6s', tone: 'lavender' },
  { top: '79%', left: '91%', size: 8, delay: '0.9s', duration: '5.8s', tone: 'lavender' },
  { top: '86%', left: '14%', size: 7, delay: '3.2s', duration: '4.9s', tone: 'silver' },
];

export default function AtmosphereEffects() {
  return (
    <div className="atmosphere-layer" aria-hidden="true">
      {/* Subtle ambient lightning flash */}
      <div className="lightning-ambient" />

      {/* Gentle twinkling stars & sparkles */}
      {STARS.map((star, idx) => (
        <svg
          key={idx}
          className={`sparkle-star tone-${star.tone}`}
          style={{
            top: star.top,
            left: star.left,
            width: `${star.size}px`,
            height: `${star.size}px`,
            animationDelay: star.delay,
            animationDuration: star.duration,
          }}
          viewBox="0 0 24 24"
          fill="currentColor"
        >
          <path d="M12 1L14.6 9.4L23 12L14.6 14.6L12 23L9.4 14.6L1 12L9.4 9.4L12 1Z" />
        </svg>
      ))}
    </div>
  );
}
