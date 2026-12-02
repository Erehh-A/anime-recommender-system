import React from 'react';
import './CyberAtmosphere.css';

export default function CyberAtmosphere({ activePage = 'home' }) {
  return (
    <div className="cyber-atmosphere" data-page={activePage} aria-hidden="true">
      <div className="atmo-illumination" />

      {/* Flowing coloured energy ribbons behind content */}
      <svg
        className="atmo-ribbons"
        viewBox="0 0 1440 900"
        preserveAspectRatio="none"
        xmlns="http://www.w3.org/2000/svg"
      >
        <defs>
          <linearGradient id="ribbonPrimary" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="rgba(58, 139, 255, 0)" />
            <stop offset="35%" stopColor="rgba(79, 209, 255, 0.22)" />
            <stop offset="68%" stopColor="rgba(155, 123, 255, 0.24)" />
            <stop offset="100%" stopColor="rgba(224, 62, 82, 0)" />
          </linearGradient>
          <linearGradient id="ribbonSecondary" x1="100%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stopColor="rgba(224, 62, 82, 0)" />
            <stop offset="40%" stopColor="rgba(224, 62, 82, 0.16)" />
            <stop offset="72%" stopColor="rgba(45, 212, 191, 0.14)" />
            <stop offset="100%" stopColor="rgba(58, 139, 255, 0)" />
          </linearGradient>
        </defs>

        <path
          className="ribbon-path ribbon-a"
          d="M-120,250 C240,140 520,390 880,260 C1150,165 1320,240 1560,180"
          fill="none"
          stroke="url(#ribbonPrimary)"
          strokeWidth="2.2"
        />
        <path
          className="ribbon-path ribbon-b"
          d="M-100,590 C280,680 620,450 960,570 C1220,660 1380,530 1560,610"
          fill="none"
          stroke="url(#ribbonSecondary)"
          strokeWidth="2"
        />
        <path
          className="ribbon-path ribbon-c"
          d="M-140,420 C260,330 620,510 1010,390 C1240,320 1380,380 1560,340"
          fill="none"
          stroke="url(#ribbonPrimary)"
          strokeWidth="1.2"
          opacity="0.65"
        />
      </svg>

      {/* Moving atmospheric light streaks */}
      <div className="atmo-streak streak-one" />
      <div className="atmo-streak streak-two" />
      <div className="atmo-wave-band" />
    </div>
  );
}
