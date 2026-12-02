import React, { useEffect, useRef, useState } from 'react';
import './MadaraEye.css';

export default function MadaraEye() {
  const [isMangekyo, setIsMangekyo] = useState(false);
  const [pulsing, setPulsing] = useState(false);
  const buttonRef = useRef(null);
  const irisTrackRef = useRef(null);
  const pulseTimerRef = useRef(null);

  useEffect(() => {
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (prefersReduced) {
      return undefined;
    }

    let targetX = 0;
    let targetY = 0;
    let currentX = 0;
    let currentY = 0;
    let rafId = null;
    const MAX_OFFSET = 7.5;

    const animate = () => {
      currentX += (targetX - currentX) * 0.16;
      currentY += (targetY - currentY) * 0.16;

      if (irisTrackRef.current) {
        irisTrackRef.current.style.transform = `translate3d(${currentX.toFixed(2)}px, ${currentY.toFixed(2)}px, 0)`;
      }

      if (Math.abs(targetX - currentX) > 0.04 || Math.abs(targetY - currentY) > 0.04) {
        rafId = window.requestAnimationFrame(animate);
      } else {
        rafId = null;
      }
    };

    const scheduleFrame = () => {
      if (rafId === null) {
        rafId = window.requestAnimationFrame(animate);
      }
    };

    const handleMouseMove = (e) => {
      const btn = buttonRef.current;
      if (!btn) return;
      const rect = btn.getBoundingClientRect();
      const centerX = rect.left + rect.width / 2;
      const centerY = rect.top + rect.height / 2;
      const dx = e.clientX - centerX;
      const dy = e.clientY - centerY;
      const dist = Math.hypot(dx, dy);

      if (dist < 1) {
        targetX = 0;
        targetY = 0;
      } else {
        const clamped = Math.min(MAX_OFFSET, dist / 28);
        targetX = (dx / dist) * clamped;
        targetY = (dy / dist) * clamped;
      }
      scheduleFrame();
    };

    const handleMouseLeave = () => {
      targetX = 0;
      targetY = 0;
      scheduleFrame();
    };

    window.addEventListener('mousemove', handleMouseMove, { passive: true });
    document.addEventListener('mouseleave', handleMouseLeave);

    return () => {
      window.removeEventListener('mousemove', handleMouseMove);
      document.removeEventListener('mouseleave', handleMouseLeave);
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
      }
    };
  }, []);

  useEffect(() => {
    return () => {
      if (pulseTimerRef.current) {
        window.clearTimeout(pulseTimerRef.current);
      }
    };
  }, []);

  const handleToggle = () => {
    setIsMangekyo((prev) => !prev);
    setPulsing(false);
    window.requestAnimationFrame(() => {
      setPulsing(true);
    });
    if (pulseTimerRef.current) {
      window.clearTimeout(pulseTimerRef.current);
    }
    pulseTimerRef.current = window.setTimeout(() => {
      setPulsing(false);
    }, 700);
  };

  return (
    <div className="madara-eye-dock">
      <button
        ref={buttonRef}
        type="button"
        className={`madara-eye-btn ${isMangekyo ? 'mangekyo-active' : 'sharingan-active'} ${pulsing ? 'is-pulsing' : ''}`}
        onClick={handleToggle}
        aria-pressed={isMangekyo}
        aria-label={
          isMangekyo
            ? "Madara's Mangekyo Sharingan active — click to return to normal Sharingan"
            : "Madara's Sharingan — click to awaken Mangekyo Sharingan"
        }
        title={isMangekyo ? 'Mangekyo Sharingan (click to revert)' : 'Sharingan (click to awaken Mangekyo)'}
      >
        <span className="eye-pulse-ring" aria-hidden="true" />
        <svg
          className="madara-eye-svg"
          viewBox="0 0 120 120"
          xmlns="http://www.w3.org/2000/svg"
          aria-hidden="true"
        >
          <defs>
            <radialGradient id="eyeScleraGrad" cx="50%" cy="46%" r="54%">
              <stop offset="0%" stopColor="#1B1F2E" />
              <stop offset="76%" stopColor="#121623" />
              <stop offset="100%" stopColor="#070911" />
            </radialGradient>
            <radialGradient id="sharinganCrimson" cx="46%" cy="42%" r="55%">
              <stop offset="0%" stopColor="#FF3B4E" />
              <stop offset="52%" stopColor="#C81427" />
              <stop offset="86%" stopColor="#7C0A17" />
              <stop offset="100%" stopColor="#3B040A" />
            </radialGradient>
            <clipPath id="eyeSocketClip">
              <circle cx="60" cy="60" r="50" />
            </clipPath>
          </defs>

          {/* Outer socket */}
          <circle cx="60" cy="60" r="54" fill="#070A12" stroke="#2D3B56" strokeWidth="2" />
          <circle cx="60" cy="60" r="50" fill="url(#eyeScleraGrad)" />

          {/* Cursor-tracked Iris & Pupil Group */}
          <g clipPath="url(#eyeSocketClip)">
            <g ref={irisTrackRef} className="eye-iris-track">
              {/* Crimson Iris */}
              <circle
                cx="60"
                cy="60"
                r="38"
                fill="url(#sharinganCrimson)"
                stroke="#110205"
                strokeWidth="2.4"
              />
              {/* Subtle iris striation */}
              <circle
                cx="60"
                cy="60"
                r="32"
                fill="none"
                stroke="rgba(255, 130, 140, 0.16)"
                strokeWidth="1"
              />

              {/* Standard 3-Tomoe Sharingan Layer */}
              <g className="pattern-sharingan">
                <circle cx="60" cy="60" r="22" fill="none" stroke="#120204" strokeWidth="2.1" />
                {[0, 120, 240].map((angle) => (
                  <g key={angle} transform={`rotate(${angle} 60 60)`}>
                    <circle cx="60" cy="38" r="4.6" fill="#0E0204" />
                    <path
                      d="M62.5 34.2 C67.2 35.4, 67.8 40.8, 63.4 42.2 C65.2 39.8, 64.8 36.8, 61.5 35.8 Z"
                      fill="#0E0204"
                    />
                  </g>
                ))}
                <circle cx="60" cy="60" r="7.5" fill="#0D0204" />
              </g>

              {/* Madara Uchiha Mangekyo Sharingan Layer (interlocking 3-tomoe blades) */}
              <g className="pattern-mangekyo">
                {/* Outer connecting ring */}
                <circle cx="60" cy="60" r="23.5" fill="none" stroke="#110204" strokeWidth="3.2" />
                {/* 3 curved Mangekyo blades meeting around central ring */}
                {[0, 120, 240].map((angle) => (
                  <g key={angle} transform={`rotate(${angle} 60 60)`}>
                    <path
                      d="M60 22 C73 25, 79 38, 70 49 C66 53.5, 61 52, 58 48 C65 44, 66 33, 57 27 Z"
                      fill="#0E0204"
                    />
                    <circle cx="60" cy="34.5" r="7.2" fill="#0E0204" />
                    <circle cx="60" cy="34.5" r="3.2" fill="#D51B2E" />
                  </g>
                ))}
                {/* Central crimson-rimmed pupil */}
                <circle cx="60" cy="60" r="9.5" fill="#0E0204" stroke="#E02438" strokeWidth="1.5" />
                <circle cx="60" cy="60" r="4.2" fill="#C81427" />
              </g>

              {/* Specular highlight */}
              <circle cx="48" cy="46" r="3.4" fill="rgba(255, 255, 255, 0.42)" />
              <circle cx="44" cy="52" r="1.4" fill="rgba(255, 255, 255, 0.25)" />
            </g>
          </g>

          {/* Upper eyelid shadow for anime eye depth */}
          <path
            d="M10 60 A50 50 0 0 1 110 60 A50 38 0 0 0 10 60 Z"
            fill="rgba(5, 7, 14, 0.45)"
          />
        </svg>
      </button>
    </div>
  );
}
