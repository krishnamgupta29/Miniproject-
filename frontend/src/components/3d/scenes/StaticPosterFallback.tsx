// [DENTRACE CODE MAP] frontend/src/components/3d/scenes/StaticPosterFallback.tsx
//   Role: Graceful fallback poster when WebGL is disabled or unavailable.
//   Used by: 3D scene slots.
//   Uses: N/A.

import React from 'react';

export interface StaticPosterFallbackProps {
  kind: 'hero' | 'privacy';
  theme: 'light' | 'dark';
}

/**
 * Calm architectural SVG poster fallback shown when WebGL is unavailable, disabled,
 * or when adaptive quality drops on sustained low frame rates.
 */
export const StaticPosterFallback: React.FC<StaticPosterFallbackProps> = ({ kind, theme }) => {
  const isDark = theme === 'dark';
  const ink = isDark ? '#E6EFEE' : '#11222B';
  const primary = isDark ? '#5CCBC6' : '#0C5C63';
  const signal = isDark ? '#FF8F70' : '#B3361F';
  const surface = isDark ? '#101C22' : '#FFFFFF';
  const muted = isDark ? '#9DB0B2' : '#4A5D66';

  if (kind === 'hero') {
    const xCols = [165, 228, 292, 360, 430, 502, 572, 628, 698, 770, 840, 908, 972, 1035];
    return (
      <svg viewBox="0 0 1200 660" className="hero-fallback-svg" aria-hidden="true">
        {/* Upper dental arch elevated cleanly above centered wordmark zone */}
        <g stroke={primary} strokeWidth="1.2">
          {xCols.map((cx, i) => {
            const distFromMid = Math.abs(i - 6.5);
            const cy = 122 + distFromMid * 8;
            const w = distFromMid > 4.2 ? 38 : distFromMid > 2.2 ? 28 : 24;
            const h = 58;
            return (
              <rect
                key={`u-${i}`}
                x={cx - w / 2}
                y={cy - h / 2}
                width={w}
                height={h}
                rx="8"
                fill={primary}
                fillOpacity="0.08"
              />
            );
          })}
          {/* Lower dental arch positioned cleanly below centered wordmark zone */}
          {xCols.map((cx, i) => {
            const distFromMid = Math.abs(i - 6.5);
            const cy = 538 - distFromMid * 8;
            const w = distFromMid > 4.2 ? 36 : distFromMid > 2.2 ? 26 : 22;
            const h = 54;
            return (
              <rect
                key={`l-${i}`}
                x={cx - w / 2}
                y={cy - h / 2}
                width={w}
                height={h}
                rx="8"
                fill="none"
                stroke={ink}
                strokeOpacity="0.32"
              />
            );
          })}
        </g>

        {/* Horizontal clinical scan hairline */}
        <line x1="90" y1="455" x2="1110" y2="455" stroke={primary} strokeWidth="1" opacity="0.65" />

        {/* Hairline FDI leaders & suspected marker */}
        <line x1="228" y1="150" x2="130" y2="95" stroke={muted} strokeWidth="1" />
        <text x="86" y="92" fontSize="12" fontFamily="var(--font-mono)" fill={muted}>FDI #16</text>

        <circle cx="972" cy="510" r="22" fill="none" stroke={signal} strokeWidth="1.2" strokeDasharray="4 4" />
        <line x1="990" y1="494" x2="1065" y2="442" stroke={signal} strokeWidth="1" />
        <text x="1070" y="446" fontSize="11" fontFamily="var(--font-mono)" fill={signal}>SUSPECTED #47</text>
      </svg>
    );
  }

  return (
    <svg viewBox="0 0 560 280" className="slot-fallback-svg" aria-hidden="true">
      <rect x="20" y="26" width="372" height="228" rx="6" fill="none" stroke={ink} strokeWidth="1.2" />
      <text x="34" y="46" fontSize="11" fontFamily="var(--font-mono)" fill={primary}>
        THIS COMPUTER (127.0.0.1)
      </text>
      {[
        { x: 38, title: 'Browser', sub: ':8000 SPA' },
        { x: 126, title: 'FastAPI', sub: 'API + Rules' },
        { x: 214, title: 'ONNX', sub: 'INT8 / FDI' },
        { x: 302, title: 'SQLite / LLM', sub: '11434 Local' },
      ].map((node, i) => (
        <g key={node.title}>
          <rect
            x={node.x}
            y="84"
            width="74"
            height="120"
            rx="4"
            fill={surface}
            stroke={primary}
            strokeWidth="1"
          />
          <text x={node.x + 37} y="138" textAnchor="middle" fontSize="11" fontWeight="600" fill={ink}>
            {node.title}
          </text>
          <text x={node.x + 37} y="158" textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill={muted}>
            {node.sub}
          </text>
          {i < 3 && <line x1={node.x + 74} y1="144" x2={node.x + 88} y2="144" stroke={primary} strokeWidth="1.2" />}
        </g>
      ))}
      <line x1="422" y1="24" x2="422" y2="256" stroke={signal} strokeWidth="1.5" strokeDasharray="6 6" />
      <text x="438" y="138" fontSize="11" fontFamily="var(--font-mono)" fill={signal}>CLOUD BLOCKED</text>
      <text x="438" y="156" fontSize="10" fontFamily="var(--font-mono)" fill={muted}>connect-src 'self'</text>
    </svg>
  );
};
