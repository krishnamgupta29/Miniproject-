// [DENTRACE CODE MAP] frontend/src/main.tsx
//   Role: React 18 DOM mount entrypoint.
//   Used by: frontend/index.html.
//   Uses: frontend/src/App.tsx, styles/global.css, styles/tokens.css.

import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import './styles/global.css';

ReactDOM.createRoot(document.getElementById('root') as HTMLElement).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);

