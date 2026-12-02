// [DENTRACE CODE MAP] frontend/src/context/ThemeContext.tsx
//   Role: Light/Dark clinical theme provider synced to CSS custom properties.
//   Used by: App.tsx, SiteHeader.tsx, LandingView.tsx, DentraceStudioView.tsx.
//   Uses: styles/theme.css.

import React, { createContext, useContext, useEffect, useState } from 'react';

type Theme = 'light' | 'dark';

interface ThemeContextType {
  theme: Theme;
  toggleTheme: () => void;
  setTheme: (t: Theme) => void;
}

const ThemeContext = createContext<ThemeContextType>({
  theme: 'light',
  toggleTheme: () => {},
  setTheme: () => {},
});

export const ThemeProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const theme: Theme = 'light';

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', 'light');
    localStorage.setItem('dentrace_theme', 'light');
  }, []);

  const toggleTheme = () => {};
  const setTheme = (_t: Theme) => {};

  return (
    <ThemeContext.Provider value={{ theme, toggleTheme, setTheme }}>
      {children}
    </ThemeContext.Provider>
  );
};

export const useTheme = () => useContext(ThemeContext);
