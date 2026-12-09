"use strict";

// Ingress is same-origin with HA, but iframe documents do not inherit CSS variables.
// Read only presentation values from the embedding frame; never copy the hass object.
(() => {
  const root = document.documentElement;
  const systemTheme = window.matchMedia("(prefers-color-scheme: dark)");
  const properties = {
    "--canvas": ["--primary-background-color"],
    "--surface": ["--ha-card-background", "--card-background-color"],
    "--ink": ["--primary-text-color"],
    "--muted": ["--secondary-text-color"],
    "--line": ["--ha-card-border-color", "--divider-color"],
    "--soft": ["--secondary-background-color"],
    "--selected": ["--ha-color-fill-primary-normal-resting"],
    "--accent": ["--primary-color"],
    "--accent-text": ["--text-primary-color"],
    "--review-line": ["--warning-color"],
    "--card-radius": ["--ha-card-border-radius"],
    "--font-family": ["--ha-font-family-body", "--paper-font-body1_-_font-family"],
  };
  let observer;

  function syncTheme() {
    let frame;
    try {
      frame = window.frameElement;
      if (!frame) return; // Standalone/demo: use the system color scheme.
      const host = frame.ownerDocument.querySelector("home-assistant");
      if (!host) return;
      const style = frame.ownerDocument.defaultView.getComputedStyle(frame);
      // HA exposes the effective mode, including profile, auto and backend theme settings.
      const dark = host.hass?.themes?.darkMode ?? systemTheme.matches;
      root.dataset.haTheme = dark ? "dark" : "light";
      root.style.colorScheme = dark ? "dark" : "light";
      for (const [target, sources] of Object.entries(properties)) {
        const value = sources.map(name => style.getPropertyValue(name).trim()).find(Boolean);
        if (value) root.style.setProperty(target, value);
        else root.style.removeProperty(target); // Do not retain values from a previous theme.
      }
      if (!observer) {
        observer = new MutationObserver(syncTheme);
        // Theme variables can live on HA itself, a panel or the document root.
        // Cross shadow roots through their hosts without scanning device/card content.
        for (let node = frame; node; node = node.parentElement || node.getRootNode().host) {
          observer.observe(node, { attributes: true, attributeFilter: ["style", "class"] });
        }
      }
    } catch {
      // A cross-origin embed must remain usable with the neutral standalone palette.
      observer?.disconnect();
      observer = undefined;
      delete root.dataset.haTheme;
      root.style.removeProperty("color-scheme");
      for (const target of Object.keys(properties)) root.style.removeProperty(target);
    }
  }

  systemTheme.addEventListener("change", syncTheme);
  window.addEventListener("pageshow", syncTheme);
  document.addEventListener("visibilitychange", syncTheme);
  syncTheme();
})();
