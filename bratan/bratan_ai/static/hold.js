"use strict";

// Runs the action only after an uninterrupted press; a ring shows the progress. A short tap shows the hint instead.
const HOLD_MS = 1000, HOLD_SLOP = 16;
function holdToRun(button, hint, action) {
  let timer = null, hintTimer = null;
  const showHint = (visible) => {
    clearTimeout(hintTimer);
    hint.classList.toggle("visible", visible);
    if (visible) hintTimer = setTimeout(() => showHint(false), 2000);
  };
  const stop = () => {
    const held = timer !== null;
    clearTimeout(timer);
    timer = null;
    button.classList.toggle("holding", false);
    return held;
  };
  const start = () => {
    if (timer !== null || button.disabled) return;
    showHint(false);
    button.style.setProperty("--hold-ms", HOLD_MS + "ms");
    button.classList.toggle("holding", true);
    timer = setTimeout(() => {
      stop();
      if (button.disabled || button.hidden) return;
      window.navigator.vibrate?.(20);
      action();
    }, HOLD_MS);
  };
  const release = () => { if (stop()) showHint(true); };
  button.addEventListener("pointerdown", (event) => { if (event.isPrimary && event.button === 0) start(); });
  window.addEventListener("pointermove", (event) => {
    if (timer === null) return;
    const box = button.getBoundingClientRect();
    if (event.clientX < box.left - HOLD_SLOP || event.clientX > box.right + HOLD_SLOP
      || event.clientY < box.top - HOLD_SLOP || event.clientY > box.bottom + HOLD_SLOP) stop();
  });
  window.addEventListener("pointerup", release);
  window.addEventListener("pointercancel", stop);
  window.addEventListener("blur", stop);
  button.addEventListener("blur", stop);
  button.addEventListener("contextmenu", (event) => event.preventDefault());  // A long touch opens it on Android.
  button.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    if (!event.repeat) start();
  });
  button.addEventListener("keyup", (event) => { if (event.key === "Enter" || event.key === " ") release(); });
  button.addEventListener("click", (event) => { if (event.detail === 0) showHint(true); });  // A screen reader's tap.
}
