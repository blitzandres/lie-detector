/**
 * Theme — one source of truth for colour in both CSS and <canvas>.
 *
 * Colours live as CSS custom properties (Apple system palette, light + dark variants) in
 * overlay.css. Canvas renderers call palette() each frame; it re-reads the variables only when
 * the theme actually changes, so drawing stays cheap. The user can pick Auto / Light / Dark;
 * Auto follows the OS (prefers-color-scheme) and the choice is remembered in localStorage.
 */
const STORAGE_KEY = "blitz.theme";
const VARS = {
  blue: "--blue", green: "--green", orange: "--orange", red: "--red", purple: "--purple",
  yellow: "--yellow", teal: "--teal", pink: "--pink", indigo: "--indigo", mint: "--mint",
  gray: "--gray", text: "--label", secondary: "--label-2", tertiary: "--label-3",
  grid: "--separator", fill: "--fill",
};

let _cache = null;
let _version = 0;

export function palette() {
  if (_cache && _cache.version === _version) return _cache;
  const cs = getComputedStyle(document.documentElement);
  const p = { version: _version };
  for (const [k, v] of Object.entries(VARS)) p[k] = (cs.getPropertyValue(v) || "").trim() || "#8e8e93";
  p.status = { CALIBRATING: p.blue, CLEAR: p.green, WATCH: p.orange, FLAG: p.red };
  p.family = { visual: p.blue, audio: p.teal, linguistic: p.orange, physio: p.pink };
  p.dark = document.documentElement.dataset.resolvedTheme === "dark";
  p.font = '-apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", Inter, system-ui, sans-serif';
  p.mono = 'ui-monospace, "SF Mono", SFMono-Regular, Menlo, monospace';
  _cache = p;
  return p;
}

/** "#rrggbb" or "rgb(...)" + alpha -> rgba() string. */
export function alpha(color, a) {
  const clamp = Math.max(0, Math.min(1, a)).toFixed(3);
  if (color && color[0] === "#") {
    let hex = color.slice(1);
    if (hex.length === 3) hex = hex.split("").map((c) => c + c).join("");
    const r = parseInt(hex.slice(0, 2), 16), g = parseInt(hex.slice(2, 4), 16), b = parseInt(hex.slice(4, 6), 16);
    return `rgba(${r},${g},${b},${clamp})`;
  }
  const m = /rgba?\(([^)]+)\)/.exec(color || "");
  if (m) {
    const [r, g, b] = m[1].split(",").map((s) => parseFloat(s));
    return `rgba(${r},${g},${b},${clamp})`;
  }
  return color;
}

/**
 * Size a canvas for crisp drawing on Retina screens. Returns {ctx, w, h} in CSS pixels;
 * the context is pre-scaled so callers draw in CSS-pixel coordinates.
 */
export function fitCanvas(canvas, fallbackW = 300, fallbackH = 300) {
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  const w = canvas.clientWidth || fallbackW;
  const h = canvas.clientHeight || fallbackH;
  const bw = Math.round(w * dpr), bh = Math.round(h * dpr);
  if (canvas.width !== bw || canvas.height !== bh) { canvas.width = bw; canvas.height = bh; }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

/** Theme picker: "auto" | "light" | "dark". Resolves to data-resolved-theme on <html>. */
export class ThemeController {
  constructor(buttons) {
    this.buttons = buttons || [];
    this.media = window.matchMedia("(prefers-color-scheme: dark)");
    this.choice = localStorage.getItem(STORAGE_KEY) || "auto";
    this.media.addEventListener("change", () => this.apply());
    for (const b of this.buttons) b.addEventListener("click", () => this.set(b.dataset.theme));
    this.apply();
  }

  set(choice) {
    this.choice = ["light", "dark"].includes(choice) ? choice : "auto";
    localStorage.setItem(STORAGE_KEY, this.choice);
    this.apply();
  }

  apply() {
    const resolved = this.choice === "auto" ? (this.media.matches ? "dark" : "light") : this.choice;
    const root = document.documentElement;
    root.dataset.theme = this.choice;
    root.dataset.resolvedTheme = resolved;
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.content = resolved === "dark" ? "#000000" : "#f5f5f7";
    for (const b of this.buttons) b.setAttribute("aria-pressed", String(b.dataset.theme === this.choice));
    _version += 1;
  }
}
