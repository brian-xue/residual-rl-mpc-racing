// Small helpers: elements, numbers, colors, the tooltip and messages. Text always goes in as text, never as HTML.

export const $ = (q, el = document) => el.querySelector(q);

export function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "data") Object.assign(el.dataset, v);
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k in el) el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat(3).filter((x) => x != null && x !== false));
  return el;
}

const SVG = "http://www.w3.org/2000/svg";
export function icon(name, cls = "") {
  const s = document.createElementNS(SVG, "svg"), u = document.createElementNS(SVG, "use");
  s.setAttribute("class", `icon ${cls}`);
  s.setAttribute("aria-hidden", "true");
  u.setAttribute("href", `#i-${name}`);
  s.append(u);
  return s;
}
export const badge = (kind, text, title) => h("span", { class: `badge ${kind}`, title }, icon(kind), text);
export const mark = (role) => h("i", { class: `mark ${role}` });
export const key = (role, text, value) => h("div", { class: "key" }, mark(role), h("span", {}, text), value != null && h("span", { class: "val" }, value));

// A number with d digits after the point. No "-0.00", a real minus sign, a dash where there is none.
export function num(x, d = 2) {
  if (x == null || !Number.isFinite(x)) return "–";
  const s = x.toFixed(d);
  return (Number(s) === 0 ? s.replace("-", "") : s).replace("-", "−");
}
export const full = (x) => (x == null ? "–" : typeof x === "number" ? String(x).replace("-", "−") : String(x));
export const count = (n) => n.toLocaleString("en-US");
export const clamp = (x, a, b) => Math.min(Math.max(x, a), b);

const NAMES = ["page", "surface", "raise", "ink", "ink2", "grid", "axis", "road", "wall", "mpc", "cmd", "res", "other", "good", "warning", "serious", "critical"];
export const color = {};
export function readColors() {
  const s = getComputedStyle(document.documentElement);
  for (const n of NAMES) color[n] = s.getPropertyValue(`--${n}`).trim();
}

// A canvas at the resolution of the screen, cleared. Returns [context, width, height] in CSS pixels.
export function sheet(canvas, w = canvas.clientWidth, ht = canvas.clientHeight) {
  const r = window.devicePixelRatio || 1, W = Math.round(w * r), H = Math.round(ht * r), c = canvas.getContext("2d");
  if (canvas.width !== W || canvas.height !== H) [canvas.width, canvas.height] = [W, H];
  c.setTransform(r, 0, 0, r, 0, 0);
  c.clearRect(0, 0, w, ht);
  return [c, w, ht];
}

export const tip = {
  show(x, y, ...kids) {
    const el = $("#tip");
    el.replaceChildren(...kids.flat(3).filter(Boolean));
    el.hidden = false;
    const b = el.getBoundingClientRect();
    el.style.left = `${x + 14 + b.width > innerWidth ? Math.max(x - 14 - b.width, 4) : x + 14}px`;
    el.style.top = `${clamp(y + 14, 4, innerHeight - b.height - 4)}px`;
  },
  hide() { $("#tip").hidden = true; },
};

let gone = 0;
export function toast(text, ms = 5000) {
  const el = $("#toast");
  el.textContent = text;
  el.hidden = false;
  clearTimeout(gone);
  gone = setTimeout(quiet, ms);
}
export function quiet() { $("#toast").hidden = true; }
