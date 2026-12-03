/* VitePress client integration for DocumenterCodeBlocks.jl:
 *   - Line-number gutter click / shift-click / drag selection & #c-...-L... hashes
 *   - Permalink (.block-link) copy-URL button
 *   - Capture-phase hook on .dcb-code-block > button.copy (copies selected or all lines)
 *   - Doxygen-style hover/focus reference popups (.ref-popup)
 *   - Idempotent per-page setup across VitePress SPA route changes
 */

export interface CodeBlocksRouter {
  onAfterRouteChange?: (to: string) => void | Promise<void>;
}

// Block ids are content hashes: c-<8 hex>, with -2/-3 ... for same-page dupes.
const HASH_RE = /^#(c-[0-9a-f]+(?:-\d+)?)(?:-L(\d+)(?:-L(\d+))?)?$/;

const LINK_SVG =
  '<svg viewBox="0 0 640 512" fill="currentColor" aria-hidden="true">' +
  '<path d="M579.8 267.7c56.5-56.5 56.5-148 0-204.5c-50-50-128.8-56.5-186.3-15.4l-1.6 1.1c-14.4 10.3-17.7 30.3-7.4 44.6s30.3 17.7 44.6 7.4l1.6-1.1c32.1-22.9 76-19.3 103.8 8.6c31.5 31.5 31.5 82.5 0 114L422.3 334.8c-31.5 31.5-82.5 31.5-114 0c-27.9-27.9-31.5-71.8-8.6-103.8l1.1-1.6c10.3-14.4 6.9-34.4-7.4-44.6s-34.4-6.9-44.6 7.4l-1.1 1.6C206.5 251.2 213 330 263 380c56.5 56.5 148 56.5 204.5 0L579.8 267.7zM60.2 244.3c-56.5 56.5-56.5 148 0 204.5c50 50 128.8 56.5 186.3 15.4l1.6-1.1c14.4-10.3 17.7-30.3 7.4-44.6s-30.3-17.7-44.6-7.4l-1.6 1.1c-32.1 22.9-76 19.3-103.8-8.6C74 372 74 321 105.5 289.5L217.7 177.2c31.5-31.5 82.5-31.5 114 0c27.9 27.9 31.5 71.8 8.6 103.9l-1.1 1.6c-10.3 14.4-6.9 34.4 7.4 44.6s34.4 6.9 44.6-7.4l1.1-1.6C433.5 260.8 427 182 377 132c-56.5-56.5-148-56.5-204.5 0L60.2 244.3z"/></svg>';

const CHECK_SVG =
  '<svg viewBox="0 0 448 512" fill="currentColor" aria-hidden="true">' +
  '<path d="M438.6 105.4c12.5 12.5 12.5 32.8 0 45.3l-256 256c-12.5 12.5-32.8 12.5-45.3 0l-128-128c-12.5-12.5-12.5-32.8 0-45.3s32.8-12.5 45.3 0L160 338.7 393.4 105.4c12.5-12.5 32.8-12.5 45.3 0z"/></svg>';

const SHOW_DELAY = 150;
const HIDE_DELAY = 300;
const LINK_COPIED_MS = 1500;
const BUTTON_COPIED_MS = 2000;

interface AnchorState {
  pre: HTMLPreElement;
  line: number;
}

interface DragState {
  pre: HTMLPreElement;
  wrap: HTMLElement;
  start: number;
}

interface LineRange {
  a: number;
  b: number;
}

let globalListenersBound = false;
let anchor: AnchorState | null = null;
let drag: DragState | null = null;
let suppressClick = false;

let popup: HTMLDivElement | null = null;
let showTimer: number | null = null;
let hideTimer: number | null = null;
let tipMap = new Map<string, HTMLElement>();

const copiedTimers = new WeakMap<HTMLElement, number>();
const armedWraps = new WeakSet<HTMLElement>();
const armedLinks = new WeakSet<HTMLAnchorElement>();

// ---- clipboard & permalink helpers -----------------------------------------

function writeClipboard(text: string): Promise<void> {
  if (navigator.clipboard && window.isSecureContext) {
    return navigator.clipboard.writeText(text);
  }
  return new Promise<void>((resolve, reject) => {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      if (document.execCommand("copy")) {
        resolve();
      } else {
        reject(new Error("execCommand"));
      }
    } catch (err) {
      reject(err);
    } finally {
      ta.remove();
    }
  });
}

function copyLinkUrl(text: string, link: HTMLAnchorElement): void {
  writeClipboard(text)
    .then(() => {
      link.innerHTML = CHECK_SVG;
      link.classList.add("copied");
      const prev = copiedTimers.get(link);
      if (prev !== undefined) window.clearTimeout(prev);
      copiedTimers.set(
        link,
        window.setTimeout(() => {
          link.innerHTML = LINK_SVG;
          link.classList.remove("copied");
          copiedTimers.delete(link);
        }, LINK_COPIED_MS),
      );
    })
    .catch(() => {});
}

function addPermalinks(): void {
  document.querySelectorAll<HTMLPreElement>('.vp-doc pre[id^="c-"]').forEach((pre) => {
    if (pre.querySelector(".block-link")) return;
    const link = document.createElement("a");
    link.className = "block-link";
    link.setAttribute("aria-label", "Copy link to this code block");
    link.title = "Copy link to this code block";
    link.href = "#" + pre.id;
    link.innerHTML = LINK_SVG;
    link.addEventListener("click", (e: MouseEvent) => {
      if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey || e.button !== 0) {
        return;
      }
      e.preventDefault();
      if (!selectedRange(pre)) setHash("#" + pre.id);
      copyLinkUrl(location.href, link);
    });
    pre.appendChild(link);
  });
}

// ---- copy-code button hook -------------------------------------------------

function onCopyClick(e: MouseEvent): void {
  const target = e.target as Element | null;
  const btn = target?.closest<HTMLButtonElement>(".dcb-code-block > button.copy");
  if (!btn) return;

  const block = btn.closest(".dcb-code-block");
  const pre = block?.querySelector<HTMLPreElement>('pre[id^="c-"]') ?? null;
  if (!pre) return;

  e.stopImmediatePropagation();
  e.preventDefault();

  const allLines = pre.querySelectorAll<HTMLElement>(".line");
  let text: string;
  if (allLines.length > 0) {
    const r = selectedRange(pre);
    const lines = r
      ? Array.from(allLines).slice(r.a - 1, r.b)
      : Array.from(allLines);
    text = lines.map((l) => l.textContent ?? "").join("\n");
  } else {
    const code = pre.querySelector("code");
    text = (code?.textContent ?? "").replace(/\n$/, "");
  }

  writeClipboard(text)
    .then(() => {
      btn.classList.add("copied");
      const prev = copiedTimers.get(btn);
      if (prev !== undefined) window.clearTimeout(prev);
      copiedTimers.set(
        btn,
        window.setTimeout(() => {
          btn.classList.remove("copied");
          copiedTimers.delete(btn);
        }, BUTTON_COPIED_MS),
      );
    })
    .catch(() => {});
}

// ---- line numbers & hash selection -----------------------------------------

function lnStart(pre: HTMLPreElement): number {
  const wrap = pre.querySelector<HTMLElement>(".code-lines");
  const start = wrap?.dataset.lnStart ? parseInt(wrap.dataset.lnStart, 10) : 1;
  return Number.isNaN(start) ? 1 : start;
}

function rangeHash(pre: HTMLPreElement, a: number, b: number): string {
  const off = lnStart(pre) - 1;
  const start = a + off;
  const end = b + off;
  return start === end ? `#${pre.id}-L${start}` : `#${pre.id}-L${start}-L${end}`;
}

function selectedRange(pre: HTMLPreElement): LineRange | null {
  const m = HASH_RE.exec(location.hash);
  if (!(m && m[1] === pre.id && m[2])) return null;
  const off = lnStart(pre) - 1;
  const n = pre.querySelectorAll(".line").length;
  const l1 = +m[2];
  const l2 = m[3] ? +m[3] : l1;
  const a = Math.max(Math.min(l1, l2) - off, 1);
  const b = Math.min(Math.max(l1, l2) - off, n);
  return a <= b ? { a, b } : null;
}

function clearHighlights(): void {
  document.querySelectorAll(".line.hl").forEach((el) => {
    el.classList.remove("hl");
  });
  document.querySelectorAll("pre.hl-block").forEach((el) => {
    el.classList.remove("hl-block");
  });
}

function highlightRange(pre: HTMLPreElement, a: number, b: number): void {
  clearHighlights();
  const lines = pre.querySelectorAll(".line");
  for (let n = Math.max(a, 1); n <= b && n <= lines.length; n++) {
    lines[n - 1].classList.add("hl");
  }
}

function applyHash(hash: string, scroll: boolean): void {
  clearHighlights();
  const m = HASH_RE.exec(hash || "");
  if (!m) return;
  const pre = document.getElementById(m[1]);
  if (!(pre instanceof HTMLPreElement)) return;
  if (!m[2]) {
    pre.classList.add("hl-block");
    if (scroll) pre.scrollIntoView({ block: "center" });
    return;
  }
  const off = lnStart(pre) - 1;
  const l1 = +m[2];
  const l2 = m[3] ? +m[3] : l1;
  const a = Math.min(l1, l2) - off;
  const b = Math.max(l1, l2) - off;
  highlightRange(pre, a, b);
  const lines = pre.querySelectorAll(".line");
  if (scroll && a >= 1 && lines[a - 1]) {
    lines[a - 1].scrollIntoView({ block: "center" });
  }
}

function setHash(hash: string): void {
  history.replaceState(null, "", hash);
  applyHash(hash, false);
}

function onGutterMouseDown(e: MouseEvent): void {
  if (e.button !== 0) return;
  const target = e.target as Element | null;
  const num = target?.closest(".line-num");
  if (!num) return;
  const span = num.parentElement;
  const pre = span?.closest<HTMLPreElement>('pre[id^="c-"]');
  const wrap = span?.parentElement;
  if (!span || !pre || !wrap) return;

  const line = Array.prototype.indexOf.call(wrap.children, span) + 1;
  if (e.shiftKey && anchor && anchor.pre === pre) {
    const a = Math.min(anchor.line, line);
    const b = Math.max(anchor.line, line);
    setHash(rangeHash(pre, a, b));
  } else {
    drag = { pre, wrap, start: line };
    highlightRange(pre, line, line);
  }
  e.preventDefault();
}

function armGutters(): void {
  document
    .querySelectorAll<HTMLElement>('.vp-doc pre[id^="c-"] .code-lines')
    .forEach((wrap) => {
      if (armedWraps.has(wrap)) return;
      armedWraps.add(wrap);
      wrap.addEventListener("mousedown", onGutterMouseDown);
    });
}

function lineFromPointer(wrap: HTMLElement, clientY: number): number {
  const children = wrap.children;
  if (children.length === 0) return 1;
  if (clientY <= children[0].getBoundingClientRect().top) return 1;
  for (let i = 0; i < children.length; i++) {
    if (clientY < children[i].getBoundingClientRect().bottom) return i + 1;
  }
  return children.length;
}

function onDragMove(e: MouseEvent): void {
  if (!drag) return;
  const line = lineFromPointer(drag.wrap, e.clientY);
  highlightRange(drag.pre, Math.min(drag.start, line), Math.max(drag.start, line));
}

function onDragEnd(e: MouseEvent): void {
  if (!drag) return;
  const line = lineFromPointer(drag.wrap, e.clientY);
  const a = Math.min(drag.start, line);
  const b = Math.max(drag.start, line);
  anchor = { pre: drag.pre, line: drag.start };
  setHash(rangeHash(drag.pre, a, b));
  drag = null;
  suppressClick = true;
}

function onDocumentClick(e: MouseEvent): void {
  if (suppressClick) {
    suppressClick = false;
    return;
  }
  const m = HASH_RE.exec(location.hash);
  if (!m) return;
  const target = e.target as Element | null;
  const pre = target?.closest<HTMLPreElement>('pre[id^="c-"]');
  if ((pre && pre.id === m[1]) || target?.closest(".ref-popup")) return;
  clearHighlights();
  anchor = null;
  history.replaceState(null, "", location.pathname + location.search);
}

function onHashChange(): void {
  applyHash(location.hash, true);
}

// ---- reference hover popups ------------------------------------------------

function buildTipMap(): void {
  tipMap = new Map<string, HTMLElement>();
  document.querySelectorAll<HTMLElement>(".ref-tips .ref-tip[data-for]").forEach((tip) => {
    const key = tip.getAttribute("data-for");
    if (key) tipMap.set(key, tip);
  });
}

function getPopup(): HTMLDivElement {
  if (!popup) {
    popup = document.createElement("div");
    popup.className = "ref-popup";
    popup.addEventListener("mouseenter", cancelHide);
    popup.addEventListener("mouseleave", scheduleHide);
    document.body.appendChild(popup);
  }
  return popup;
}

function parseTargets(link: HTMLAnchorElement): Array<[string, string]> | null {
  const raw = link.getAttribute("data-ref-targets");
  if (!raw) return null;
  try {
    const parsed: unknown = JSON.parse(raw);
    if (
      Array.isArray(parsed) &&
      parsed.length > 1 &&
      parsed.every(
        (item): item is [string, string] =>
          Array.isArray(item) &&
          item.length >= 2 &&
          typeof item[0] === "string" &&
          typeof item[1] === "string",
      )
    ) {
      return parsed;
    }
    return null;
  } catch {
    return null;
  }
}

function tipClone(href: string): HTMLElement | null {
  const tip = tipMap.get(href);
  if (!tip) return null;
  const clone = tip.cloneNode(true) as HTMLElement;
  clone.removeAttribute("data-for");
  return clone;
}

function positionPopup(link: HTMLAnchorElement): void {
  const p = getPopup();
  const r = link.getBoundingClientRect();
  const margin = 8;
  const pw = p.offsetWidth;
  const ph = p.offsetHeight;
  const left = Math.max(margin, Math.min(r.left, window.innerWidth - pw - margin));
  let top = r.bottom + 6;
  if (top + ph > window.innerHeight - margin && r.top - 6 - ph > margin) {
    top = r.top - 6 - ph;
  }
  p.style.left = `${left + window.scrollX}px`;
  p.style.top = `${top + window.scrollY}px`;
}

function selectTarget(
  list: HTMLUListElement,
  li: HTMLLIElement,
  detail: HTMLDivElement,
  href: string,
  link: HTMLAnchorElement,
): void {
  list.querySelectorAll("li").forEach((x) => {
    x.classList.remove("selected");
  });
  li.classList.add("selected");
  detail.innerHTML = "";
  const clone = tipClone(href);
  if (clone) {
    detail.appendChild(clone);
    positionPopup(link);
  }
}

function showPopupFor(link: HTMLAnchorElement): void {
  const targets = parseTargets(link);
  const p = getPopup();
  p.innerHTML = "";

  if (targets) {
    const list = document.createElement("ul");
    list.className = "ref-popup-targets";
    const detail = document.createElement("div");
    detail.className = "ref-popup-detail";
    targets.forEach(([label, href], i) => {
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.textContent = label;
      a.href = new URL(href, location.href).href;
      li.appendChild(a);
      li.addEventListener("mouseenter", () => {
        selectTarget(list, li, detail, href, link);
      });
      list.appendChild(li);
      if (i === 0) selectTarget(list, li, detail, href, link);
    });
    p.appendChild(list);
    p.appendChild(detail);
  } else {
    const key = link.getAttribute("data-ref-tip") || link.getAttribute("href");
    const clone = key ? tipClone(key) : null;
    if (!clone) return;
    p.appendChild(clone);
  }
  p.style.display = "block";
  positionPopup(link);
}

function hidePopup(): void {
  if (popup) {
    popup.style.display = "none";
    popup.innerHTML = "";
  }
}

function cancelHide(): void {
  if (hideTimer !== null) {
    window.clearTimeout(hideTimer);
    hideTimer = null;
  }
}

function scheduleHide(): void {
  cancelHide();
  hideTimer = window.setTimeout(hidePopup, HIDE_DELAY);
}

function onLinkEnter(e: Event): void {
  const link = e.currentTarget;
  if (!(link instanceof HTMLAnchorElement)) return;
  cancelHide();
  if (showTimer !== null) window.clearTimeout(showTimer);
  showTimer = window.setTimeout(() => {
    showPopupFor(link);
  }, SHOW_DELAY);
}

function onLinkLeave(): void {
  if (showTimer !== null) {
    window.clearTimeout(showTimer);
    showTimer = null;
  }
  scheduleHide();
}

function onKeyDown(e: KeyboardEvent): void {
  if (e.key === "Escape") hidePopup();
}

function setupRefPopups(): void {
  if (showTimer !== null) {
    window.clearTimeout(showTimer);
    showTimer = null;
  }
  cancelHide();
  hidePopup();
  buildTipMap();
  if (tipMap.size === 0) return;

  document.querySelectorAll<HTMLAnchorElement>("a.julia-ref").forEach((link) => {
    if (armedLinks.has(link)) return;
    armedLinks.add(link);
    link.addEventListener("mouseenter", onLinkEnter);
    link.addEventListener("mouseleave", onLinkLeave);
    link.addEventListener("focus", onLinkEnter);
    link.addEventListener("blur", onLinkLeave);
  });
}

// ---- page lifecycle --------------------------------------------------------

function setupPage(): void {
  anchor = null;
  drag = null;
  suppressClick = false;
  addPermalinks();
  armGutters();
  applyHash(location.hash, true);
  setupRefPopups();
}

export function initCodeBlocks(router?: CodeBlocksRouter): void {
  if (typeof window === "undefined" || typeof document === "undefined") {
    return;
  }

  if (!globalListenersBound) {
    globalListenersBound = true;
    document.addEventListener("mousemove", onDragMove);
    document.addEventListener("mouseup", onDragEnd);
    document.addEventListener("click", onDocumentClick);
    document.addEventListener("click", onCopyClick, true);
    document.addEventListener("keydown", onKeyDown);
    window.addEventListener("hashchange", onHashChange);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", setupPage, { once: true });
  } else {
    setupPage();
    // In VitePress dev mode, enhanceApp can run before Vue mounts .vp-doc.
    if (!document.querySelector(".vp-doc")) {
      window.requestAnimationFrame(setupPage);
    }
  }

  if (router) {
    const prevOnAfterRouteChange = router.onAfterRouteChange;
    router.onAfterRouteChange = (to: string) => {
      const res = prevOnAfterRouteChange?.(to);
      window.setTimeout(() => {
        window.requestAnimationFrame(() => {
          setupPage();
        });
      }, 0);
      return res;
    };
  }
}
