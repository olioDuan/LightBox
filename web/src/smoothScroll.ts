/**
 * Smooth inertia wheel scrolling (Lenis-like exponential damping) for discrete
 * mouse wheels across Glisse ScrollAreas, Modals, and scrollable panels.
 *
 * - Automatically bypasses macOS Trackpad precision gestures so native 120Hz
 *   trackpad momentum is untouched.
 * - Respects `prefers-reduced-motion: reduce`.
 * - Cancels cleanly on scrollbar drag, touch, or keyboard navigation.
 */

interface SmoothState {
  current: number;
  target: number;
  rafId: number | null;
  lastTime: number;
}

const DAMPING = 11.5; // Balanced Lenis feel: crisp start + soft deceleration
const WHEEL_GAIN = 1.15;
const SETTLE_EPS = 0.35;

function canScrollVertically(el: HTMLElement, deltaY: number): boolean {
  const maxScroll = el.scrollHeight - el.clientHeight;
  if (maxScroll <= 1) return false;
  const style = window.getComputedStyle(el);
  const ov = style.overflowY;
  if (ov !== "auto" && ov !== "scroll" && ov !== "overlay") return false;
  if (deltaY > 0) return el.scrollTop < maxScroll - 0.5;
  if (deltaY < 0) return el.scrollTop > 0.5;
  return false;
}

function findScrollContainer(start: EventTarget | null, deltaY: number): HTMLElement | null {
  let node = start instanceof HTMLElement ? start : null;
  while (node && node !== document.body && node !== document.documentElement) {
    if (node.hasAttribute("data-native-wheel")) return null;
    if (canScrollVertically(node, deltaY)) return node;
    node = node.parentElement;
  }
  const docEl = document.scrollingElement;
  if (docEl instanceof HTMLElement && canScrollVertically(docEl, deltaY)) {
    return docEl;
  }
  return null;
}

export function installSmoothWheelScroll(): () => void {
  const states = new WeakMap<HTMLElement, SmoothState>();
  const activeContainers = new Set<HTMLElement>();
  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

  let lastWheelTime = 0;
  let lastTrackpadGestureTime = 0;

  function stopContainer(el: HTMLElement) {
    const st = states.get(el);
    if (st && st.rafId !== null) {
      window.cancelAnimationFrame(st.rafId);
      st.rafId = null;
    }
    activeContainers.delete(el);
  }

  function stopAll() {
    for (const el of Array.from(activeContainers)) {
      stopContainer(el);
    }
  }

  function step(el: HTMLElement, now: number) {
    const st = states.get(el);
    if (!st) return;

    const dt = Math.min(0.05, Math.max(0.001, (now - st.lastTime) / 1000));
    st.lastTime = now;

    const maxScroll = Math.max(0, el.scrollHeight - el.clientHeight);
    st.target = Math.max(0, Math.min(maxScroll, st.target));

    const diff = st.target - st.current;
    if (Math.abs(diff) <= SETTLE_EPS) {
      el.scrollTop = st.target;
      st.current = st.target;
      st.rafId = null;
      activeContainers.delete(el);
      return;
    }

    const alpha = 1 - Math.exp(-DAMPING * dt);
    st.current += diff * alpha;
    el.scrollTop = st.current;

    st.rafId = window.requestAnimationFrame((t) => step(el, t));
  }

  function onWheel(e: WheelEvent) {
    if (e.defaultPrevented || reducedMotionQuery.matches) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.deltaY === 0) return;
    if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;

    const now = performance.now();
    const gap = now - lastWheelTime;
    lastWheelTime = now;

    // Detect macOS precision Trackpad gestures so native 120Hz trackpad
    // inertia is never double-smoothed:
    // - Non-zero horizontal drift (deltaX !== 0), OR
    // - Frame-locked rapid small-delta stream (gap < 22ms & |deltaY| < 32), OR
    // - Continuation of a Trackpad deceleration tail within 120ms with tiny deltas.
    const isLikelyTrackpad =
      e.deltaMode === 0 &&
      (e.deltaX !== 0 ||
        (gap < 22 && Math.abs(e.deltaY) < 32) ||
        (now - lastTrackpadGestureTime < 120 && Math.abs(e.deltaY) < 28));

    if (isLikelyTrackpad) {
      lastTrackpadGestureTime = now;
      stopAll();
      return;
    }

    const container = findScrollContainer(e.target, e.deltaY);
    if (!container) return;

    // Normalize delta across line / page / pixel modes
    let deltaPx = e.deltaY;
    if (e.deltaMode === 1) {
      deltaPx = e.deltaY * 34;
    } else if (e.deltaMode === 2) {
      deltaPx = e.deltaY * container.clientHeight * 0.85;
    } else {
      deltaPx = e.deltaY * WHEEL_GAIN;
    }

    e.preventDefault();

    let st = states.get(container);
    const maxScroll = Math.max(0, container.scrollHeight - container.clientHeight);
    if (!st || st.rafId === null) {
      st = {
        current: container.scrollTop,
        target: container.scrollTop,
        rafId: null,
        lastTime: now,
      };
      states.set(container, st);
    } else if (Math.abs(container.scrollTop - st.current) > 4) {
      // External scroll change (e.g. programmatic scrollTo): re-anchor smoothly
      st.current = container.scrollTop;
      st.target = container.scrollTop;
    }

    st.target = Math.max(0, Math.min(maxScroll, st.target + deltaPx));

    if (st.rafId === null) {
      st.lastTime = now;
      activeContainers.add(container);
      st.rafId = window.requestAnimationFrame((t) => step(container, t));
    }
  }

  function onPointerDown() {
    stopAll();
  }

  function onKeyDown(e: KeyboardEvent) {
    if (
      e.key === "PageUp" ||
      e.key === "PageDown" ||
      e.key === "Home" ||
      e.key === "End" ||
      e.key === " "
    ) {
      stopAll();
    }
  }

  window.addEventListener("wheel", onWheel, { passive: false });
  window.addEventListener("pointerdown", onPointerDown, { passive: true });
  window.addEventListener("keydown", onKeyDown, { passive: true });

  return () => {
    stopAll();
    window.removeEventListener("wheel", onWheel);
    window.removeEventListener("pointerdown", onPointerDown);
    window.removeEventListener("keydown", onKeyDown);
  };
}
