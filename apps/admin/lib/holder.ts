/** Geometry for the simple flow: tools from the toolset placed on a printable holder (flat toolboard or Gridfinity bin).
 *  Everything is millimetres, x right, y DOWN, origin = the holder's top-left corner — the same frame the server cuts in. */

export type HolderKind = 'board' | 'gridfinity';
export const GRID_MM = 42;
/** Space kept between pockets and around them. */
export const GAP_MM = 8;
/** Printer beds are commonly 220–256 mm; past this we say so. */
export const BED_MM = 256;

export interface Placement { x: number; y: number; rot: number; depth?: number }
export interface Sized { id: string; polygon_mm: number[][]; thickness_mm: number | null }

/** Same rule as the server's `holder.default_depth`: half the tool, 5–25 mm, 10 when the thickness is unknown. */
export function defaultDepth(thickness: number | null | undefined): number {
  if (!thickness || thickness <= 0) return 10;
  return Math.min(25, Math.max(5, Math.round(thickness * 0.5)));
}

/** The outline turned by `rot` degrees about its own middle, with its bounding box's top-left at (0, 0). */
export function rotatedRing(poly: number[][], rot: number): { ring: number[][]; w: number; h: number } {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of poly) { minX = Math.min(minX, x); minY = Math.min(minY, y); maxX = Math.max(maxX, x); maxY = Math.max(maxY, y); }
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
  const a = (rot * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
  const pts = poly.map(([x, y]) => [(x - cx) * c - (y - cy) * s, (x - cx) * s + (y - cy) * c]);
  let rx0 = Infinity, ry0 = Infinity, rx1 = -Infinity, ry1 = -Infinity;
  for (const [x, y] of pts) { rx0 = Math.min(rx0, x); ry0 = Math.min(ry0, y); rx1 = Math.max(rx1, x); ry1 = Math.max(ry1, y); }
  return { ring: pts.map(([x, y]) => [x - rx0, y - ry0]), w: rx1 - rx0, h: ry1 - ry0 };
}

export function placedRing(poly: number[][], p: Placement): number[][] {
  return rotatedRing(poly, p.rot).ring.map(([x, y]) => [x + p.x, y + p.y]);
}

/** The segmentation service may fall back to its largest component when a point misses.
 * Keep the previous edit if that happens or the result is the background around the tools. */
function pickArea(ring: number[][], point: number[], photo: number[]): number {
  const [x, y] = point;
  let twiceArea = 0, inside = false;
  let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [ax, ay] = ring[j], [bx, by] = ring[i];
    left = Math.min(left, ax); right = Math.max(right, ax);
    top = Math.min(top, ay); bottom = Math.max(bottom, ay);
    twiceArea += ax * by - bx * ay;
    if ((ay > y) !== (by > y) && x < ax + (y - ay) * (bx - ax) / (by - ay)) inside = !inside;
  }
  const area = Math.abs(twiceArea) / 2;
  if (right - left >= 0.98 * photo[0] || bottom - top >= 0.98 * photo[1] || area > 0.85 * photo[0] * photo[1]) return -1;
  return inside && area >= 100 ? area : 0;
}

/** A tap on lettering can find only the label. For a small result try a second
 * prediction with context around the tap, independent of the previous tool. */
export async function pickToolOutline(point: number[], photo: number[], predict: (box: number[] | null) => Promise<number[][]>) {
  const first = await predict(null);
  const [w, h] = photo, [x, y] = point, frame = w * h;
  const area = pickArea(first, point, photo);
  if (area < 0) return null;
  if (area >= 0.03 * frame) return first;
  const r = 0.30 * Math.min(w, h);
  const box = [Math.max(0, x - r), Math.max(0, y - r), Math.min(w - 1, x + r), Math.min(h - 1, y + r)];
  const whole = await predict(box).catch(() => null);
  if (whole) {
    const expanded = pickArea(whole, point, photo);
    if (expanded > 1.12 * area && expanded < 0.20 * frame) return whole;
  }
  return area ? first : null;
}

export function ringPath(ring: number[][]): string {
  return ring.map(([x, y], i) => `${i ? 'L' : 'M'}${x.toFixed(2)} ${y.toFixed(2)}`).join(' ') + ' Z';
}

export interface Arrangement { placed: Record<string, Placement>; width: number; height: number; nx: number; ny: number }

/** Lay the tools out in rows (tallest first) and size the holder around them. Rotations and depths are kept.
 *  A toolboard is exactly as big as it needs to be; a Gridfinity bin is rounded up to whole 42 mm cells and the
 *  tools are centred in it. */
export function arrange(tools: Sized[], prev: Record<string, Placement>, kind: HolderKind, margin = GAP_MM): Arrangement {
  const items = tools.map((t) => {
    const rot = prev[t.id]?.rot ?? 0;
    const { w, h } = rotatedRing(t.polygon_mm, rot);
    return { id: t.id, rot, w, h, depth: prev[t.id]?.depth };
  });
  if (!items.length) return { placed: {}, width: kind === 'gridfinity' ? GRID_MM : 100, height: kind === 'gridfinity' ? GRID_MM : 100, nx: 1, ny: 1 };
  const area = items.reduce((s, i) => s + (i.w + GAP_MM) * (i.h + GAP_MM), 0);
  const rowWidth = Math.max(...items.map((i) => i.w), Math.sqrt(area) * 1.15);
  const order = [...items].sort((a, b) => b.h - a.h);
  const placed: Record<string, Placement> = {};
  let x = 0, y = 0, rowH = 0, extW = 0;
  for (const it of order) {
    if (x > 0 && x + it.w > rowWidth + 0.01) { x = 0; y += rowH + GAP_MM; rowH = 0; }
    placed[it.id] = { x, y, rot: it.rot, depth: it.depth };
    x += it.w + GAP_MM;
    extW = Math.max(extW, x - GAP_MM);
    rowH = Math.max(rowH, it.h);
  }
  const extH = y + rowH;
  let width = Math.ceil(extW + 2 * margin), height = Math.ceil(extH + 2 * margin), nx = 1, ny = 1;
  if (kind === 'gridfinity') {
    nx = Math.max(1, Math.ceil((extW + 2 * 3) / GRID_MM));
    ny = Math.max(1, Math.ceil((extH + 2 * 3) / GRID_MM));
    width = nx * GRID_MM; height = ny * GRID_MM;
  }
  const ox = (width - extW) / 2, oy = (height - extH) / 2;
  for (const id of Object.keys(placed)) { placed[id].x += ox; placed[id].y += oy; }
  return { placed, width, height, nx, ny };
}

// ---------------------------------------------------------------- simple shapes drawn straight onto the holder

export type ShapeKind = 'rect' | 'oval';
export interface ShapeItem { id: string; kind: ShapeKind; name: string; w: number; h: number }

export function shapePolygon(s: Pick<ShapeItem, 'kind' | 'w' | 'h'>): number[][] {
  const w = Math.max(1, s.w), h = Math.max(1, s.h);
  if (s.kind === 'rect') return [[0, 0], [w, 0], [w, h], [0, h]];
  const n = 96;
  return Array.from({ length: n }, (_, i) => { const a = (i / n) * 2 * Math.PI; return [w / 2 + (w / 2) * Math.cos(a), h / 2 + (h / 2) * Math.sin(a)]; });
}

// ---------------------------------------------------------------- redrawing part of an outline (the editor)

const dist = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const pathLength = (p: number[][]) => p.reduce((s, q, i) => (i ? s + dist(p[i - 1], q) : 0), 0);
function diagonal(p: number[][]): number {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of p) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  return Math.hypot(x1 - x0, y1 - y0);
}

/** Minimum-area rectangle aligned to the hull, matching the iPhone's
 *  length measurement. The result is independent of camera roll. */
export function toolSize(points: number[][], photoToMm?: number[][]): [number, number] {
  const pts = points.map(([x, y]) => {
    if (!photoToMm) return [x, y];
    const [u, v, w] = photoToMm.map(([a, b, c]) => a * x + b * y + c);
    return [u / w, v / w];
  }).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const chain = (input: number[][]) => {
    const hull: number[][] = [];
    for (const p of input) {
      while (hull.length > 1) {
        const a = hull[hull.length - 2], b = hull[hull.length - 1];
        if ((b[0] - a[0]) * (p[1] - a[1]) > (b[1] - a[1]) * (p[0] - a[0])) break;
        hull.pop();
      }
      hull.push(p);
    }
    return hull.slice(0, -1);
  };
  const hull = chain(pts).concat(chain(pts.reverse()));
  let best = Infinity, length = 0, width = 0;
  hull.forEach((a, i) => {
    const b = hull[(i + 1) % hull.length], d = dist(a, b);
    if (!d) return;
    const c = (b[0] - a[0]) / d, s = (b[1] - a[1]) / d;
    let u0 = Infinity, v0 = Infinity, u1 = -Infinity, v1 = -Infinity;
    for (const [x, y] of hull) {
      const u = x * c + y * s, v = y * c - x * s;
      u0 = Math.min(u0, u); u1 = Math.max(u1, u); v0 = Math.min(v0, v); v1 = Math.max(v1, v);
    }
    const w = u1 - u0, h = v1 - v0;
    if (w * h < best) { best = w * h; length = Math.max(w, h); width = Math.min(w, h); }
  });
  return [length, width];
}

function project(p: number[], a: number[], b: number[]) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy || 1)));
  const q = [a[0] + dx * t, a[1] + dy * t];
  return { t, q, d: dist(p, q) };
}

/** Project each join onto the actual segment, including long, straight
 *  sides. Keep every untouched vertex. Sampling the stroke as an OPEN line
 *  avoids scoring against an imaginary chord joining its ends. */
export function spliceStroke(ring: number[][], stroke: number[][]): number[][] {
  if (stroke.length < 2 || pathLength(stroke) < 2) return ring;
  const first = stroke[0], last = stroke[stroke.length - 1];
  const loop = stroke.length >= 8 && dist(first, last) < 0.12 * pathLength(stroke);
  if (loop && (!ring.length || diagonal(stroke) > 0.5 * diagonal(ring))) {
    return dist(first, last) < 0.1 ? stroke.slice(0, -1) : stroke;
  }
  if (ring.length < 3) return ring;
  const n = ring.length;
  const join = (p: number[]) => {
    let best = { index: 0, q: ring[0], d: Infinity };
    ring.forEach((a, i) => {
      const { t, q, d } = project(p, a, ring[(i + 1) % n]);
      if (d < best.d) best = { index: (i + t) % n, q, d };
    });
    return best;
  };
  const start = join(first), end = join(last);
  if (dist(start.q, end.q) < 0.1 || Math.max(start.d, end.d) > Math.max(12, diagonal(ring) * 0.15)) return ring;
  const arc = (a: typeof start, b: typeof start) => {
    const path = [a.q];
    const stop = b.index > a.index ? b.index : b.index + n;
    for (let i = Math.floor(a.index) + 1; i < stop; i++) path.push(ring[i % n]);
    return [...path, b.q];
  };
  const score = (path: number[][]) => {
    // Sample evenly along the arc so a dense rounded corner doesn't outweigh a long flat side.
    const step = pathLength(path) / 40;
    let total = 0, at = 0, i = 1;
    for (let k = 0; k < 40; k++) {
      const target = step * (k + 0.5);
      while (i + 1 < path.length && at + dist(path[i - 1], path[i]) < target) {
        at += dist(path[i - 1], path[i]); i++;
      }
      const a = path[i - 1], b = path[i], f = (target - at) / (dist(a, b) || 1);
      const p = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
      let nearest = Infinity;
      for (let j = 1; j < stroke.length; j++) nearest = Math.min(nearest, project(p, stroke[j - 1], stroke[j]).d);
      total += nearest;
    }
    return total;
  };
  const forward = arc(start, end), back = arc(end, start);
  const next = score(forward) <= score(back) ? back.concat(stroke) : forward.concat([...stroke].reverse());
  return next.filter((p, i) => dist(p, next[(i + 1) % next.length]) > 1e-7);
}
