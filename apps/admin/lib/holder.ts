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
function densify(ring: number[][], step: number): number[][] {
  const out: number[][] = [];
  ring.forEach((a, i) => {
    const b = ring[(i + 1) % ring.length], n = Math.max(1, Math.ceil(dist(a, b) / step));
    for (let k = 0; k < n; k++) out.push([a[0] + ((b[0] - a[0]) * k) / n, a[1] + ((b[1] - a[1]) * k) / n]);
  });
  return out;
}
function nearestIndex(ring: number[][], p: number[]): number {
  let best = 0, bd = Infinity;
  ring.forEach((q, i) => { const d = dist(p, q); if (d < bd) { bd = d; best = i; } });
  return best;
}
function thin(p: number[][], min: number): number[][] {
  const out: number[][] = [];
  for (const q of p) if (!out.length || dist(out[out.length - 1], q) >= min) out.push(q);
  if (out.length > 3 && dist(out[0], out[out.length - 1]) < min) out.pop();
  return out;
}

/** A line drawn over the outline replaces the stretch of outline it runs along: the ring is cut at the points
 *  nearest the line's two ends, and of the two stretches between them the one LYING CLOSER to the line is the one
 *  replaced. A big closed loop (or any line when there is no outline) simply becomes the outline. Pixel units. */
export function spliceStroke(ring: number[][], stroke: number[][]): number[][] {
  if (stroke.length < 2) return ring;
  const len = pathLength(stroke);
  const loop = stroke.length >= 8 && dist(stroke[0], stroke[stroke.length - 1]) < 0.12 * len;
  if (ring.length < 3) return loop ? thin(stroke, 1) : ring;
  if (loop && diagonal(stroke) > 0.5 * diagonal(ring)) return thin(stroke, 1);
  const R = densify(ring, 2), n = R.length;
  const i = nearestIndex(R, stroke[0]), j = nearestIndex(R, stroke[stroke.length - 1]);
  const arc = (from: number, to: number) => { const out: number[][] = []; for (let k = from; ; k = (k + 1) % n) { out.push(R[k]); if (k === to) break; } return out; };
  const fwd = arc(i, j), back = arc(j, i);
  const S = densify(stroke.concat([stroke[stroke.length - 1]]).slice(0, -1), 4).concat([stroke[stroke.length - 1]]);
  const away = (a: number[][]) => { let s = 0, c = 0; for (let k = 0; k < a.length; k += Math.max(1, Math.floor(a.length / 60))) { let d = Infinity; for (const q of S) d = Math.min(d, dist(a[k], q)); s += d; c++; } return s / c; };
  const next = away(fwd) <= away(back) ? back.concat(stroke) : fwd.concat([...stroke].reverse());
  return thin(next, 1);
}
