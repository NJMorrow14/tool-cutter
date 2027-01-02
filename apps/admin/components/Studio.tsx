'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import css from './studio.module.css';
import HolderPreview from './HolderPreview';
import OutlineEditor from './OutlineEditor';
import { API_BASE_URL } from '../lib/api';
import type { LibraryTool } from '../lib/types';
import { BED_MM, GAP_MM, GRID_MM, arrange, defaultDepth, placedRing, ringPath, rotatedRing, shapePolygon, toolSize, type HolderKind, type Placement, type ShapeItem, type ShapeKind } from '../lib/holder';
import { buildHolder, downloadBlob, getToolset, holderOutlines, removeTool, updateTool, type HolderInfo, type HolderSpec } from '../lib/toolset';
import { printOutlines, printOutlinesWhenReady } from '../lib/print';

/** The whole product on one page (Nolan, 2026-12-10: "simplify everything. Make it easy to follow"):
 *  1. tools photographed in the app appear in the toolset, 2. tick the ones to hold, 3. download the STL —
 *  a flat toolboard or a Gridfinity bin. Drag a tool to move it, R turns it; nothing else is required. */

type Fit = 'snug' | 'normal' | 'loose';
const FIT_MM: Record<Fit, number> = { snug: 0.3, normal: 0.6, loose: 1.0 };
const STORE_KEY = 'tf.studio.v1';
/** Same as the app's ToolCaptureModel.minCameraHeightMm. */
const MIN_CAMERA_MM = 500;
/** Outline smoothing, mm of blur along the outline (server: holder.smooth_outline). */
const SMOOTH_MM = { off: 0, light: 1.5, medium: 2.5, strong: 4 } as const;
type Smooth = keyof typeof SMOOTH_MM;

interface Saved { kind: HolderKind; ids: string[]; placed: Record<string, Placement>; auto: boolean; size: { w: number; h: number }; units: { nx: number; ny: number }; fit: Fit; magnets: boolean; smooth: Smooth; shapes: ShapeItem[] }
const FRESH: Saved = { kind: 'board', ids: [], placed: {}, auto: true, size: { w: 100, h: 100 }, units: { nx: 1, ny: 1 }, fit: 'normal', magnets: false, smooth: 'medium', shapes: [] };

/** Anything that gets a pocket: a tool from the toolset, or a plain shape drawn onto the holder. */
interface Item { id: string; name: string; polygon_mm: number[][]; thickness_mm: number | null; stamp: string | number; shape?: ShapeItem; estimated?: boolean; closeMm?: number }

const mm = (v: number) => (Math.round(v * 10) / 10).toString();
const typing = (el: EventTarget | null) => el instanceof HTMLElement && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT');

export default function Studio() {
  const [tools, setTools] = useState<LibraryTool[] | null>(null);
  const [query, setQuery] = useState('');
  const [onlyOnHolder, setOnlyOnHolder] = useState(false);
  const latestRefresh = useRef(0);
  const [offline, setOffline] = useState(false);
  const [s, setS] = useState<Saved>(FRESH);
  const [loaded, setLoaded] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [editing, setEditing] = useState<string | null>(null);
  const [printMsg, setPrintMsg] = useState<string | null>(null);
  const [build, setBuild] = useState<{ stl: ArrayBuffer; info: HolderInfo; key: string } | null>(null);
  const [building, setBuilding] = useState(false);
  const [buildError, setBuildError] = useState<string | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const patch = useCallback((p: Partial<Saved>) => setS((cur) => ({ ...cur, ...p })), []);

  // ---- the toolset (polled, so a tool saved on the phone shows up by itself)
  const refresh = useCallback(async () => {
    const id = ++latestRefresh.current;
    try {
      const next = await getToolset(SMOOTH_MM[s.smooth] ?? 0);
      if (id === latestRefresh.current) { setTools(next); setOffline(false); }
    } catch { if (id === latestRefresh.current) setOffline(true); }
  }, [s.smooth]);
  useEffect(() => {
    if (!loaded) return;
    void refresh();
    const t = setInterval(() => { if (!document.hidden) void refresh(); }, 5000);
    return () => clearInterval(t);
  }, [refresh, loaded]);

  // ---- remember the holder between visits
  useEffect(() => {
    try { const raw = localStorage.getItem(STORE_KEY); if (raw) setS({ ...FRESH, ...(JSON.parse(raw) as Partial<Saved>) }); } catch { /* start fresh */ }
    setLoaded(true);
  }, []);
  useEffect(() => { if (loaded) { try { localStorage.setItem(STORE_KEY, JSON.stringify(s)); } catch { /* private mode */ } } }, [s, loaded]);

  const byId = useMemo(() => {
    const m = new Map<string, Item>();
    (tools ?? []).forEach((t) => m.set(t.id, { id: t.id, name: t.name, polygon_mm: t.polygon_mm, thickness_mm: t.thickness_mm, stamp: t.updated + "/" + t.bbox_mm.join("x"), estimated: t.scale?.method === 'assumed_distance' || !t.scale?.method, closeMm: t.scale?.method === 'lidar_plane' && (t.scale.distance_mm ?? 1e9) < MIN_CAMERA_MM ? t.scale.distance_mm : undefined }));
    s.shapes.forEach((sh) => m.set(sh.id, { id: sh.id, name: sh.name, polygon_mm: shapePolygon(sh), thickness_mm: null, stamp: `${sh.w}x${sh.h}`, shape: sh }));
    return m;
  }, [tools, s.shapes]);
  const onHolder = useMemo(() => s.ids.map((id) => byId.get(id)).filter((t): t is Item => !!t), [s.ids, byId]);

  // ---- automatic arrangement: rows of tools, holder sized around them, until the person moves something
  const autoKey = `${s.kind}|${onHolder.map((t) => `${t.id}:${s.placed[t.id]?.rot ?? 0}:${t.stamp}`).join(',')}`;
  useEffect(() => {
    if (!s.auto || !loaded || tools === null) return;
    const a = arrange(onHolder, s.placed, s.kind);
    patch({ placed: a.placed, size: s.kind === 'board' ? { w: a.width, h: a.height } : s.size, units: s.kind === 'gridfinity' ? { nx: a.nx, ny: a.ny } : s.units });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [s.auto, autoKey, loaded, tools === null]);

  const W = s.kind === 'gridfinity' ? s.units.nx * GRID_MM : s.size.w;
  const H = s.kind === 'gridfinity' ? s.units.ny * GRID_MM : s.size.h;
  const placement = (id: string): Placement => s.placed[id] ?? { x: GAP_MM, y: GAP_MM, rot: 0 };
  const depthOf = (t: Item) => placement(t.id).depth ?? defaultDepth(t.thickness_mm);

  const addShape = (kind: ShapeKind) => {
    const n = s.shapes.filter((x) => x.kind === kind).length + 1;
    const sh: ShapeItem = { id: `shape-${Date.now().toString(36)}`, kind, name: `${kind === 'rect' ? 'Rectangle' : 'Oval'} ${n}`, w: kind === 'rect' ? 60 : 50, h: 30 };
    patch({ shapes: [...s.shapes, sh], ids: [...s.ids, sh.id], placed: { ...s.placed, [sh.id]: { x: GAP_MM, y: GAP_MM, rot: 0, depth: 10 } } });
    setSelected(sh.id);
  };
  const setShape = (id: string, p: Partial<ShapeItem>) => patch({ shapes: s.shapes.map((x) => (x.id === id ? { ...x, ...p } : x)) });
  const toggle = (id: string) => {
    if (s.ids.includes(id)) { patch({ ids: s.ids.filter((x) => x !== id), shapes: s.shapes.filter((x) => x.id !== id) }); if (selected === id) setSelected(null); }
    else { patch({ ids: [...s.ids, id], placed: { ...s.placed, [id]: s.placed[id] ?? { x: GAP_MM, y: GAP_MM, rot: 0 } } }); setSelected(id); }
  };
  const setPlacement = (id: string, p: Partial<Placement>, manual = true) =>
    setS((cur) => ({ ...cur, auto: manual ? false : cur.auto, placed: { ...cur.placed, [id]: { ...(cur.placed[id] ?? { x: GAP_MM, y: GAP_MM, rot: 0 }), ...p } } }));
  /** Turn a tool about its own middle (the automatic layout re-packs by itself; by hand the centre stays put). */
  const rotate = (id: string, to: number) => {
    const t = byId.get(id); if (!t) return;
    const p = placement(id);
    const rot = ((to % 360) + 360) % 360;
    const a = rotatedRing(t.polygon_mm, p.rot), b = rotatedRing(t.polygon_mm, rot);
    setPlacement(id, { rot, x: p.x + (a.w - b.w) / 2, y: p.y + (a.h - b.h) / 2 }, false);
  };

  // ---- keyboard: R turns, arrows nudge, Delete takes the tool off the holder
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (editing || !selected || typing(e.target) || e.metaKey || e.ctrlKey) return;
      const p = s.placed[selected]; if (!p) return;
      const step = e.altKey ? 0.1 : e.shiftKey ? 10 : 1;
      if (e.key === 'r' || e.key === 'R') rotate(selected, p.rot + (e.shiftKey ? -90 : 90));
      else if (e.key === 'ArrowLeft') setPlacement(selected, { x: p.x - step });
      else if (e.key === 'ArrowRight') setPlacement(selected, { x: p.x + step });
      else if (e.key === 'ArrowUp') setPlacement(selected, { y: p.y - step });
      else if (e.key === 'ArrowDown') setPlacement(selected, { y: p.y + step });
      else if (e.key === 'Delete' || e.key === 'Backspace') toggle(selected);
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  // ---- drag on the canvas (mouse or finger)
  const drag = useRef<{ id: string; sx: number; sy: number; x0: number; y0: number; moved: boolean } | null>(null);
  const toMm = (e: React.PointerEvent) => {
    const m = svgRef.current?.getScreenCTM(); if (!m) return { x: 0, y: 0 };
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    return { x: p.x, y: p.y };
  };
  const onToolDown = (e: React.PointerEvent, id: string) => {
    e.stopPropagation();
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    setSelected(id);
    const q = toMm(e), p = placement(id);
    drag.current = { id, sx: q.x, sy: q.y, x0: p.x, y0: p.y, moved: false };
  };
  const onToolMove = (e: React.PointerEvent) => {
    const d = drag.current; if (!d) return;
    const q = toMm(e);
    if (!d.moved && Math.hypot(q.x - d.sx, q.y - d.sy) < 1) return;       // a click, not a drag
    d.moved = true;
    setPlacement(d.id, { x: d.x0 + q.x - d.sx, y: d.y0 + q.y - d.sy });
  };
  const onToolUp = () => { drag.current = null; };

  // ---- the STL: rebuilt a moment after anything changes; the same bytes are previewed and downloaded
  const holderName = onHolder.length === 1 ? `${onHolder[0].name} ${s.kind === 'gridfinity' ? 'gridfinity bin' : 'holder'}`
    : s.kind === 'gridfinity' ? 'Gridfinity bin' : 'Toolboard';
  const spec: HolderSpec | null = useMemo(() => {
    if (!onHolder.length) return null;
    const base: HolderSpec = {
      kind: s.kind, name: holderName, clearance_mm: FIT_MM[s.fit],
      items: onHolder.map((t) => ({ name: t.name, polygon_mm: placedRing(t.polygon_mm, placement(t.id)).map(([x, y]) => [Math.round(x * 100) / 100, Math.round(y * 100) / 100]), depth_mm: depthOf(t) })),
    };
    return s.kind === 'gridfinity' ? { ...base, units: [s.units.nx, s.units.ny], magnets: s.magnets } : { ...base, width_mm: s.size.w, height_mm: s.size.h };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [onHolder, s.kind, s.fit, s.placed, s.units, s.size, s.magnets, holderName]);
  const specKey = spec ? JSON.stringify(spec) : '';
  useEffect(() => {
    if (!spec) { setBuild(null); setBuildError(null); setBuilding(false); return; }
    const ctl = new AbortController();
    setBuilding(true);
    const timer = setTimeout(() => {
      buildHolder(spec, ctl.signal)
        .then((r) => { setBuild({ ...r, key: specKey }); setBuildError(null); setBuilding(false); })
        .catch((err) => { if (ctl.signal.aborted) return; setBuildError(err instanceof Error ? err.message : 'Could not build the holder'); setBuilding(false); });
    }, 300);
    return () => { clearTimeout(timer); ctl.abort(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [specKey]);
  const ready = !!build && build.key === specKey && !buildError;
  const download = () => { if (build && ready) downloadBlob(build.stl, `${holderName.replace(/[^A-Za-z0-9._-]+/g, '_')}.stl`); };

  /** The paper test: the holder at real size with every pocket exactly as it will be cut (smoothing and fit
   *  included). Lay the tools on the sheet before spending hours of filament. */
  const paperTest = () => {
    if (!spec) return;
    void printOutlinesWhenReady(holderOutlines(spec).then((i) => {
      const [w, h] = i.size_mm;
      const pockets = i.pockets.filter((p) => p.outline_mm && p.outline_mm.length >= 3);
      return [{
        name: `Paper test — ${holderName}`,
        polygon_mm: [[0, 0], [w, 0], [w, h], [0, h]],
        inner: pockets.map((p) => p.outline_mm!),
        labels: pockets.map((p) => { const xs = p.outline_mm!.map((q) => q[0]), ys = p.outline_mm!.map((q) => q[1]); return { text: p.name, x: (Math.min(...xs) + Math.max(...xs)) / 2, y: (Math.min(...ys) + Math.max(...ys)) / 2 }; }),
        note: 'grey = pocket as printed; dashed = holder edge',
      }];
    })).then((ok) => setPrintMsg(ok ? null : 'Could not open the paper test — allow pop-ups for this site and try again.'));
  };

  const info = ready ? build!.info : null;
  const notes: string[] = [];
  if (info) {
    info.overlaps.forEach(([a, b]) => notes.push(`${a} and ${b} overlap — drag them apart.`));
    info.pockets.filter((p) => p.clipped).forEach((p) => notes.push(`${p.name} reaches the edge of the holder — move it in or make the holder bigger.`));
    if (Math.max(info.size_mm[0], info.size_mm[1]) > BED_MM) notes.push(`This is ${mm(Math.max(info.size_mm[0], info.size_mm[1]))} mm long — check it fits your printer's bed.`);
  }
  onHolder.filter((t) => !t.shape && !t.thickness_mm && placement(t.id).depth === undefined).forEach((t) => notes.push(`${t.name} has no thickness, so its pocket is 10 mm deep — type the thickness in the toolset.`));
  onHolder.filter((t) => t.closeMm).forEach((t) => notes.push(`${t.name} was photographed from ${Math.round((t.closeMm ?? 0) / 10)} cm. The app now asks for ${MIN_CAMERA_MM / 10} cm or more, because closer photos make tall tools look bigger — retake it if the pocket does not fit.`));
  onHolder.filter((t) => t.estimated).forEach((t) => notes.push(`${t.name} has an estimated size. Open Edit outline and enter the measured length, or print a paper test.`));

  const sel = selected ? byId.get(selected) : undefined;
  const pad = 6;
  const listed = (tools ?? []).filter((t) => (!onlyOnHolder || s.ids.includes(t.id)) &&
    t.name.toLocaleLowerCase().includes(query.trim().toLocaleLowerCase()));
  const positionInput = (id: string, axis: 'x' | 'y') => {
    const current = mm(placement(id)[axis]);
    return <label>{axis.toUpperCase()}
      <input key={id + current} type="number" step="0.1" defaultValue={current} aria-label={axis.toUpperCase() + ' position in mm'}
        onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur(); }}
        onBlur={(e) => {
          const v = e.currentTarget.valueAsNumber;
          if (!Number.isFinite(v)) e.currentTarget.value = current;
          else if (v !== Number(current)) setPlacement(id, { [axis]: v });
        }} /> mm
    </label>;
  };

  return (
    <main className={css.page}>
      <header className={css.head}>
        <h1>Make a tool holder</h1>
        <ol className={css.steps}>
          <li><b>1</b> Photograph each tool in the app</li>
          <li><b>2</b> Pick the tools to hold</li>
          <li><b>3</b> Download the STL and print</li>
        </ol>
      </header>

      <div className={css.cols}>
        <section className={css.panel + ' ' + css.library} aria-label="Your toolset">
          <div className={css.panelHead}><h2>Your toolset</h2><span className={css.muted}>{tools ? `${tools.length} tool${tools.length === 1 ? '' : 's'}` : ''}</span></div>
          {offline && <p className={css.warn} role="alert">Can’t reach the server at {API_BASE_URL}. Start it, and this page picks up by itself.</p>}
          {tools === null && !offline && <p className={css.muted}>Loading…</p>}
          {tools?.length === 0 && (
            <div className={css.empty}>
              <strong>No tools yet</strong>
              <p>Open the ToolCutter app on your iPhone, tap <b>Add a tool</b>, and take a photo from straight above. Fix the outline with your finger, name it, and it appears here.</p>
            </div>
          )}
          {!!tools?.length && <div className={css.search}>
            <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search tools" aria-label="Search tools" />
            <button type="button" aria-pressed={onlyOnHolder} onClick={() => setOnlyOnHolder(!onlyOnHolder)}>On holder</button>
          </div>}
          {!!tools?.length && !listed.length && <div className={css.empty}>
            <p>No matching tools</p>
            <button type="button" className={css.editLink} onClick={() => { setQuery(''); setOnlyOnHolder(false); }}>Show all tools</button>
          </div>}
          <ul className={css.tools}>
            {listed.map((t) => (
              <ToolCard key={t.id} tool={t} on={s.ids.includes(t.id)} onToggle={() => toggle(t.id)} onChanged={refresh} onEdit={() => setEditing(t.id)}
                onDeleted={() => { patch({ ids: s.ids.filter((x) => x !== t.id) }); if (selected === t.id) setSelected(null); void refresh(); }} />
            ))}
          </ul>
        </section>

        <section className={css.panel} aria-label="Holder">
          <div className={css.panelHead}>
            <h2>Holder</h2>
            <div className={css.seg} role="group" aria-label="Holder type">
              <button type="button" aria-pressed={s.kind === 'board'} onClick={() => patch({ kind: 'board', auto: true })}>Toolboard</button>
              <button type="button" aria-pressed={s.kind === 'gridfinity'} onClick={() => patch({ kind: 'gridfinity', auto: true })}>Gridfinity bin</button>
            </div>
          </div>

          <div className={css.shapeBar}>
            <span className={css.muted}>Add a plain pocket:</span>
            <button type="button" onClick={() => addShape('rect')}>▭ Rectangle</button>
            <button type="button" onClick={() => addShape('oval')}>⬭ Oval</button>
          </div>

          {!onHolder.length ? (
            <div className={css.empty}><strong>Nothing on the holder yet</strong><p>Press <b>Add</b> on a tool in your toolset — it gets a pocket in its own shape — or add a rectangle or oval above.</p></div>
          ) : (
            <>
              <div className={css.stage}>
                <svg ref={svgRef} className={css.canvas} style={{ aspectRatio: `${W + 2 * pad} / ${H + 2 * pad}` }} viewBox={`${-pad} ${-pad} ${W + 2 * pad} ${H + 2 * pad}`} data-testid="holder-canvas"
                  onPointerDown={() => setSelected(null)}>
                  <rect x={s.kind === 'gridfinity' ? 0.25 : 0} y={s.kind === 'gridfinity' ? 0.25 : 0} width={W - (s.kind === 'gridfinity' ? 0.5 : 0)} height={H - (s.kind === 'gridfinity' ? 0.5 : 0)} rx={4} className={css.holder} />
                  {s.kind === 'gridfinity' && Array.from({ length: s.units.nx - 1 }, (_, i) => <line key={`v${i}`} x1={(i + 1) * GRID_MM} y1={0} x2={(i + 1) * GRID_MM} y2={H} className={css.grid} />)}
                  {s.kind === 'gridfinity' && Array.from({ length: s.units.ny - 1 }, (_, i) => <line key={`h${i}`} x1={0} y1={(i + 1) * GRID_MM} x2={W} y2={(i + 1) * GRID_MM} className={css.grid} />)}
                  {onHolder.map((t) => {
                    const p = placement(t.id), r = rotatedRing(t.polygon_mm, p.rot);
                    return (
                      <g key={t.id} transform={`translate(${p.x} ${p.y})`} className={`${css.tool} ${t.shape ? css.toolShape : ''} ${selected === t.id ? css.toolSel : ''}`} data-tool={t.id}
                        onPointerDown={(e) => onToolDown(e, t.id)} onPointerMove={onToolMove} onPointerUp={onToolUp} onPointerCancel={onToolUp}>
                        <path d={ringPath(r.ring)} />
                        <text x={r.w / 2} y={r.h / 2} fontSize={Math.max(3, Math.min(7, r.w / 10))}>{t.name}</text>
                      </g>
                    );
                  })}
                </svg>
                <div className={css.preview}>
                  <HolderPreview stl={ready ? build!.stl : build?.stl ?? null} />
                  {(building || buildError) && <span className={css.previewNote}>{buildError ? 'Fix the note below' : 'Updating…'}</span>}
                </div>
              </div>
              <p className={css.hint}>Drag to move · <kbd>R</kbd> rotates · arrows move 1 mm · Alt + arrow moves 0.1 mm · drag the 3D view to rotate</p>

              {sel && s.ids.includes(sel.id) && (
                <div className={css.selected} data-testid="selected-tool">
                  {sel.shape ? (
                    <>
                      <input className={css.shapeName} value={sel.shape.name} aria-label="Shape name" maxLength={40} onChange={(e) => setShape(sel.id, { name: e.target.value })} />
                      <label>Size
                        <input type="number" min={2} max={900} value={sel.shape.w} aria-label="Shape width in mm" onChange={(e) => setShape(sel.id, { w: Math.min(900, Math.max(2, parseFloat(e.target.value) || 2)) })} /> ×
                        <input type="number" min={2} max={900} value={sel.shape.h} aria-label="Shape height in mm" onChange={(e) => setShape(sel.id, { h: Math.min(900, Math.max(2, parseFloat(e.target.value) || 2)) })} /> mm
                      </label>
                    </>
                  ) : <>
                    <strong>{sel.name}</strong>
                    <button type="button" onClick={() => setEditing(sel.id)}>Edit outline</button>
                  </>}
                  {positionInput(sel.id, 'x')}
                  {positionInput(sel.id, 'y')}
                  <label>Pocket depth
                    <input type="number" min={1} max={200} step={1} value={placement(sel.id).depth ?? ''} placeholder={String(defaultDepth(sel.thickness_mm))}
                      onChange={(e) => { const v = parseFloat(e.target.value); setPlacement(sel.id, { depth: Number.isFinite(v) && v > 0 ? v : undefined }, false); }} /> mm
                  </label>
                  <button type="button" onClick={() => rotate(sel.id, placement(sel.id).rot + 90)}>⟳ Turn 90°</button>
                  <label>Angle
                    <input type="number" step={5} value={Math.round(placement(sel.id).rot)} onChange={(e) => rotate(sel.id, parseFloat(e.target.value) || 0)} /> °
                  </label>
                  <button type="button" onClick={() => printOutlines([{ name: sel.name, polygon_mm: sel.polygon_mm, thickness_mm: sel.thickness_mm }])} title="Print the outline at real size and lay the tool on it">Print outline 1:1</button>
                  <button type="button" onClick={() => toggle(sel.id)}>{sel.shape ? 'Delete' : 'Take off'}</button>
                </div>
              )}

              <div className={css.options}>
                {s.kind === 'board' ? (
                  <label>Size
                    <input type="number" min={20} max={1000} value={Math.round(s.size.w)} aria-label="Board width in mm" onChange={(e) => patch({ auto: false, size: { ...s.size, w: Math.max(20, parseFloat(e.target.value) || 20) } })} /> ×
                    <input type="number" min={20} max={1000} value={Math.round(s.size.h)} aria-label="Board height in mm" onChange={(e) => patch({ auto: false, size: { ...s.size, h: Math.max(20, parseFloat(e.target.value) || 20) } })} /> mm
                  </label>
                ) : (
                  <label>Grid
                    <input type="number" min={1} max={12} value={s.units.nx} aria-label="Columns" onChange={(e) => patch({ auto: false, units: { ...s.units, nx: Math.min(12, Math.max(1, parseInt(e.target.value, 10) || 1)) } })} /> ×
                    <input type="number" min={1} max={12} value={s.units.ny} aria-label="Rows" onChange={(e) => patch({ auto: false, units: { ...s.units, ny: Math.min(12, Math.max(1, parseInt(e.target.value, 10) || 1)) } })} /> cells
                  </label>
                )}
                <label>Fit
                  <select value={s.fit} onChange={(e) => patch({ fit: e.target.value as Fit })}>
                    <option value="snug">Snug (+0.3 mm)</option>
                    <option value="normal">Normal (+0.6 mm)</option>
                    <option value="loose">Loose (+1 mm)</option>
                  </select>
                </label>
                <label>Outline
                  <select value={s.smooth} aria-label="Outline smoothing" onChange={(e) => patch({ smooth: e.target.value as Smooth })}>
                    <option value="off">As traced</option>
                    <option value="light">Lightly smoothed</option>
                    <option value="medium">Smooth</option>
                    <option value="strong">Very smooth</option>
                  </select>
                </label>
                {s.kind === 'gridfinity' && <label className={css.check}><input type="checkbox" checked={s.magnets} onChange={(e) => patch({ magnets: e.target.checked })} /> Magnet holes</label>}
                <button type="button" onClick={() => patch({ auto: true })} disabled={s.auto} title="Lay the tools out in rows and size the holder around them">{s.auto ? 'Arranged automatically' : 'Auto arrange'}</button>
              </div>

              {notes.length > 0 && <ul className={css.notes}>{notes.map((n) => <li key={n}>{n}</li>)}</ul>}
              {buildError && <p className={css.warn} role="alert">{buildError}</p>}

              <div className={css.finish}>
                <div className={css.summary} data-testid="summary">
                  {info ? (
                    <>
                      <strong>{info.units ? `Gridfinity ${info.units[0]} × ${info.units[1]}, ${info.units[2]} units tall` : 'Toolboard'}</strong>
                      <span>{mm(info.size_mm[0])} × {mm(info.size_mm[1])} × {mm(info.size_mm[2])} mm · {info.pockets.length} pocket{info.pockets.length === 1 ? '' : 's'}</span>
                    </>
                  ) : <span>{buildError ? '' : 'Building…'}</span>}
                </div>
                <div className={css.finish}>
                  {printMsg && <span className={css.muted} role="status">{printMsg}</span>}
                  <button type="button" className={css.secondary} disabled={!ready} onClick={paperTest} title="Print the pockets at real size on paper and lay your tools on it, before printing in plastic">Print paper test</button>
                  <button type="button" className={css.primary} disabled={!ready} onClick={download}>Download STL</button>
                </div>
              </div>
            </>
          )}
        </section>
      </div>
      {editing && <OutlineEditor toolId={editing} onClose={() => setEditing(null)} onSaved={() => void refresh()} />}
    </main>
  );
}

function ToolCard({ tool, on, onToggle, onChanged, onDeleted, onEdit }: { tool: LibraryTool; on: boolean; onToggle: () => void; onChanged: () => void; onDeleted: () => void; onEdit: () => void }) {
  const [name, setName] = useState(tool.name);
  const [length, width] = useMemo(() => tool.tool_size_mm ?? toolSize(tool.polygon_mm), [tool.tool_size_mm, tool.polygon_mm]);
  const estimated = !tool.scale?.method || tool.scale.method === 'assumed_distance';
  const [thick, setThick] = useState(tool.thickness_mm?.toString() ?? '');
  const [confirm, setConfirm] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { setName(tool.name); setThick(tool.thickness_mm?.toString() ?? ''); }, [tool.name, tool.thickness_mm]);

  const save = async (p: { name?: string; thickness_mm?: number | null }) => {
    try { await updateTool(tool.id, p); setErr(null); onChanged(); } catch (e) { setErr(e instanceof Error ? e.message : 'Could not save'); }
  };
  const saveName = () => { const n = name.trim(); if (!n) { setName(tool.name); return; } if (n !== tool.name) void save({ name: n }); };
  const saveThick = () => {
    const v = thick.trim() === '' ? null : parseFloat(thick.replace(',', '.'));
    if (v !== null && !(v > 0 && v <= 300)) { setThick(tool.thickness_mm?.toString() ?? ''); return; }
    if (v !== tool.thickness_mm) void save({ thickness_mm: v });
  };
  const blurOnEnter = (e: React.KeyboardEvent<HTMLInputElement>) => { if (e.key === 'Enter') e.currentTarget.blur(); };

  return (
    <li className={`${css.card} ${on ? css.cardOn : ''}`} data-tool-card={tool.id}>
      <button type="button" className={css.thumbnail} aria-label={'Inspect ' + tool.name} onClick={onEdit}>
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={`${API_BASE_URL}${tool.thumb_url}`} alt="" loading="lazy" />
      </button>
      <div className={css.cardBody}>
        <input className={css.name} value={name} aria-label="Tool name" onChange={(e) => setName(e.target.value)} onBlur={saveName} onKeyDown={blurOnEnter} maxLength={80} />
        <span className={css.muted} title="Length and width of the traced tool, before pocket clearance">{mm(length)} × {mm(width)} mm</span>
        {estimated && <button type="button" className={css.scaleWarning} onClick={onEdit}>Check size</button>}
        <label className={css.thick}>Thickness
          <input value={thick} inputMode="decimal" placeholder="?" aria-label="Thickness in mm" className={thick.trim() === '' ? css.missing : ''} onChange={(e) => setThick(e.target.value)} onBlur={saveThick} onKeyDown={blurOnEnter} /> mm
        </label>
        {err && <span className={css.warn}>{err}</span>}
      </div>
      <div className={css.cardActions}>
        <button type="button" className={on ? css.onBtn : css.addBtn} aria-pressed={on} onClick={onToggle}>{on ? '✓ On holder' : 'Add'}</button>
        {confirm ? (
          <span className={css.confirm}>
            <button type="button" className={css.danger} onClick={async () => { try { await removeTool(tool.id); onDeleted(); } catch (e) { setErr(e instanceof Error ? e.message : 'Could not delete'); setConfirm(false); } }}>Delete</button>
            <button type="button" onClick={() => setConfirm(false)}>Keep</button>
          </span>
        ) : (
          <span className={css.cardLinks}>
            <button type="button" className={css.editLink} onClick={onEdit} aria-label={`Edit outline of ${tool.name}`}>Edit outline</button>
            <button type="button" className={css.quiet} onClick={() => setConfirm(true)} aria-label={`Delete ${tool.name}`}>Delete…</button>
          </span>
        )}
      </div>
    </li>
  );
}
