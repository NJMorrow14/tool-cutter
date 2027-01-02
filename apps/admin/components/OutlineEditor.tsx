'use client';

import { useEffect, useMemo, useRef, useState } from 'react';
import css from './studio.module.css';
import { API_BASE_URL } from '../lib/api';
import { pickToolOutline, ringPath, spliceStroke, toolSize } from '../lib/holder';
import { getOutline, refineStroke, saveOutline, segmentTool, warmOutlineModel, type ToolOutline } from '../lib/toolset';

const hints = {
  Trace: 'Click another tool to select it. Drag from edge to edge to trace.',
  'Pick tool': 'Click the middle of the tool you want to outline.',
  Include: 'Tap a missing part of the tool. Add more points if needed.',
  Exclude: 'Tap a part to leave outside the outline.',
  Box: 'Drag a box around the whole tool for a new automatic outline.',
  Pan: 'Drag to move the photo. Scroll or pinch to zoom.',
};
type Mode = keyof typeof hints;
type View = { x: number; y: number; w: number; h: number };
type Edit = { ring: number[][]; points: number[][]; box: number[] | null; subject: number };
const initial = (ring: number[][], subject = 0): Edit => ({ ring, points: [], box: null, subject });
const bounds = (pts: number[][]) => {
  let x = Infinity, y = Infinity, right = -Infinity, bottom = -Infinity;
  for (const [u, v] of pts) { x = Math.min(x, u); y = Math.min(y, v); right = Math.max(right, u); bottom = Math.max(bottom, v); }
  const pad = Math.max(10, Math.max(right - x, bottom - y) * 0.09);
  return { x: x - pad, y: y - pad, w: right - x + 2 * pad, h: bottom - y + 2 * pad };
};
const center = (v: View) => [v.x + v.w / 2, v.y + v.h / 2];
function zoom(v: View, factor: number, point: number[], photo: number[]): View {
  const width = Math.min(photo[0] * 1.6, Math.max(photo[0] / 40, v.w * factor));
  const k = width / v.w;
  return { x: point[0] - (point[0] - v.x) * k, y: point[1] - (point[1] - v.y) * k, w: width, h: v.h * k };
}
type Gesture = { id: number; mode: Mode; start: number[]; view: View; pts: number[][]; scale: number; moved: boolean };
type Pinch = { view: View; point: number[]; midpoint: number[]; distance: number; scale: number };
const pair = (a: number[], b: number[]) => ({
  midpoint: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], distance: Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1])),
});

export default function OutlineEditor({ toolId, onClose, onSaved }: { toolId: string; onClose: () => void; onSaved: () => void }) {
  const [data, setData] = useState<ToolOutline | null>(null);
  const [history, setHistory] = useState<Edit[]>([initial([])]);
  const [index, setIndex] = useState(0);
  const { ring, points, box, subject } = history[index];
  const nextSubject = useRef(0);
  const [mode, setMode] = useState<Mode>('Trace');
  const [snap, setSnap] = useState(true);
  const [visible, setVisible] = useState(true);
  const [view, setView] = useState<View>({ x: 0, y: 0, w: 100, h: 100 });
  const [stroke, setStroke] = useState<number[][]>([]);
  const [rubber, setRubber] = useState<number[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  // An entered measurement belongs to one tool. Undo restores it with that selection.
  const [lengths, setLengths] = useState<Record<number, string>>({});
  const length = lengths[subject] ?? '';
  const [discard, setDiscard] = useState(false);
  const svgRef = useRef<SVGSVGElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const space = useRef(false);
  const gesture = useRef<Gesture | null>(null);
  const pointers = useRef(new Map<number, number[]>());
  const pinch = useRef<Pinch | null>(null);

  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    let live = true;
    getOutline(toolId).then((d) => {
      if (!live) return;
      setData(d); setHistory([initial(d.outline_px)]); setView(bounds(d.outline_px));
      if (d.smart) warmOutlineModel(toolId);
    }).catch((e) => { if (live) setMsg(e.message || 'Could not open the outline'); });
    return () => { live = false; el.close(); };
  }, [toolId]);

  const [long, short] = useMemo(() => toolSize(ring, data?.photo_to_mm), [ring, data]);
  const measured = length.trim() ? Number(length.trim().replace(',', '.')) : undefined;
  const invalid = measured !== undefined && !(measured > 0 && measured <= 10000);
  const ratio = !invalid && measured && long ? measured / long : 1;
  const changed = !!data && data.outline_px !== ring;
  const dirty = changed || measured !== undefined;
  const close = () => { if (!busy) { if (dirty) setDiscard(true); else onClose(); } };
  const commit = (edit: Edit) => {
    const undo = history.slice(Math.max(0, index - 29), index + 1);
    setHistory([...undo, edit]); setIndex(undo.length); setVisible(true); setMsg(null);
  };
  const move = (by: number) => {
    if (busy || gesture.current || index + by < 0 || index + by >= history.length) return;
    const next = history[index + by];
    if (next.subject !== subject || mode === 'Pick tool') {
      setView(bounds(next.ring)); setMode('Trace');
    }
    setIndex(index + by); setVisible(true); setMsg(null);
  };
  const fit = () => { if (ring.length) setView(bounds(ring)); };
  const fullPhoto = () => { if (data) setView({ x: 0, y: 0, w: data.photo_size[0], h: data.photo_size[1] }); };
  const selectMode = (m: Mode) => {
    if (m === 'Pick tool') fullPhoto();
    else if (mode === 'Pick tool') fit();
    setMode(m); setMsg(null); setVisible(true);
  };
  const zoomBy = (factor: number) => { if (data) setView(zoom(view, factor, center(view), data.photo_size)); };
  const photoPoint = (x: number, y: number) => {
    const matrix = svgRef.current?.getScreenCTM();
    if (!matrix) return [0, 0];
    const p = new DOMPoint(x, y).matrixTransform(matrix.inverse());
    return [p.x, p.y];
  };
  const clearGesture = () => { gesture.current = null; setStroke([]); setRubber(null); };
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || busy || discard) return;
      if (e.code === 'Space' && !(e.target instanceof HTMLButtonElement)) { space.current = true; e.preventDefault(); }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); move(e.shiftKey ? 1 : -1); }
    };
    const up = () => { space.current = false; };
    const onUp = (e: KeyboardEvent) => { if (e.code === 'Space') up(); };
    window.addEventListener('keydown', down); window.addEventListener('keyup', onUp); window.addEventListener('blur', up);
    return () => { window.removeEventListener('keydown', down); window.removeEventListener('keyup', onUp); window.removeEventListener('blur', up); };
  });
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg || !data) return;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      if (gesture.current || pinch.current) return;
      const point = photoPoint(e.clientX, e.clientY);
      setView((v) => zoom(v, Math.exp(e.deltaY * (e.deltaMode ? 0.04 : 0.0016)), point, data.photo_size));
    };
    svg.addEventListener('wheel', wheel, { passive: false });
    return () => svg.removeEventListener('wheel', wheel);
  }, [data]);

  const onDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!data || busy || discard || e.button > 1 || pointers.current.size >= 2) return;
    e.currentTarget.focus({ preventScroll: true });
    e.currentTarget.setPointerCapture(e.pointerId);
    const start = [e.clientX, e.clientY], scale = e.currentTarget.getScreenCTM()?.a || 1;
    pointers.current.set(e.pointerId, start);
    if (pointers.current.size === 2) {
      clearGesture();
      const [a, b] = Array.from(pointers.current.values()), info = pair(a, b);
      pinch.current = { ...info, view, scale, point: photoPoint(info.midpoint[0], info.midpoint[1]) };
      return;
    }
    const action = space.current || e.button === 1 || !visible ? 'Pan' : e.shiftKey ? 'Box' : e.altKey ? 'Exclude' : mode;
    const p = photoPoint(e.clientX, e.clientY);
    if (action !== 'Pan' && p.some((v, i) => v < 0 || v > data.photo_size[i])) return;
    gesture.current = { mode: action, id: e.pointerId, start, view, pts: [p], scale, moved: false };
    setMsg(null);
  };
  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!data || !pointers.current.has(e.pointerId)) return;
    pointers.current.set(e.pointerId, [e.clientX, e.clientY]);
    const pin = pinch.current;
    if (pin && pointers.current.size === 2) {
      const [a, b] = Array.from(pointers.current.values()), { midpoint, distance } = pair(a, b);
      const v = zoom(pin.view, pin.distance / distance, pin.point, data.photo_size);
      const s = v.w / pin.view.w / pin.scale;
      setView({ ...v, x: v.x - (midpoint[0] - pin.midpoint[0]) * s, y: v.y - (midpoint[1] - pin.midpoint[1]) * s });
      return;
    }
    const g = gesture.current;
    if (!g || g.id !== e.pointerId) return;
    if (Math.hypot(e.clientX - g.start[0], e.clientY - g.start[1]) >= 5) g.moved = true;
    if (g.mode === 'Pan') {
      setView({ ...g.view, x: g.view.x - (e.clientX - g.start[0]) / g.scale, y: g.view.y - (e.clientY - g.start[1]) / g.scale });
    } else if (g.mode === 'Trace' || g.mode === 'Box') {
      const p = photoPoint(e.clientX, e.clientY).map((v, i) => Math.max(0, Math.min(data.photo_size[i], v)));
      if (g.mode === 'Box') setRubber([...g.pts[0], ...p]);
      else {
        const last = g.pts[g.pts.length - 1];
        if (Math.hypot(last[0] - p[0], last[1] - p[1]) * g.scale < 0.6) return;
        g.pts.push(p); setStroke([...g.pts]);
      }
    }
  };
  const release = (id: number) => {
    pointers.current.delete(id); pinch.current = null; clearGesture();
  };
  const onUp = async (e: React.PointerEvent<SVGSVGElement>) => {
    const g = gesture.current;
    if (!pointers.current.has(e.pointerId)) return;
    release(e.pointerId);
    if (!g || g.id !== e.pointerId || g.mode === 'Pan' || !data) return;
    const end = photoPoint(e.clientX, e.clientY).map((v, i) => Math.max(0, Math.min(data.photo_size[i], v)));
    const click = !g.moved && Math.hypot(e.clientX - g.start[0], e.clientY - g.start[1]) < 5;
    if (g.mode !== 'Trace' || click) {
      if (!data.smart) { setMsg('Drag along the edge to trace it by hand.'); return; }
      if (g.mode === 'Box' && click) { setMsg(hints.Box); return; }
      if (g.mode !== 'Box' && !click) { setMsg(hints[g.mode]); return; }
      const pick = g.mode === 'Pick tool' || g.mode === 'Trace';
      const pts = g.mode === 'Box' ? [] : pick ? [[...g.pts[0], 1]]
        : [...points.slice(-39), [...g.pts[0], g.mode === 'Exclude' ? 0 : 1]];
      // Only Include and Exclude keep the old object as an anchor.
      const b = bounds([...ring, ...pts]);
      const bx = pick ? null : g.mode === 'Box' ? [...g.pts[0], ...end] : box ?? [
        Math.max(0, b.x), Math.max(0, b.y), Math.min(data.photo_size[0], b.x + b.w), Math.min(data.photo_size[1], b.y + b.h),
      ];
      setBusy(true); setMsg('Finding the outline…');
      try {
        const next = pick
          ? await pickToolOutline(g.pts[0], data.photo_size, (region) => segmentTool(toolId, pts, region))
          : await segmentTool(toolId, pts, bx);
        if (!next) {
          setMsg('No clear tool at that point. Try its center or drag a box around it.');
          return;
        }
        const switching = pick || g.mode === 'Box';
        commit({ ring: next, points: pts, box: bx, subject: switching ? ++nextSubject.current : subject });
        if (switching) {
          setView(bounds(next)); setMode('Trace');
          setMsg('Check the new outline and size. Use Include to add a missing part or Undo to go back.');
        }
      } catch (err) { setMsg(err instanceof Error ? err.message : 'Could not outline that part.'); }
      finally { setBusy(false); }
      return;
    }
    g.pts.push(end);
    const next = spliceStroke(ring, g.pts);
    if (next === ring || next.length < 3) { setMsg('Start and finish on the outline, or draw a loop around the whole tool.'); return; }
    commit(initial(next, subject));
    if (!snap || !data.smart) return;
    setBusy(true); setMsg('Checking the edge against the photo…');
    try {
      const res = await refineStroke(toolId, next, g.pts);
      if (res.method === 'model') {
        setHistory((h) => [...h.slice(0, -1), initial(res.outline_px, subject)]);
        setMsg('Snapped to the photo edge.');
      } else setMsg('Kept your line. No clear edge nearby.');
    } catch { setMsg('Edge check unavailable. Kept your line.'); }
    finally { setBusy(false); }
  };

  const save = async () => {
    if (busy || invalid || !dirty) return;
    setBusy(true); setMsg('Saving…');
    try { await saveOutline(toolId, changed ? ring : undefined, measured); onSaved(); onClose(); }
    catch (err) { setMsg(err instanceof Error ? err.message : 'Could not save.'); setBusy(false); }
  };

  return (
    <dialog ref={dialog} className={css.editor} aria-label="Edit outline"
      onCancel={(e) => { e.preventDefault(); if (discard) setDiscard(false); else close(); }}>
      <div className={css.editorHead}>
        <strong>{data?.name ?? 'Edit outline'}</strong>
        {data?.photo_to_mm && <>
          <span className={css.measure}>{(long * ratio).toFixed(1)} × {(short * ratio).toFixed(1)} mm</span>
          <label className={css.length}>Measured length
            <input type="text" inputMode="decimal" placeholder={long.toFixed(1)} aria-invalid={invalid}
              value={length} disabled={busy} onChange={(e) => setLengths({ ...lengths, [subject]: e.target.value })}
              title="Optional. Enter the long side of a snug rectangle around this tool to calibrate the photo." /> mm
          </label>
        </>}
        <button type="button" onClick={close} disabled={busy} aria-label="Close outline editor">✕</button>
      </div>
      <div className={css.editorTools}>
        <div className={css.seg} role="group" aria-label="Editing mode">
          {(Object.keys(hints) as Mode[]).filter((m) => data?.smart || m === 'Trace' || m === 'Pan').map((m) =>
            <button key={m} type="button" aria-pressed={mode === m} disabled={busy} title={hints[m]}
              onClick={() => selectMode(m)}>{m}</button>)}
        </div>
        {data?.smart && <label className={css.check}><input type="checkbox" checked={snap} onChange={(e) => setSnap(e.target.checked)} /> Snap to edge</label>}
        <div className={css.zoomControls}>
          <button type="button" onClick={() => zoomBy(1.4)} aria-label="Zoom out">−</button>
          <button type="button" onClick={() => zoomBy(1 / 1.4)} aria-label="Zoom in">+</button>
          <button type="button" onClick={fit}>Fit tool</button>
          <button type="button" onClick={fullPhoto}>Full photo</button>
          <button type="button" aria-pressed={!visible} onClick={() => setVisible(!visible)}>{visible ? 'Hide outline' : 'Show outline'}</button>
        </div>
      </div>
      <div className={css.editorStage}>
        {data && (
          <svg ref={svgRef} tabIndex={0} aria-label="Tool photo" className={css.editorCanvas} data-testid="outline-editor"
            style={{ cursor: busy ? 'progress' : !visible || mode === 'Pan' ? 'grab' : 'crosshair' }}
            viewBox={`${view.x} ${view.y} ${view.w} ${view.h}`}
            onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={(e) => release(e.pointerId)}>
            <image href={API_BASE_URL + data.photo_url} x={0} y={0} width={data.photo_size[0]} height={data.photo_size[1]}
              onError={() => setMsg('The photo could not be loaded. Close and reopen this tool.')} />
            {visible && <path d={ringPath(ring)} className={css.editorRing} data-points={ring.length} />}
            {visible && <path d={ringPath(ring)} className={css.editorDashes} aria-hidden="true" />}
            {stroke.length > 1 && <polyline points={stroke.map((p) => p.join(',')).join(' ')} className={css.editorStroke} />}
            {rubber && <rect x={Math.min(rubber[0], rubber[2])} y={Math.min(rubber[1], rubber[3])} width={Math.abs(rubber[2] - rubber[0])} height={Math.abs(rubber[3] - rubber[1])} className={css.editorStroke} />}
            {visible && points.map((p, i) => <circle key={i} cx={p[0]} cy={p[1]} r={Math.max(view.w, view.h) / 160} className={p[2] ? css.clickYes : css.clickNo} />)}
          </svg>
        )}
        {data && (data.estimated || (data.scale_method === 'assumed_distance' && !measured)) &&
          <div className={css.estimate}>{data.estimated ? 'Estimated photo alignment · check the edges' : 'Estimated size · enter a measured length'}</div>}
      </div>
      <div className={css.editorFoot}>
        {discard ? <>
          <span>Discard unsaved changes?</span>
          <button type="button" onClick={() => setDiscard(false)}>Keep editing</button>
          <button type="button" onClick={onClose}>Discard changes</button>
        </> : <>
          <span role="status">{invalid ? 'Enter a length over 0 and up to 10,000 mm.' : msg || (!data ? 'Opening photo…' :
            !visible ? 'Photo only. Show the outline to edit.' : !data.smart && mode === 'Trace' ?
              'Drag from edge to edge to trace by hand.' : hints[mode])}</span>
          <button type="button" onClick={() => move(-1)} disabled={!index || busy}>Undo</button>
          <button type="button" onClick={() => move(1)} disabled={index === history.length - 1 || busy}>Redo</button>
          <button type="button" onClick={() => {
            if (!data) return;
            commit(initial(data.outline_px, ++nextSubject.current));
            setView(bounds(data.outline_px)); setMode('Trace');
          }} disabled={!dirty || busy}>Reset</button>
          <button type="button" onClick={close} disabled={busy}>Cancel</button>
          <button type="button" className={css.primarySm} onClick={save} disabled={busy || !dirty || invalid || ring.length < 3}>Save outline</button>
        </>}
      </div>
    </dialog>
  );
}
