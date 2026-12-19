'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import css from './studio.module.css';
import { API_BASE_URL } from '../lib/api';
import { ringPath, spliceStroke } from '../lib/holder';
import { getOutline, refineStroke, saveOutline, segmentTool, warmOutlineModel, type ToolOutline } from '../lib/toolset';

/** Fix a tool's outline on its photo, on the computer. No modes — the gesture says what you mean:
 *    drag            draw roughly where the edge is; the line is a HINT — the model re-finds the real edge beside it
 *                    (kept exactly as drawn only when the photo shows no edge there). A full loop redoes it all.
 *    Shift-drag      a rough box around the tool: outline whatever is in it (the reliable automatic one)
 *    click           add the part clicked to the outline (Alt-click = "not this"); on its own, outline what is clicked
 *    wheel           zoom at the pointer          Space-drag / middle-drag   move the picture
 *  Everything is in photo pixels; saving sends them to the server, which turns them into millimetres. */
export default function OutlineEditor({ toolId, onClose, onSaved }: { toolId: string; onClose: () => void; onSaved: () => void }) {
  const [data, setData] = useState<ToolOutline | null>(null);
  const [ring, setRing] = useState<number[][]>([]);
  const [undo, setUndo] = useState<number[][][]>([]);
  const [view, setView] = useState({ x: 0, y: 0, w: 100, h: 100 });
  const [stroke, setStroke] = useState<number[][]>([]);
  const [clicks, setClicks] = useState<number[][]>([]);
  const [box, setBox] = useState<number[] | null>(null);       // the Shift-drag box the automatic outline came from
  const [rubber, setRubber] = useState<number[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const space = useRef(false);
  const gesture = useRef<{ kind: 'pan' | 'draw' | 'box'; sx: number; sy: number; view: typeof view; pts: number[][]; alt: boolean } | null>(null);

  useEffect(() => {
    getOutline(toolId)
      .then((d) => { if (d.smart) warmOutlineModel(toolId); setData(d); setRing(d.outline_px); setView({ x: 0, y: 0, w: d.photo_size[0], h: d.photo_size[1] }); })
      .catch((e) => setMsg(e instanceof Error ? e.message : 'Could not open the outline'));
  }, [toolId]);

  const commit = useCallback((next: number[][]) => { setUndo((u) => [...u.slice(-30), ring]); setRing(next); }, [ring]);
  const stepBack = useCallback(() => { setUndo((u) => { if (!u.length) return u; setRing(u[u.length - 1]); return u.slice(0, -1); }); setClicks([]); setBox(null); }, []);

  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.code === 'Space') { space.current = true; e.preventDefault(); }
      else if (e.key === 'Escape') onClose();
      else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); stepBack(); }
    };
    const up = (e: KeyboardEvent) => { if (e.code === 'Space') space.current = false; };
    window.addEventListener('keydown', down); window.addEventListener('keyup', up);
    return () => { window.removeEventListener('keydown', down); window.removeEventListener('keyup', up); };
  }, [onClose, stepBack]);

  const toPx = (e: { clientX: number; clientY: number }) => {
    const m = svgRef.current?.getScreenCTM(); if (!m) return [0, 0];
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    return [p.x, p.y];
  };

  // wheel zoom about the pointer (a native listener: React's wheel events are passive and cannot stop the page scrolling)
  useEffect(() => {
    const svg = svgRef.current; if (!svg || !data) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const [px, py] = toPx(e);
      setView((v) => {
        const f = Math.exp(e.deltaY * 0.0015);
        const w = Math.min(data.photo_size[0] * 1.5, Math.max(data.photo_size[0] / 30, v.w * f)), k = w / v.w;
        return { x: px - (px - v.x) * k, y: py - (py - v.y) * k, w, h: v.h * k };
      });
    };
    svg.addEventListener('wheel', onWheel, { passive: false });
    return () => svg.removeEventListener('wheel', onWheel);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data]);

  const onDown = (e: React.PointerEvent) => {
    if (!data || busy) return;
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    const pan = e.button === 1 || space.current;
    gesture.current = { kind: pan ? 'pan' : e.shiftKey ? 'box' : 'draw', sx: e.clientX, sy: e.clientY, view, pts: pan ? [] : [toPx(e)], alt: e.altKey };
    if (!pan && !e.shiftKey) setStroke([toPx(e)]);
  };
  const onMove = (e: React.PointerEvent) => {
    const g = gesture.current; if (!g) return;
    if (g.kind === 'pan') {
      const r = svgRef.current!.getBoundingClientRect(), s = Math.max(g.view.w / r.width, g.view.h / r.height);
      setView({ ...g.view, x: g.view.x - (e.clientX - g.sx) * s, y: g.view.y - (e.clientY - g.sy) * s });
    } else if (g.kind === 'box') {
      setRubber([...g.pts[0], ...toPx(e)]);
    } else {
      g.pts.push(toPx(e));
      setStroke([...g.pts]);
    }
  };
  const onUp = async (e: React.PointerEvent) => {
    const g = gesture.current; gesture.current = null; setStroke([]); setRubber(null);
    if (!g || g.kind === 'pan' || !data) return;
    const auto = async (pts: number[][], bx: number[] | null) => {
      setBusy(true); setMsg('Outlining…');
      try { commit(await segmentTool(toolId, pts, bx)); setClicks(pts); setBox(bx); setMsg(null); }
      catch (err) { setMsg(err instanceof Error ? err.message : 'Could not outline that'); }
      finally { setBusy(false); }
    };
    if (g.kind === 'box') {
      if (!data.smart) { setMsg('Draw around the tool — automatic outlining is not available on this server.'); return; }
      await auto([], [...g.pts[0], ...toPx(e)]);
      return;
    }
    if (Math.hypot(e.clientX - g.sx, e.clientY - g.sy) < 5 && g.pts.length < 12) {      // a click: outline what is there
      if (!data.smart) { setMsg('Draw around the tool — click-to-outline is not available on this server.'); return; }
      const pts = [...clicks, [...g.pts[0], g.alt ? 0 : 1]];
      if (!box && !pts.some((p) => p[2] === 1)) { setMsg('Click on the tool first; Alt-click then removes a part.'); return; }
      await auto(pts, box);
      return;
    }
    const next = spliceStroke(ring, g.pts);
    if (next !== ring && next.length >= 3) {
      setClicks([]); setBox(null);
      if (!data.smart) { commit(next); setMsg(null); return; }
      // the drawn line shows at once, then the model corrects it against the photo (one undo step for both)
      setUndo((u) => [...u.slice(-30), ring]); setRing(next);
      setBusy(true); setMsg('Checking your line against the photo…');
      try {
        const res = await refineStroke(toolId, next, g.pts);
        setRing(res.outline_px);
        setMsg(res.method === 'model' ? 'Snapped to the edge in the photo near your line.' : 'No clear edge there in the photo — kept exactly as you drew it.');
      } catch { setMsg('Kept as drawn.'); }
      finally { setBusy(false); }
    }
    else if (ring.length < 3) setMsg('Draw all the way around the tool.');
  };

  const save = async () => {
    if (ring.length < 3) return;
    setBusy(true);
    try { await saveOutline(toolId, ring); onSaved(); onClose(); }
    catch (err) { setMsg(err instanceof Error ? err.message : 'Could not save'); setBusy(false); }
  };

  return (
    <div className={css.modal} onPointerDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className={css.editor} role="dialog" aria-label="Edit outline">
        <div className={css.editorHead}>
          <strong>{data ? `Outline of ${data.name}` : 'Outline'}</strong>
          <span className={css.muted}>Drag roughly along the true edge — it snaps to the edge in the photo · {data?.smart ? 'Shift-drag a box around the tool to outline it automatically · click adds a part, Alt-click removes one · ' : ''}scroll to zoom · Space-drag to move</span>
        </div>
        <div className={css.editorStage}>
          {data && (
            <svg ref={svgRef} className={css.editorCanvas} data-testid="outline-editor" viewBox={`${view.x} ${view.y} ${view.w} ${view.h}`}
              onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={() => { gesture.current = null; setStroke([]); }}>
              <image href={`${API_BASE_URL}${data.photo_url}`} x={0} y={0} width={data.photo_size[0]} height={data.photo_size[1]} />
              {ring.length >= 3 && <path d={ringPath(ring)} className={css.editorRing} data-points={ring.length} />}
              {stroke.length > 1 && <polyline points={stroke.map((p) => p.join(',')).join(' ')} className={css.editorStroke} />}
              {rubber && <rect x={Math.min(rubber[0], rubber[2])} y={Math.min(rubber[1], rubber[3])} width={Math.abs(rubber[2] - rubber[0])} height={Math.abs(rubber[3] - rubber[1])} className={css.editorStroke} />}
              {clicks.map((p, i) => <circle key={i} cx={p[0]} cy={p[1]} r={view.w / 150} className={p[2] ? css.clickYes : css.clickNo} />)}
            </svg>
          )}
          {!data && <p className={css.muted} style={{ padding: 24 }}>{msg ?? 'Loading…'}</p>}
        </div>
        <div className={css.editorFoot}>
          <span className={css.muted}>{msg ?? (data?.estimated ? 'This tool was saved before the app recorded where its outline sits on the photo, so the position is matched by eye — check it lines up.' : '')}</span>
          <button type="button" onClick={stepBack} disabled={!undo.length || busy}>Undo</button>
          <button type="button" onClick={() => { if (data) { commit(data.outline_px); setClicks([]); setBox(null); } }} disabled={!undo.length || busy}>Start over</button>
          <button type="button" onClick={onClose}>Cancel</button>
          <button type="button" className={css.primarySm} onClick={save} disabled={busy || !undo.length || ring.length < 3}>Save outline</button>
        </div>
      </div>
    </div>
  );
}
