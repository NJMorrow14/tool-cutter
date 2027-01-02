import { API_BASE_URL } from './api';
import type { LibraryTool } from './types';

/** The simple flow's API: the toolset the phone fills, and the printable holder built from placed outlines. */

export interface HolderItem { name: string; polygon_mm: number[][]; depth_mm: number }
export interface HolderSpec {
  kind: 'board' | 'gridfinity';
  name: string;
  items: HolderItem[];
  clearance_mm: number;
  width_mm?: number;
  height_mm?: number;
  units?: [number, number];
  magnets?: boolean;
}
export interface HolderInfo {
  kind: 'board' | 'gridfinity';
  size_mm: [number, number, number];
  units: [number, number, number] | null;
  volume_cm3: number;
  watertight: boolean;
  pockets: { name: string; depth_mm: number; width_mm: number; height_mm: number; clipped: boolean; outline_mm?: number[][] }[];
  overlaps: [string, string][];
}

async function fail(resp: Response, fallback: string): Promise<never> {
  let msg = `${fallback} (HTTP ${resp.status})`;
  try { const d = await resp.json(); if (d && typeof d.error === 'string') msg = d.error; } catch { /* keep */ }
  throw new Error(msg);
}

/** `smoothMm` > 0 returns the outlines smoothed by that much (the stored trace is untouched). */
export async function getToolset(smoothMm = 0): Promise<LibraryTool[]> {
  const resp = await fetch(`${API_BASE_URL}/api/toolset${smoothMm > 0 ? `?smooth=${smoothMm}` : ''}`);
  if (!resp.ok) await fail(resp, 'Could not load the toolset');
  return ((await resp.json()) as { tools: LibraryTool[] }).tools ?? [];
}

export async function updateTool(id: string, patch: { name?: string; thickness_mm?: number | null }): Promise<LibraryTool> {
  const resp = await fetch(`${API_BASE_URL}/api/library/tools/${encodeURIComponent(id)}`, {
    method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(patch),
  });
  if (!resp.ok) await fail(resp, 'Could not save the tool');
  return (await resp.json()) as LibraryTool;
}

export async function removeTool(id: string): Promise<void> {
  const resp = await fetch(`${API_BASE_URL}/api/library/tools/${encodeURIComponent(id)}`, { method: 'DELETE' });
  if (!resp.ok && resp.status !== 404) await fail(resp, 'Could not delete the tool');
}

export async function buildHolder(spec: HolderSpec, signal?: AbortSignal): Promise<{ stl: ArrayBuffer; info: HolderInfo }> {
  const resp = await fetch(`${API_BASE_URL}/api/holder`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(spec), signal,
  });
  if (!resp.ok) await fail(resp, 'Could not build the holder');
  const info = JSON.parse(resp.headers.get('X-Holder-Info') || '{}') as HolderInfo;
  return { stl: await resp.arrayBuffer(), info };
}

/** The same build, numbers only, with each pocket's opening as it will be cut (`outline_mm`) — for the paper test. */
export async function holderOutlines(spec: HolderSpec): Promise<HolderInfo> {
  const resp = await fetch(`${API_BASE_URL}/api/holder?info=1`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(spec),
  });
  if (!resp.ok) await fail(resp, 'Could not build the holder');
  return (await resp.json()) as HolderInfo;
}

export function downloadBlob(data: ArrayBuffer, filename: string): void {
  const url = URL.createObjectURL(new Blob([data], { type: 'model/stl' }));
  const a = document.createElement('a');
  a.href = url; a.download = filename;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

// ---------------------------------------------------------------- outlining on the computer

export interface ToolOutline { id: string; name: string; photo_size: [number, number]; outline_px: number[][]; estimated: boolean; photo_url: string; smart: boolean; photo_to_mm?: number[][]; scale_method?: string }

/** The tool's outline in its photo's pixels. */
export async function getOutline(id: string): Promise<ToolOutline> {
  const resp = await fetch(`${API_BASE_URL}/api/library/tools/${encodeURIComponent(id)}/outline`);
  if (!resp.ok) await fail(resp, 'Could not open the outline');
  return (await resp.json()) as ToolOutline;
}

/** Automatic outline, photo pixels: `box` = the thing inside this rough box; points are [x, y, 1 = this | 0 = not this]. */
export async function segmentTool(id: string, points: number[][], box: number[] | null = null): Promise<number[][]> {
  const resp = await fetch(`${API_BASE_URL}/api/library/tools/${encodeURIComponent(id)}/segment`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(box ? { points, box } : { points }),
  });
  if (!resp.ok) await fail(resp, 'Could not outline that');
  return ((await resp.json()) as { outline_px: number[][] }).outline_px;
}

/** A drawn correction, checked against the photo: the model re-finds the edge near the line, using the line as a
 *  hint. Falls back to the line as drawn (`method: 'drawn'`) when the photo shows no edge there. */
export async function refineStroke(id: string, literal: number[][], stroke: number[][]): Promise<{ outline_px: number[][]; method: 'model' | 'drawn' }> {
  const resp = await fetch(`${API_BASE_URL}/api/library/tools/${encodeURIComponent(id)}/refine`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ literal, stroke }),
  });
  if (!resp.ok) await fail(resp, 'Could not check the line against the photo');
  return (await resp.json()) as { outline_px: number[][]; method: 'model' | 'drawn' };
}

export function warmOutlineModel(id: string): void {
  void fetch(`${API_BASE_URL}/api/library/tools/${encodeURIComponent(id)}/refine`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ warm: true }),
  }).catch(() => undefined);
}

export async function saveOutline(id: string, outline_px?: number[][], length_mm?: number): Promise<void> {
  const resp = await fetch(`${API_BASE_URL}/api/library/tools/${encodeURIComponent(id)}`, {
    method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ outline_px, length_mm }),
  });
  if (!resp.ok) await fail(resp, 'Could not save the outline');
}
