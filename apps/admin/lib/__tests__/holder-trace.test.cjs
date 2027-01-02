const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const Module = require('node:module');
const ts = require('typescript');
const filename = require.resolve('../holder.ts');
const mod = new Module(filename, module);
mod._compile(ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
}).outputText, filename);
const { toolSize, spliceStroke, rotatedRing, pickToolOutline } = mod.exports;

test('a new pick uses only the new tap and can grow a label into the whole tool', async () => {
  const label = [[470,460],[490,460],[490,480],[470,480]];
  const tool = [[360,420],[640,420],[640,520],[360,520]];
  const calls = [];
  const result = await pickToolOutline([480,470], [1000,1200], async (box) => {
    calls.push(box);
    return box ? tool : label;
  });
  assert.deepEqual(calls, [null, [180,170,780,770]]);
  assert.equal(result, tool);
});

test('a pick on the background never selects the original tool or a frame-wide desk', async () => {
  const unrelated = [[10,10],[300,10],[300,250],[10,250]];
  const desk = [[0,70],[1000,70],[1000,600],[0,600]];
  for (const ring of [unrelated, desk]) {
    assert.equal(await pickToolOutline([500,500], [1000,1200], async () => ring), null);
  }
});

test('context must still contain the actual tap and be a plausible size', async () => {
  const label = [[470,460],[490,460],[490,480],[470,480]];
  for (const bad of [
    [[100,100],[850,100],[850,900],[100,900]],
    [[100,100],[600,100],[600,250],[100,250]],
  ]) {
    const pick = await pickToolOutline([480,470], [1000,1200], async box => box ? bad : label);
    assert.equal(pick, label);
  }
});

const square = [[10.25, 10.75], [210.25, 10.75], [210.25, 110.75], [10.25, 110.75]];
test('roll and photo perspective do not inflate the length', () => {
  for (const angle of [0, 23, 45, 89, 137]) {
    const { ring } = rotatedRing(square, angle);
    const photo = ring.map(([x, y]) => [(x + 15) / (1 - 0.0005 * x), (y + 30) / (1 - 0.0005 * x)]);
    const [l, w] = toolSize(photo, [[1, 0, -15], [-0.015, 1.0075, -30], [0.0005, 0, 1]]);
    assert.ok(Math.abs(l - 200) < 1e-6 && Math.abs(w - 100) < 1e-6);
  }
});
test('joins inside one long flat side are subpixel accurate in both directions', () => {
  const stroke = [[72.12, 10.75], [120, 4], [172.11, 10.75]];
  for (const path of [stroke, [...stroke].reverse()]) {
    const ring = spliceStroke(square, path);
    assert.equal(ring.length, 7);
    for (const p of [...square, ...stroke]) {
      assert.ok(ring.some(([x, y]) => Math.hypot(x - p[0], y - p[1]) < 1e-8));
    }
  }
});
test('a tiny loop or a distant swipe cannot collapse the outline', () => {
  assert.equal(spliceStroke(square, [[20, 10], [35, 22], [20, 10]]), square);
  assert.equal(spliceStroke(square, [[550, 330], [870, 630]]), square);
});
test('a deliberate loop can replace the whole tool', () => {
  const loop = [[15, 15], [100, 15], [200, 15], [200, 70], [200, 100], [100, 100], [15, 100], [15, 70], [15, 15]];
  assert.deepEqual(spliceStroke(square, loop), loop.slice(0, -1));
});
test('repeated corrections do not densify untouched sides', () => {
  let ring = square;
  for (let i = 0; i < 20; i++) ring = spliceStroke(ring, [[32, 10.75], [90, 10 + i % 3], [161, 10.75]]);
  assert.equal(ring.length, 7);
  for (const vertex of square) assert.ok(ring.some(([x, y]) => x === vertex[0] && y === vertex[1]));
});
