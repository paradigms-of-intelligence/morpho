// Diagnostic: find holes (short boundary-edge loops) in the propagation loft.
// A boundary edge belongs to exactly one triangle; a hole shows up as a closed
// loop of boundary edges. Prints each small loop with the local graph topology.

import { parse } from '../js/parser.js';
import { compileModule } from '../js/compiler.js';
import { Grower } from '../js/grower.js';
import { loadMorphoCode, mulberry32 } from '../js/utils.js';
import { buildPropagationLoft, buildAdjacency } from '../js/propagation_loft.js';

const design = process.argv[2] || 'medusa';
const inputs = (process.argv[3] || '5,4').split(',').map(Number);
const span = parseInt(process.argv[4] || '4', 10);

const CODE = await loadMorphoCode();
const ast = parse(CODE);
const { createRoot } = compileModule(ast, design, inputs, true, 4);
const graph = createRoot();
const grower = new Grower(graph, true);
while (grower.expand('bfs')) { /* fully expand */ }
graph.updateTimes();

const n = graph.cell.count;
let x, y, z;
if (process.argv[5] === 'scatter') {
    const rand = mulberry32(7);
    x = new Float32Array(n); y = new Float32Array(n); z = new Float32Array(n);
    for (let i = 0; i < n; i++) {
        x[i] = (rand() - 0.5) * 40;
        y[i] = (rand() - 0.5) * 40;
        z[i] = (rand() - 0.5) * 40;
    }
} else {
    grower.layout.is3D = true;
    const node = grower.layout.node;
    const rand = mulberry32(7);
    for (let i = 0; i < n; i++) {
        node.z[i] = (rand() - 0.5) * 4; // unpin from the z=0 plane
    }
    grower.relaxLayout(600);
    x = node.x; y = node.y; z = node.z;
}

const loft = buildPropagationLoft(graph, x, y, z, span);
const { children, parents } = buildAdjacency(graph);
const time = graph.cell.lastTime;

// Count triangle incidence per undirected edge.
const edgeUse = new Map();
const ekey = (a, b) => a < b ? `${a}-${b}` : `${b}-${a}`;
for (let t = 0; t < loft.triangleCount; t++) {
    const [a, b, c] = loft.indices.subarray(t * 3, t * 3 + 3);
    for (const [u, v] of [[a, b], [b, c], [a, c]]) {
        edgeUse.set(ekey(u, v), (edgeUse.get(ekey(u, v)) || 0) + 1);
    }
}

// Boundary graph: node -> boundary neighbors.
const bnd = new Map();
for (const [key, count] of edgeUse) {
    if (count !== 1) continue;
    const [u, v] = key.split('-').map(Number);
    if (!bnd.has(u)) bnd.set(u, new Set());
    if (!bnd.has(v)) bnd.set(v, new Set());
    bnd.get(u).add(v);
    bnd.get(v).add(u);
}

const isGraphEdge = (u, v) => children[u].has(v) || children[v].has(u);

// Find simple boundary cycles up to length 5 by DFS from each boundary node.
const loops = new Set();
function dfs(start, node, path) {
    if (path.length > 5) return;
    for (const next of bnd.get(node) || []) {
        if (next === start && path.length >= 3) {
            const canon = [...path].sort((a, b) => a - b).join(',');
            if (!loops.has(canon)) {
                loops.add(canon);
                report(path);
            }
        } else if (next > start && !path.includes(next)) {
            dfs(start, next, [...path, next]);
        }
    }
}

let reported = 0;
function report(loop) {
    if (++reported > 12) return;
    console.log(`\nhole loop (${loop.length}): ${loop.join(' -> ')}`);
    for (let i = 0; i < loop.length; i++) {
        const u = loop[i], v = loop[(i + 1) % loop.length];
        console.log(`  side ${u}-${v}: ${isGraphEdge(u, v) ? 'GRAPH EDGE' : 'lateral'}`);
    }
    for (const u of loop) {
        console.log(`  node ${u}: t=${time[u]} children=[${[...children[u]]}] parents=[${[...parents[u]]}]`);
    }
}

console.log(`${design}(${inputs}) span=${span}: ${n} cells, ${loft.triangleCount} triangles, ${bnd.size} boundary nodes`);
for (const start of [...bnd.keys()].sort((a, b) => a - b)) {
    dfs(start, start, [start]);
}
console.log(`\ntotal distinct small hole loops (len<=5): ${loops.size}`);
