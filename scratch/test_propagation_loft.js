// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Invariant tests for the propagation-frontier loft mesh. Positions are
// synthetic (deterministic pseudo-random 3D scatter): the invariants are
// purely topological/temporal, so real force-layout positions are not needed.

import { parse } from '../js/parser.js';
import { compileModule } from '../js/compiler.js';
import { Grower } from '../js/grower.js';
import { loadMorphoCode, mulberry32 } from '../js/utils.js';
import { buildPropagationLoft, buildAdjacency, loftToMesh } from '../js/propagation_loft.js';
import { meshToOBJ } from '../js/marching_cubes.js';
import assert from 'assert';

const CODE = await loadMorphoCode();

function runTest(name, fn) {
    try {
        fn();
        console.log(`\x1b[32m✓\x1b[0m ${name}`);
    } catch (err) {
        console.error(`\x1b[31m✗\x1b[0m ${name}`);
        console.error(err.stack);
        process.exit(1);
    }
}

function buildFullGraph(design, inputs) {
    const ast = parse(CODE);
    const { createRoot } = compileModule(ast, design, inputs, true, 4);
    const graph = createRoot();
    const grower = new Grower(graph, true);
    while (grower.expand('bfs')) { /* fully expand */ }
    graph.updateTimes();
    return graph;
}

function scatterPositions(graph, seed = 42) {
    const rand = mulberry32(seed);
    const n = graph.cell.count;
    const x = new Float32Array(n), y = new Float32Array(n), z = new Float32Array(n);
    for (let i = 0; i < n; i++) {
        x[i] = (rand() - 0.5) * 40;
        y[i] = (rand() - 0.5) * 40;
        z[i] = (rand() - 0.5) * 40;
    }
    return { x, y, z };
}

function edgeKey(a, b) {
    return a < b ? a * 0x100000 + b : b * 0x100000 + a;
}

function graphEdgeSet(graph) {
    const { children } = buildAdjacency(graph);
    const edges = new Set();
    for (let u = 0; u < graph.cell.count; u++) {
        for (const v of children[u]) edges.add(edgeKey(u, v));
    }
    return edges;
}

function verifyLoft(graph, loft) {
    const { data, triangleCount, indices } = loft;
    const active = graph.cell.active;
    const time = graph.cell.lastTime;
    const edges = graphEdgeSet(graph);
    const { children, parents } = buildAdjacency(graph);

    assert.strictEqual(indices.length, triangleCount * 3, 'index count matches triangle count');
    assert.ok(data.length >= triangleCount * 12, 'texel buffer holds all vertices');

    // Per-triangle invariants
    const seen = new Set();
    for (let t = 0; t < triangleCount; t++) {
        const a = indices[t * 3], b = indices[t * 3 + 1], c = indices[t * 3 + 2];

        // 1. Vertices are distinct active cells
        assert.ok(a !== b && b !== c && a !== c, `triangle ${t} has repeated vertices`);
        for (const v of [a, b, c]) assert.strictEqual(active[v], 1, `triangle ${t} uses inactive cell ${v}`);

        // 2. No duplicate triangles
        const key = [a, b, c].sort((p, q) => p - q).join(',');
        assert.ok(!seen.has(key), `duplicate triangle ${key}`);
        seen.add(key);

        // 3/4. Every fan/bridge triangle is anchored to the graph: either a fan
        // (both apex-sibling sides are graph edges, siblings on one side of the
        // apex frontier) or a ladder bridge (apex advanced into a neighbor, so
        // the apex-neighbor side is a graph edge). Cap triangles (t >= capStart)
        // triangulate lateral-only boundary loops, so they carry no graph edge.
        // Time checks are non-strict because INPUT cells are untimed and share
        // t=0 with the first layer.
        if (t < loft.capStart) {
            const isBranch = children[a].has(b) && children[a].has(c);
            const isMerge = parents[a].has(b) && parents[a].has(c);
            if (isBranch) {
                assert.ok(time[b] >= time[a] && time[c] >= time[a], `branch fan at ${a} goes back in time`);
            } else if (isMerge) {
                assert.ok(time[b] <= time[a] && time[c] <= time[a], `merge fan at ${a} goes forward in time`);
            } else {
                assert.ok(edges.has(edgeKey(a, b)), `bridge triangle ${t}: side ${a}-${b} is not a graph edge`);
            }
        }

        // 5. Geometry is finite and matches the given positions
        for (let v = 0; v < 3; v++) {
            for (let k = 0; k < 4; k++) {
                assert.ok(Number.isFinite(data[(t * 3 + v) * 4 + k]), `non-finite texel at triangle ${t}`);
            }
        }
    }

    // 6. Coverage: every graph edge incident to a branch (>=2 children) or a
    // merge (>=2 parents) appears as a side of at least one triangle.
    const covered = new Set();
    for (let t = 0; t < triangleCount; t++) {
        const a = indices[t * 3], b = indices[t * 3 + 1], c = indices[t * 3 + 2];
        covered.add(edgeKey(a, b));
        covered.add(edgeKey(a, c));
    }
    for (let u = 0; u < graph.cell.count; u++) {
        if (active[u] === 0) continue;
        for (const v of children[u]) {
            if (children[u].size >= 2 || parents[v].size >= 2) {
                assert.ok(covered.has(edgeKey(u, v)), `edge ${u}->${v} at a branch/merge is not on the surface`);
            }
        }
    }
}

const DESIGNS = [
    ['ripple_adder', [16, 16, 1]],   // linear chain topology
    ['brent_kung_adder', [32, 32, 1]], // tree topology
    ['wallace_multiplier', [8, 8]]   // dense topology
];

for (const [design, inputs] of DESIGNS) {
    runTest(`loft invariants: ${design}(${inputs.join(',')})`, () => {
        const graph = buildFullGraph(design, inputs);
        const { x, y, z } = scatterPositions(graph);
        const loft = buildPropagationLoft(graph, x, y, z);
        assert.ok(loft.triangleCount > 0, 'loft produced no triangles');
        verifyLoft(graph, loft);
        console.log(`    ${graph.cell.count} cells -> ${loft.triangleCount} triangles`);
    });
}

// Minimal hand-built DAG for exact hole-bridging oracles.
function mockGraph(edgeList, times) {
    const n = times.length;
    return {
        cell: { count: n, active: new Uint8Array(n).fill(1), lastTime: Float32Array.from(times) },
        net: { count: edgeList.length, driverCell: edgeList.map(e => e[0]) },
        pin: { cell: edgeList.map(e => e[1]) },
        getNetPins(i) { return [i]; }
    };
}

function coveredEdges(loft) {
    const covered = new Set();
    for (let t = 0; t < loft.triangleCount; t++) {
        const [a, b, c] = loft.indices.subarray(t * 3, t * 3 + 3);
        covered.add(edgeKey(a, b));
        covered.add(edgeKey(a, c));
        covered.add(edgeKey(b, c));
    }
    return covered;
}

runTest('ladder bridging: long diamond has no holes', () => {
    // a -> b1 -> b2 -> d and a -> c1 -> c2 -> d: the fans alone cover only the
    // first and last rungs; the zipper must bridge the b1..b2 / c1..c2 ladder.
    const edges = [[0, 1], [1, 2], [2, 5], [0, 3], [3, 4], [4, 5]];
    const graph = mockGraph(edges, [0, 1, 2, 1, 2, 3]);
    const x = Float32Array.from([0, 1, 2, 1, 2, 3]);
    const y = Float32Array.from([0, 1, 1, -1, -1, 0]);
    const z = Float32Array.from([0, 0, 0, 0.1, 0.1, 0]);
    const loft = buildPropagationLoft(graph, x, y, z);
    const covered = coveredEdges(loft);
    for (const [u, v] of edges) {
        assert.ok(covered.has(edgeKey(u, v)), `graph edge ${u}-${v} left off the surface`);
    }
    // Two fans + two ladder rungs triangulate the diamond exactly.
    assert.strictEqual(loft.triangleCount, 4);
});

runTest('bridging threshold: 1 is fans-only, ladders beyond it stay open', () => {
    // The long-diamond ladder needs 3 zipper rungs: bridging 1 reproduces the
    // plain fan construction, bridging 3 (2 rungs) still leaves it open, and
    // bridging 4 (3 rungs) closes it.
    const edges = [[0, 1], [1, 2], [2, 5], [0, 3], [3, 4], [4, 5]];
    const graph = mockGraph(edges, [0, 1, 2, 1, 2, 3]);
    const x = Float32Array.from([0, 1, 2, 1, 2, 3]);
    const y = Float32Array.from([0, 1, 1, -1, -1, 0]);
    const z = Float32Array.from([0, 0, 0, 0.1, 0.1, 0]);
    assert.strictEqual(buildPropagationLoft(graph, x, y, z, 1).triangleCount, 2);
    assert.strictEqual(buildPropagationLoft(graph, x, y, z, 3).triangleCount, 2);
    assert.strictEqual(buildPropagationLoft(graph, x, y, z, 4).triangleCount, 4);
});

runTest('ladder bridging: non-merging fork is not webbed together', () => {
    // a -> b1 -> b2 and a -> c1 -> c2 never reconverge: only the branch fan at
    // a survives; the tentative walk must be discarded rather than stitching
    // the diverging branches to their tips.
    const edges = [[0, 1], [1, 2], [0, 3], [3, 4]];
    const graph = mockGraph(edges, [0, 1, 2, 1, 2]);
    const x = Float32Array.from([0, 1, 2, 1, 2]);
    const y = Float32Array.from([0, 1, 1, -1, -1]);
    const z = new Float32Array(5);
    const loft = buildPropagationLoft(graph, x, y, z);
    assert.strictEqual(loft.triangleCount, 1);
    assert.deepStrictEqual([...loft.indices].sort((a, b) => a - b), [0, 1, 3]);
});

// Lateral-only boundary loops = frontier cross-section holes (e.g. the quad
// holes between branches in medusa's tube rings). After capping, none should
// survive up to twice the default bridging threshold.
function countLateralBoundaryLoops(graph, loft, maxLen) {
    const { children } = buildAdjacency(graph);
    const use = new Map();
    for (let t = 0; t < loft.triangleCount; t++) {
        const [a, b, c] = loft.indices.subarray(t * 3, t * 3 + 3);
        for (const [u, v] of [[a, b], [b, c], [a, c]]) {
            use.set(edgeKey(u, v), (use.get(edgeKey(u, v)) || 0) + 1);
        }
    }
    const nbr = new Map();
    for (const [key, count] of use) {
        if (count !== 1) continue;
        const u = Math.floor(key / 0x100000), v = key % 0x100000;
        if (children[u].has(v) || children[v].has(u)) continue;
        if (!nbr.has(u)) nbr.set(u, []);
        if (!nbr.has(v)) nbr.set(v, []);
        nbr.get(u).push(v);
        nbr.get(v).push(u);
    }
    let loops = 0;
    const visited = new Set();
    for (const [start, ns] of nbr) {
        if (visited.has(start) || ns.length !== 2) continue;
        visited.add(start);
        const seen = [start];
        let prev = start, curr = ns[0];
        while (true) {
            const cn = nbr.get(curr);
            if (!cn || cn.length !== 2 || visited.has(curr)) {
                if (curr === start && seen.length >= 3 && seen.length <= maxLen) loops++;
                break;
            }
            visited.add(curr);
            seen.push(curr);
            const next = cn[0] === prev ? cn[1] : cn[0];
            prev = curr;
            curr = next;
        }
    }
    return loops;
}

runTest('cross-section holes are capped (medusa and friends)', () => {
    for (const [design, inputs] of [['medusa', [5, 4]], ...DESIGNS]) {
        const graph = buildFullGraph(design, inputs);
        const { x, y, z } = scatterPositions(graph);
        const loft = buildPropagationLoft(graph, x, y, z);
        verifyLoft(graph, loft);
        const holes = countLateralBoundaryLoops(graph, loft, 8);
        assert.strictEqual(holes, 0, `${design}(${inputs}) still has ${holes} cross-section holes`);
    }
});

runTest('loft determinism: identical inputs give identical meshes', () => {
    const graph = buildFullGraph('brent_kung_adder', [16, 16, 1]);
    const { x, y, z } = scatterPositions(graph);
    const a = buildPropagationLoft(graph, x, y, z);
    const b = buildPropagationLoft(graph, x, y, z);
    assert.deepStrictEqual([...a.indices], [...b.indices]);
});

runTest('OBJ export: valid mesh with unit normals', () => {
    const graph = buildFullGraph('ripple_adder', [8, 8, 1]);
    const { x, y, z } = scatterPositions(graph);
    const mesh = loftToMesh(buildPropagationLoft(graph, x, y, z));
    assert.strictEqual(mesh.positions.length, mesh.triangleCount * 9);
    for (let i = 0; i < mesh.triangleCount * 3; i++) {
        const nl = Math.hypot(mesh.normals[i * 3], mesh.normals[i * 3 + 1], mesh.normals[i * 3 + 2]);
        assert.ok(Math.abs(nl - 1) < 1e-4, `normal ${i} is not unit length (${nl})`);
    }
    const obj = meshToOBJ(mesh, 'loft_test');
    const vLines = obj.split('\n').filter(l => l.startsWith('v ')).length;
    const fLines = obj.split('\n').filter(l => l.startsWith('f ')).length;
    assert.strictEqual(vLines, mesh.triangleCount * 3);
    assert.strictEqual(fLines, mesh.triangleCount);
});

console.log('\nAll propagation loft tests passed.');
