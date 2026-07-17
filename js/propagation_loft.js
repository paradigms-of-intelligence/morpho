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

/**
 * Propagation-frontier loft surface.
 *
 * Builds a triangle mesh in which the graph is embedded: every mesh vertex is
 * a graph node (at its layout position) and every graph edge is a mesh edge.
 * At each node the incident out-edges (and, separately, in-edges) are sorted
 * by angle around the local flow axis, and consecutive siblings are skinned
 * with a triangle fan. Sibling edges that branch apart and later re-merge are
 * skinned from both ends (e.g. a diamond a->{b,c}->d becomes the two triangles
 * (a,b,c) and (d,b,c)). Rails that stay apart for more than one edge before
 * re-merging are bridged by zipLadders(), bounded by a configurable span so
 * hole patching does not web unrelated branches together.
 *
 * Each vertex carries its signal arrival time (cell.lastTime); level sets of
 * time across the mesh are exactly the propagation frontier, so the surface is
 * the loft of the frontier as it travels from inputs to outputs.
 */

const TEX_WIDTH = 256; // must match the id2xy() addressing in layout_renderer

// Sort neighbor node ids by angle around the mean direction from the apex.
function fanOrder(px, py, pz, ids, x, y, z) {
    const k = ids.length;
    const dirs = new Float64Array(k * 3);
    for (let i = 0; i < k; i++) {
        const id = ids[i];
        let dx = x[id] - px, dy = y[id] - py, dz = z[id] - pz;
        const len = Math.hypot(dx, dy, dz) || 1;
        dirs[i * 3] = dx / len;
        dirs[i * 3 + 1] = dy / len;
        dirs[i * 3 + 2] = dz / len;
    }

    let ax = 0, ay = 0, az = 0;
    for (let i = 0; i < k; i++) {
        ax += dirs[i * 3]; ay += dirs[i * 3 + 1]; az += dirs[i * 3 + 2];
    }
    let al = Math.hypot(ax, ay, az);
    if (al < 1e-6) {
        // Opposing neighbors cancel out; use the plane they span instead.
        ax = dirs[1] * dirs[5] - dirs[2] * dirs[4];
        ay = dirs[2] * dirs[3] - dirs[0] * dirs[5];
        az = dirs[0] * dirs[4] - dirs[1] * dirs[3];
        al = Math.hypot(ax, ay, az);
        if (al < 1e-6) { ax = 0; ay = 0; az = 1; al = 1; }
    }
    ax /= al; ay /= al; az /= al;

    // Orthonormal basis (u, v) of the plane perpendicular to the axis.
    const rx = Math.abs(ax) < 0.9 ? 1 : 0, ry = Math.abs(ax) < 0.9 ? 0 : 1;
    let ux = ay * 0 - az * ry, uy = az * rx - ax * 0, uz = ax * ry - ay * rx;
    const ul = Math.hypot(ux, uy, uz) || 1;
    ux /= ul; uy /= ul; uz /= ul;
    const vx = ay * uz - az * uy, vy = az * ux - ax * uz, vz = ax * uy - ay * ux;

    const order = ids.map((id, i) => {
        const dx = dirs[i * 3], dy = dirs[i * 3 + 1], dz = dirs[i * 3 + 2];
        return { id, angle: Math.atan2(dx * vx + dy * vy + dz * vz, dx * ux + dy * uy + dz * uz) };
    });
    order.sort((a, b) => a.angle - b.angle);
    return order.map(o => o.id);
}

// Deduplicated out-/in-neighbor lists per active cell.
export function buildAdjacency(graph) {
    const count = graph.cell.count;
    const active = graph.cell.active;
    const children = Array.from({ length: count }, () => new Set());
    const parents = Array.from({ length: count }, () => new Set());

    for (let netIdx = 0; netIdx < graph.net.count; netIdx++) {
        const driver = graph.net.driverCell[netIdx];
        if (driver === -1 || active[driver] === 0) continue;
        for (const pinIdx of graph.getNetPins(netIdx)) {
            const terminal = graph.pin.cell[pinIdx];
            if (terminal === -1 || active[terminal] === 0 || terminal === driver) continue;
            children[driver].add(terminal);
            parents[terminal].add(driver);
        }
    }
    return { children, parents };
}

// Fans only skin the first rung at a branch and the last at a merge; sibling
// rails that stay apart for more than one edge leave a ladder-shaped hole.
// Patch it by walking both rails in lockstep along the propagation direction
// (always advancing the rail that lags in time, into the neighbor closest to
// the other rail), stitching one triangle per rung. The walk is tentative: a
// ladder is only committed if the rails reconverge (meet, touch via a direct
// graph edge, or reach an already-stitched pair) within `span` rungs, so
// branches that never re-merge stay separate instead of webbing together.
// Merge fans seed the same walk backward, covering rails that converge from
// unrelated origins. Committed pairs are deduplicated globally, so ladders
// shared by several seeds are only stitched once.
function zipLadders(seeds, children, parents, time, x, y, z, emit, span) {
    const zipped = new Set();
    const pairKey = (a, b) => a < b ? a * 0x100000 + b : b * 0x100000 + a;

    const advance = (from, toward, dir) => {
        let best = -1, bestD = Infinity;
        for (const w of (dir > 0 ? children[from] : parents[from])) {
            const dx = x[w] - x[toward], dy = y[w] - y[toward], dz = z[w] - z[toward];
            const d = dx * dx + dy * dy + dz * dz;
            if (d < bestD) { bestD = d; best = w; }
        }
        return best;
    };

    // Returns the buffered rungs on reconvergence, or null to discard the walk.
    const walk = (su, sv, dir, local) => {
        const buffer = [];
        let u = su, v = sv;
        while (true) {
            if (u === v || children[u].has(v) || children[v].has(u)) return buffer;
            const key = pairKey(u, v);
            if (zipped.has(key)) return buffer; // remainder is already stitched
            if (buffer.length >= span * 3 || local.has(key)) return null;
            local.add(key);
            const uLags = dir > 0 ? time[u] <= time[v] : time[u] >= time[v];
            const from = uLags ? u : v, other = uLags ? v : u;
            const next = advance(from, other, dir);
            if (next === -1) return null; // rail dead-ends before reconverging
            buffer.push(from, next, other);
            if (uLags) u = next; else v = next;
        }
    };

    for (const [su, sv, dir] of seeds) {
        const local = new Set();
        const rungs = walk(su, sv, dir, local);
        if (rungs === null) continue;
        for (const key of local) zipped.add(key);
        for (let i = 0; i < rungs.length; i += 3) {
            emit(rungs[i], rungs[i + 1], rungs[i + 2]);
        }
    }
}

// Not every hole is a two-rail ladder: rings of siblings (e.g. tube cross
// sections) leave closed polygons of lateral edges open no matter which
// direction ladders are zipped from. Detect them as boundary loops (edges
// used by exactly one triangle) made entirely of lateral (non-graph) edges -
// i.e. pure frontier cross-sections - and cap them with a small fan. Sheet
// perimeters are bounded by graph edges, so they are never sealed shut.
function capLateralLoops(tris, children, maxLen, emit) {
    const use = new Map();
    const ekey = (a, b) => a < b ? a * 0x100000 + b : b * 0x100000 + a;
    for (let t = 0; t < tris.length; t += 3) {
        const a = tris[t], b = tris[t + 1], c = tris[t + 2];
        use.set(ekey(a, b), (use.get(ekey(a, b)) || 0) + 1);
        use.set(ekey(b, c), (use.get(ekey(b, c)) || 0) + 1);
        use.set(ekey(a, c), (use.get(ekey(a, c)) || 0) + 1);
    }

    const nbr = new Map(); // vertex -> lateral boundary neighbors
    for (const [key, count] of use) {
        if (count !== 1) continue;
        const a = Math.floor(key / 0x100000), b = key % 0x100000;
        if (children[a].has(b) || children[b].has(a)) continue;
        if (!nbr.has(a)) nbr.set(a, []);
        if (!nbr.has(b)) nbr.set(b, []);
        nbr.get(a).push(b);
        nbr.get(b).push(a);
    }

    // Trace closed loops through degree-2 vertices (junctions are ambiguous).
    const visited = new Set();
    for (const [start, ns] of nbr) {
        if (visited.has(start) || ns.length !== 2) continue;
        visited.add(start);
        const loop = [start];
        let prev = start, curr = ns[0], closed = false;
        while (true) {
            const cn = nbr.get(curr);
            if (!cn || cn.length !== 2 || visited.has(curr)) { closed = curr === start; break; }
            visited.add(curr);
            loop.push(curr);
            const next = cn[0] === prev ? cn[1] : cn[0];
            prev = curr;
            curr = next;
        }
        if (!closed || loop.length < 3 || loop.length > maxLen) continue;
        for (let i = 1; i + 1 < loop.length; i++) {
            emit(loop[0], loop[i], loop[i + 1]);
        }
    }
}

export const DEFAULT_BRIDGING = 4;

/**
 * Build the loft mesh from the current layout positions.
 * @param {number} bridging  hole-patching threshold: ladders between sibling
 *   rails are zipped across up to `bridging - 1` rungs and cross-section
 *   loops of up to `2 * bridging` lateral edges are capped. 1 = triangle
 *   fans only (no patching).
 * @returns {{ data, triangleCount, texHeight, indices, capStart }}
 *   data:     GPU texel buffer, 3 texels per triangle, each vec4(x, y, z, time),
 *             padded to TEX_WIDTH * texHeight texels.
 *   indices:  flat cell-index triples for tests/tools.
 *   capStart: index of the first cap triangle (fans and bridges come first).
 */
export function buildPropagationLoft(graph, x, y, z, bridging = DEFAULT_BRIDGING) {
    const { children, parents } = buildAdjacency(graph);
    const time = graph.cell.lastTime;
    const active = graph.cell.active;

    const tris = [];
    const seen = new Set();
    const emit = (a, b, c) => {
        const lo = Math.min(a, b, c), hi = Math.max(a, b, c);
        const key = (lo * 0x10000 + (a + b + c - lo - hi)) * 0x10000 + hi;
        if (seen.has(key)) return;
        seen.add(key);
        tris.push(a, b, c);
    };

    // Sibling rail pairs to bridge: [railA, railB, +1 (zip forward) | -1 (backward)]
    const seeds = [];

    for (let n = 0; n < graph.cell.count; n++) {
        if (active[n] === 0) continue;
        for (const [group, dir] of [[children[n], 1], [parents[n], -1]]) {
            if (group.size < 2) continue;
            const sorted = fanOrder(x[n], y[n], z[n], [...group], x, y, z);
            const k = sorted.length;
            const pairs = k >= 3 ? k : 1; // wrap the fan closed when 3+ siblings
            for (let i = 0; i < pairs; i++) {
                emit(n, sorted[i], sorted[(i + 1) % k]);
                seeds.push([sorted[i], sorted[(i + 1) % k], dir]);
            }
        }
    }

    if (bridging > 1) {
        zipLadders(seeds, children, parents, time, x, y, z, emit, bridging - 1);
    }
    const capStart = tris.length / 3;
    if (bridging > 1) {
        capLateralLoops(tris, children, 2 * bridging, emit);
    }

    const triangleCount = tris.length / 3;
    const texHeight = Math.max(1, Math.ceil((triangleCount * 3) / TEX_WIDTH));
    const data = new Float32Array(TEX_WIDTH * texHeight * 4);
    for (let v = 0; v < tris.length; v++) {
        const id = tris[v];
        data[v * 4] = x[id];
        data[v * 4 + 1] = y[id];
        data[v * 4 + 2] = z[id];
        data[v * 4 + 3] = time[id];
    }
    return { data, triangleCount, texHeight, indices: new Int32Array(tris), capStart };
}

/** Convert a loft to a flat-shaded triangle soup compatible with meshToOBJ. */
export function loftToMesh(loft) {
    const { data, triangleCount } = loft;
    const positions = new Float32Array(triangleCount * 9);
    const normals = new Float32Array(triangleCount * 9);
    for (let t = 0; t < triangleCount; t++) {
        for (let v = 0; v < 3; v++) {
            const src = (t * 3 + v) * 4, dst = t * 9 + v * 3;
            positions[dst] = data[src];
            positions[dst + 1] = data[src + 1];
            positions[dst + 2] = data[src + 2];
        }
        const o = t * 9;
        const e1x = positions[o + 3] - positions[o], e1y = positions[o + 4] - positions[o + 1], e1z = positions[o + 5] - positions[o + 2];
        const e2x = positions[o + 6] - positions[o], e2y = positions[o + 7] - positions[o + 1], e2z = positions[o + 8] - positions[o + 2];
        let nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl; ny /= nl; nz /= nl;
        for (let v = 0; v < 3; v++) {
            normals[o + v * 3] = nx;
            normals[o + v * 3 + 1] = ny;
            normals[o + v * 3 + 2] = nz;
        }
    }
    return { positions, normals, triangleCount };
}
