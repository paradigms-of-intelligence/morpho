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

import { parse } from './parser.js';
import { compileModule, evaluateSignals, CELL_TYPES, TISSUE_TYPES } from './compiler.js';
import { Grower } from './grower.js';
import { clamp } from './utils.js';
import { marchingCubes, meshToOBJ } from './marching_cubes.js';
import { buildPropagationLoft, loftToMesh, DEFAULT_BRIDGING } from './propagation_loft.js';
import {
    MAX_GL_NODES,
    MAX_GL_LINKS,
    LayoutRenderer,
    packNodes,
    packLinks,
    createLegendOverlay,
    TIMING_CONFIG
} from './layout_renderer.js';

const MIN_ZOOM = 0.05;
const MAX_ZOOM = 100.0;
const BASE_GRID_SCALE = 16.0;
const MAX_AUTOSCALE_ZOOM = 22.0;
const AUTOSCALE_PADDING = 1.125;

// 3D camera constants
const CAM_FOV = Math.PI / 3;          // vertical field of view (60°)
const CAM_MIN_DIST = 2.0;
const CAM_MAX_DIST = 2000.0;
const CAM_PITCH_LIMIT = Math.PI / 2 - 0.05;

// SDF snapshot constants
const SDF_GRID_N = 128;               // volume resolution per axis
const SURFACE_MAX_DISTANCE = 8.0;     // must match the distance slider max
const SDF_MAX_EDGES = 4096;           // cap edges baked into the volume

// --- Minimal column-major mat4 helpers (WebGL layout) ---
function mat4Perspective(fovy, aspect, near, far) {
    const f = 1.0 / Math.tan(fovy / 2);
    const nf = 1.0 / (near - far);
    return new Float32Array([
        f / aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, (far + near) * nf, -1,
        0, 0, 2 * far * near * nf, 0
    ]);
}

function mat4LookAt(eye, center, up) {
    let zx = eye[0] - center[0], zy = eye[1] - center[1], zz = eye[2] - center[2];
    let zl = Math.hypot(zx, zy, zz) || 1; zx /= zl; zy /= zl; zz /= zl;
    let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
    let xl = Math.hypot(xx, xy, xz) || 1; xx /= xl; xy /= xl; xz /= xl;
    const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    return new Float32Array([
        xx, yx, zx, 0,
        xy, yy, zy, 0,
        xz, yz, zz, 0,
        -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
        -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
        -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
        1
    ]);
}

function mat4Multiply(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
        for (let r = 0; r < 4; r++) {
            out[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
        }
    }
    return out;
}

export class MorphoViewer {
    constructor(options = {}) {
        this.container = options.container || document.body;
        this.designName = options.design || 'ripple_adder';
        this.designInputs = options.inputs || [16, 16, 1];
        this.visibility = options.visibility || 'both';
        this.autoExpandSpeed = options.autoExpandSpeed !== undefined ? options.autoExpandSpeed : 40;
        this.interactive = options.interactive !== undefined ? options.interactive : true;
        this.hover = options.hover !== undefined ? options.hover : true;
        this.method = options.method || 'bfs';
        this.autoscale = options.autoscale !== undefined ? options.autoscale : false;
        this.colorEdgesByDepth = options.colorEdgesByDepth !== undefined ? options.colorEdgesByDepth : true;
        this.userInteracted = false;

        // Callbacks
        this.onGrowthComplete = options.onGrowthComplete || null;
        this.onCellAdded = options.onCellAdded || null;
        this.onActiveCellChanged = options.onActiveCellChanged || null;

        // Internal State
        this.graph = null;
        this.grower = null;
        this.code = "";
        
        this.isRunning = true;
        this.isAutoExpanding = options.autoExpand || false;
        this.lastFrameTime = 0;
        this.loopRunning = false;
        this.expansionsPending = 0;
        
        this.smoothedX = new Float32Array(0);
        this.smoothedY = new Float32Array(0);
        this.smoothedZ = new Float32Array(0);
        this.initializedCount = 0;

        // 3D mode + orbit camera state
        this.is3D = options.is3D || false;
        this.camYaw = 0.6;
        this.camPitch = 0.5;
        this.camDist = 40.0;
        this.camTarget = [0, 0, 0];
        this._viewProj = new Float32Array(16);
        this._camPos = [0, 0, 1];
        this._camRight = [1, 0, 0];
        this._camUp = [0, 1, 0];
        this._camReady = false;

        // Surface visualization. Two strategies:
        //  'sdf'  - equidistant shell around graph edges (snapshot SDF volume)
        //  'loft' - propagation-frontier loft: triangles between sibling edges,
        //           tracking the live layout, with the graph embedded in it
        this.surfaceEnabled = options.surface || false;
        this.surfaceStrategy = options.surfaceStrategy || 'sdf';
        this.surfaceDistance = options.surfaceDistance !== undefined ? options.surfaceDistance : 2.0;
        this.surfaceOpacity = options.surfaceOpacity !== undefined ? options.surfaceOpacity : 0.5;
        this.sdfVolume = null;
        this._sdfNeedsUpload = false;
        this._pendingBakeFrames = 0;
        this.loft = null;
        this._loftNeedsUpload = false;
        // Hole-patching threshold for the loft; 1 = triangle fans only.
        this.loftBridging = options.loftBridging !== undefined ? options.loftBridging : DEFAULT_BRIDGING;

        this.activeCellId = null;
        this.activeDescendants = new Set();
        
        // Simulation / Signal Propagation State
        this.simActive = false;
        this.simTime = 0.0;
        this.tStep = options.tStep !== undefined ? options.tStep : TIMING_CONFIG.defaultTStep;
        this.maxDepth = 0.0;
        this.inputValues = [];
        this.signalValues = new Uint8Array(0);

        // Pan/Zoom State
        this.initPanX = options.panX || 0;
        this.initPanY = options.panY || 0;
        this.initZoom = options.zoom || 1.0;

        this.panX = this.initPanX;
        this.panY = this.initPanY;
        this.zoom = this.initZoom;

        this.nodesData = new Float32Array(MAX_GL_NODES * 12);
        this.linksData = new Float32Array(MAX_GL_LINKS * 12);
        this.glNodeCount = 0;
        this.glLinkCount = 0;
        this.needsTextureUpdate = true;
        this.needsTextureUpload = true;
        this.viewerId = Math.random().toString(36).substring(2, 9);

        // DOM elements
        this.canvas = null;
        this.tooltip = null;

        this._boundLoop = this.loop.bind(this);
        this._setupDOM();
    }

    _setupDOM() {
        if (window.getComputedStyle(this.container).position === 'static') {
            this.container.style.position = 'relative';
        }

        this.canvas = document.createElement('canvas');
        this.canvas.style.position = 'absolute';
        this.canvas.style.top = '0';
        this.canvas.style.left = '0';
        this.canvas.style.width = '100%';
        this.canvas.style.height = '100%';
        if (this.interactive) {
            this.canvas.style.cursor = 'grab';
            this.canvas.style.touchAction = 'none';
        }
        this.container.appendChild(this.canvas);

        this.tooltip = document.createElement('div');
        this.tooltip.id = 'node-tooltip'; // styled in style.css; shown via .visible
        this.container.appendChild(this.tooltip);

        this.renderer = new LayoutRenderer(this.canvas);

        if (this.interactive) {
            this._setupEvents();
        }
    }

    _zoomAt(mx, my, factor) {
        const cx = this.canvas.clientWidth / 2, cy = this.canvas.clientHeight / 2;
        const oldScale = BASE_GRID_SCALE * this.zoom;
        const wx = (mx - (cx + this.panX)) / oldScale;
        const wy = (my - (cy + this.panY)) / oldScale;

        this.zoom = clamp(this.zoom * factor, MIN_ZOOM, MAX_ZOOM);

        const newScale = BASE_GRID_SCALE * this.zoom;
        this.panX = mx - cx - wx * newScale;
        this.panY = my - cy - wy * newScale;
    }

    // Pick the front-most node whose screen-space disk covers the cursor.
    _pick3D(mx, my) {
        const M = this._viewProj;
        const W = this.canvas.clientWidth;
        const H = this.canvas.clientHeight;
        const cam = this._camPos;
        let best = -1;
        let bestCamDist = Infinity;
        for (let i = 0; i < this.graph.cell.count; i++) {
            if (this.graph.cell.active[i] !== 1) continue;
            const x = this.smoothedX[i], y = this.smoothedY[i], z = this.smoothedZ[i];
            const cw = M[3] * x + M[7] * y + M[11] * z + M[15];
            if (cw <= 0.0001) continue;
            const ndcX = (M[0] * x + M[4] * y + M[8] * z + M[12]) / cw;
            const ndcY = (M[1] * x + M[5] * y + M[9] * z + M[13]) / cw;
            const sx = (ndcX * 0.5 + 0.5) * W;
            const sy = (0.5 - ndcY * 0.5) * H;

            const camDist = Math.hypot(x - cam[0], y - cam[1], z - cam[2]);
            let r = this.grower.layout.node.r[i] || 0.5;
            if (this.graph.cell.name[i] === 'BUF') r *= 0.5;
            const screenR = r * this._pixPerWorld / Math.max(camDist, 0.001);

            const dpx = mx - sx, dpy = my - sy;
            if (dpx * dpx + dpy * dpy <= screenR * screenR && camDist < bestCamDist) {
                bestCamDist = camDist;
                best = i;
            }
        }
        return best;
    }

    _dollyOrZoom(mx, my, factor) {
        if (this.is3D) {
            this.camDist = clamp(this.camDist / factor, CAM_MIN_DIST, CAM_MAX_DIST);
        } else {
            this._zoomAt(mx, my, factor);
        }
    }

    _updateCamera() {
        const w = this.canvas.clientWidth || 1;
        const h = this.canvas.clientHeight || 1;
        const aspect = w / h;

        const cp = Math.cos(this.camPitch), sp = Math.sin(this.camPitch);
        const cy = Math.cos(this.camYaw), sy = Math.sin(this.camYaw);
        const dir = [cp * sy, sp, cp * cy]; // eye offset direction from target
        const t = this.camTarget;
        const eye = [t[0] + dir[0] * this.camDist, t[1] + dir[1] * this.camDist, t[2] + dir[2] * this.camDist];

        const radius = this._boundingRadius || this.camDist * 0.5;
        const near = Math.max(0.05, this.camDist - radius * 1.5);
        const far = this.camDist + radius * 2.0 + 10.0;

        const proj = mat4Perspective(CAM_FOV, aspect, near, far);
        const view = mat4LookAt(eye, t, [0, 1, 0]);
        this._viewProj = mat4Multiply(proj, view);
        this._camPos = eye;

        // Derive the camera basis from the view matrix itself so raymarched rays
        // stay perfectly consistent with the matrix used to project nodes/edges.
        this._camRight = [view[0], view[4], view[8]];
        this._camUp = [view[1], view[5], view[9]];
        this._camForward = [-view[2], -view[6], -view[10]];
        this._aspect = aspect;
        this._tanHalfFov = Math.tan(CAM_FOV / 2);
        this._pixPerWorld = (h * 0.5) / Math.tan(CAM_FOV / 2);
        this._fog = [Math.max(0.1, this.camDist - radius), this.camDist + radius * 1.4];
        this._sdfTMax = this.camDist + radius * 2.0 + 10.0;
        this._camReady = true;
    }

    _setupEvents() {
        const canvas = this.canvas;
        let dragMode = null; // 'pan' | 'zoom' | 'pinch'
        let lastX = 0, lastY = 0;
        let zoomAnchor = { x: 0, y: 0 };
        let startDist = 0, startZoom = 1;
        let pinchWorld = { x: 0, y: 0 };

        const pointers = new Map();

        this._pointerDown = (e) => {
            pointers.set(e.pointerId, e);
            canvas.setPointerCapture(e.pointerId);
            this.userInteracted = true;
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left, my = e.clientY - rect.top;

            if (pointers.size === 1) {
                dragMode = (e.shiftKey || e.button === 1 || (e.buttons & 4) !== 0) ? 'zoom' : 'pan';
                canvas.style.cursor = dragMode === 'zoom' ? 'ns-resize' : 'grabbing';
                lastX = e.clientX;
                lastY = e.clientY;
                zoomAnchor = { x: mx, y: my };
            } else if (pointers.size === 2) {
                dragMode = 'pinch';
                const pts = Array.from(pointers.values());
                startDist = Math.hypot(pts[0].clientX - pts[1].clientX, pts[0].clientY - pts[1].clientY);
                startZoom = this.zoom;
                const cx = canvas.clientWidth / 2, cy = canvas.clientHeight / 2;
                const pmx = (pts[0].clientX + pts[1].clientX) / 2 - rect.left;
                const pmy = (pts[0].clientY + pts[1].clientY) / 2 - rect.top;
                pinchWorld = { x: (pmx - (cx + this.panX)) / (BASE_GRID_SCALE * this.zoom), y: (pmy - (cy + this.panY)) / (BASE_GRID_SCALE * this.zoom) };
            }
        };

        this._pointerMove = (e) => {
            if (!pointers.has(e.pointerId)) {
                if (pointers.size === 0) this._handleHover(e);
                return;
            }
            pointers.set(e.pointerId, e);

            if (dragMode === 'pan' && pointers.size === 1) {
                const ddx = e.clientX - lastX;
                const ddy = e.clientY - lastY;
                lastX = e.clientX;
                lastY = e.clientY;
                if (this.is3D) {
                    this.camYaw -= ddx * 0.008;
                    this.camPitch = clamp(this.camPitch + ddy * 0.008, -CAM_PITCH_LIMIT, CAM_PITCH_LIMIT);
                } else {
                    this.panX += ddx;
                    this.panY += ddy;
                }
                this.tooltip.classList.remove('visible');
            } else if (dragMode === 'zoom' && pointers.size === 1) {
                const dy = e.clientY - lastY;
                lastY = e.clientY;
                if (dy !== 0) this._dollyOrZoom(zoomAnchor.x, zoomAnchor.y, Math.exp(-dy * 0.008));
                this.tooltip.classList.remove('visible');
            } else if (dragMode === 'pinch' && pointers.size === 2) {
                const pts = Array.from(pointers.values());
                const dist = Math.hypot(pts[0].clientX - pts[1].clientX, pts[0].clientY - pts[1].clientY);
                if (this.is3D) {
                    this.camDist = clamp(this.camDist * (startDist / Math.max(dist, 1)), CAM_MIN_DIST, CAM_MAX_DIST);
                    startDist = dist;
                } else {
                    this.zoom = clamp(startZoom * (dist / startDist), MIN_ZOOM, MAX_ZOOM);
                    const rect = canvas.getBoundingClientRect();
                    const pmx = (pts[0].clientX + pts[1].clientX) / 2 - rect.left;
                    const pmy = (pts[0].clientY + pts[1].clientY) / 2 - rect.top;
                    const cx = canvas.clientWidth / 2, cy = canvas.clientHeight / 2;
                    const scale = BASE_GRID_SCALE * this.zoom;
                    this.panX = pmx - cx - pinchWorld.x * scale;
                    this.panY = pmy - cy - pinchWorld.y * scale;
                }
            }
        };

        this._pointerUp = (e) => {
            pointers.delete(e.pointerId);
            if (pointers.size === 0) {
                dragMode = null;
                canvas.style.cursor = 'grab';
            } else if (pointers.size === 1) {
                const rem = Array.from(pointers.values())[0];
                dragMode = (rem.shiftKey || (rem.buttons & 4) !== 0) ? 'zoom' : 'pan';
                canvas.style.cursor = dragMode === 'zoom' ? 'ns-resize' : 'grabbing';
                lastX = rem.clientX;
                lastY = rem.clientY;
                const rect = canvas.getBoundingClientRect();
                zoomAnchor = { x: rem.clientX - rect.left, y: rem.clientY - rect.top };
            }
        };

        this._wheel = (e) => {
            e.preventDefault();
            this.userInteracted = true;
            const rect = canvas.getBoundingClientRect();
            this._dollyOrZoom(e.clientX - rect.left, e.clientY - rect.top, e.deltaY < 0 ? 1.05 : 0.95);
        };

        this._preventMiddleClick = (e) => { if (e.button === 1) e.preventDefault(); };

        canvas.addEventListener('pointerdown', this._pointerDown);
        window.addEventListener('pointermove', this._pointerMove);
        window.addEventListener('pointerup', this._pointerUp);
        window.addEventListener('pointercancel', this._pointerUp);
        canvas.addEventListener('wheel', this._wheel, { passive: false });
        canvas.addEventListener('mousedown', this._preventMiddleClick);
        canvas.addEventListener('auxclick', this._preventMiddleClick);
    }

    _handleHover(e) {
        if (!this.hover || !this.graph) return;

        const rect = this.canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;

        if (mx < 0 || mx > rect.width || my < 0 || my > rect.height) {
            this.tooltip.classList.remove('visible');
            return;
        }

        let hoveredIdx = -1;
        let minDistance = Infinity;

        if (this.is3D && this._camReady) {
            hoveredIdx = this._pick3D(mx, my);
        } else {
            const cx = this.canvas.clientWidth / 2;
            const cy = this.canvas.clientHeight / 2;
            const scale = BASE_GRID_SCALE * this.zoom;
            const wx = (mx - (cx + this.panX)) / scale;
            const wy = (my - (cy + this.panY)) / scale;

            for (let i = 0; i < this.graph.cell.count; i++) {
                if (this.graph.cell.active[i] !== 1) continue;
                const dx = wx - this.smoothedX[i];
                const dy = wy - this.smoothedY[i];
                const dist = Math.sqrt(dx * dx + dy * dy);
                let r = this.grower.layout.node.r[i] || 0.5;
                if (this.graph.cell.name[i] === 'BUF') {
                    r *= 0.5;
                }
                if (dist <= r && dist < minDistance) {
                    minDistance = dist;
                    hoveredIdx = i;
                }
            }
        }

        if (hoveredIdx !== -1) {
            const name = this.graph.cell.name[hoveredIdx];
            const typeCode = this.graph.cell.type[hoveredIdx];
            const typeName = typeCode === CELL_TYPES.INPUT ? 'INPUT' :
                             typeCode === CELL_TYPES.OUTPUT ? 'OUTPUT' :
                             typeCode === CELL_TYPES.LUT ? 'LUT' :
                             typeCode === CELL_TYPES.TISSUE ? 'TISSUE' : 'MORPHO';
            const parentIdx = this.graph.cell.parent[hoveredIdx];

            const inputCount = this.graph.cell.inputCount[hoveredIdx];
            const outputCount = this.graph.cell.outputCount[hoveredIdx];

            const inputNets = [];
            const pinStart = this.graph.cell.pinStart[hoveredIdx];
            for (let j = 0; j < inputCount; j++) {
                inputNets.push(this.graph.pin.net[pinStart + j]);
            }

            const outputNets = [];
            const netStart = this.graph.cell.netStart[hoveredIdx];
            if (netStart !== -1) {
                for (let j = 0; j < outputCount; j++) {
                    outputNets.push(netStart + j);
                }
            }

            let html = `
                <div class="tooltip-title">
                    <span>${name || 'Unnamed Cell'}</span>
                    <span class="tooltip-type">${typeName}</span>
                </div>
                <div class="tooltip-row">
                    <span class="tooltip-label">Cell Index</span>
                    <span>#${hoveredIdx}</span>
                </div>
            `;

            if (parentIdx !== -1) {
                const chain = [];
                let curr = parentIdx;
                while (curr !== -1) {
                    chain.push(curr);
                    curr = this.graph.cell.parent[curr];
                }
                const collapsedNames = [];
                for (const pIdx of chain) {
                    const pName = this.graph.cell.name[pIdx] || 'Unnamed';
                    if (collapsedNames.length === 0 || collapsedNames[collapsedNames.length - 1] !== pName) {
                        collapsedNames.push(pName);
                    }
                }
                collapsedNames.reverse();
                
                const chainHTML = collapsedNames.map((pName, i) => {
                    const suffix = (i === collapsedNames.length - 1) ? ` (#${parentIdx})` : '';
                    const color = i === collapsedNames.length - 1 ? '#e2e8f0' : '#8492a6';
                    const bullet = i === 0 ? '' : '↳ ';
                    return `<div class="tooltip-parent-item" style="padding-left: ${i * 10}px; color: ${color};">${bullet}${pName}${suffix}</div>`;
                }).join('');
                
                html += `
                    <div class="tooltip-parent-section">
                        <div class="tooltip-parent-label">Parent Chain</div>
                        <div class="tooltip-parent-list">${chainHTML}</div>
                    </div>
                `;
            }

            html += `<div class="tooltip-divider"></div>`;

            html += `
                <div class="tooltip-row">
                    <span class="tooltip-label">Inputs (${inputCount})</span>
                    <span>[${inputNets.join(', ')}]</span>
                </div>
                <div class="tooltip-row">
                    <span class="tooltip-label">Outputs (${outputCount})</span>
                    <span>[${outputNets.join(', ')}]</span>
                </div>
            `;

            if (typeCode === CELL_TYPES.LUT) {
                const lutValue = this.graph.cell.lutValue[hoveredIdx];
                html += `
                    <div class="tooltip-row">
                        <span class="tooltip-label">LUT Value</span>
                        <span>0x${lutValue.toString(16).toUpperCase()}</span>
                    </div>
                `;
            } else if (typeCode === CELL_TYPES.TISSUE) {
                const tissueType = this.graph.cell.tissueType[hoveredIdx];
                const tissueName = tissueType === TISSUE_TYPES.HARD ? 'Hard' : 'Muscle';
                let state = 'Signal-independent';
                if (tissueType === TISSUE_TYPES.MUSCLE) {
                    const inputNet = this.graph.pin.net[pinStart];
                    state = inputNet >= 0 && this.signalValues[inputNet] === 1 ?
                        'Contracted (HI)' : 'Relaxed (LO)';
                }
                html += `
                    <div class="tooltip-row">
                        <span class="tooltip-label">Tissue</span>
                        <span>${tissueName}</span>
                    </div>
                    <div class="tooltip-row">
                        <span class="tooltip-label">State</span>
                        <span>${state}</span>
                    </div>
                `;
            }

            this.tooltip.innerHTML = html;
            this.tooltip.classList.add('visible');

            const tooltipWidth = this.tooltip.offsetWidth || 220;
            const tooltipHeight = this.tooltip.offsetHeight || 150;
            
            let left = mx + 15;
            let top = my + 15;
            
            if (left + tooltipWidth > rect.width) {
                left = mx - tooltipWidth - 15;
            }
            if (top + tooltipHeight > rect.height) {
                top = my - tooltipHeight - 15;
            }
            
            this.tooltip.style.left = `${left}px`;
            this.tooltip.style.top = `${top}px`;
        } else {
            this.tooltip.classList.remove('visible');
        }
    }

    init(code) {
        this.code = code;
        const ast = parse(code);
        const { createRoot } = compileModule(ast, this.designName, this.designInputs, true, 4);

        this.graph = createRoot();
        this.grower = new Grower(this.graph, true);
        this.inputValues = this.graph.inputSignature.map(width => new Uint8Array(width));
        this._refreshSignals();

        this.smoothedX = new Float32Array(this.graph.cell.capacity);
        this.smoothedY = new Float32Array(this.graph.cell.capacity);
        this.smoothedZ = new Float32Array(this.graph.cell.capacity);
        this.initializedCount = 0;
        this._legendKey = null;

        this.grower.layout.is3D = this.is3D;

        this.activeCellId = null;
        this.activeDescendants.clear();

        if (this.onCellAdded) {
            for (let i = 0; i < this.graph.cell.count; i++) {
                this.onCellAdded(i, this.graph.cell.name[i], this.graph.cell.parent[i]);
            }
        }

        this.startLoop();
    }

    startLoop() {
        if (!this.loopRunning && this.graph) {
            this.loopRunning = true;
            this.lastFrameTime = performance.now();
            requestAnimationFrame(this._boundLoop);
        }
    }

    stopLoop() {
        this.loopRunning = false;
    }

    setDesign(designName, designInputs, method) {
        this.designName = designName;
        this.designInputs = designInputs;
        if (method) this.method = method;
        
        this.stopAutoExpand();
        this.stopSimulation();
        
        this.panX = this.initPanX;
        this.panY = this.initPanY;
        this.zoom = this.initZoom;
        this.userInteracted = false;
        
        if (this.code) this.init(this.code);
    }

    reset() {
        this.simActive = false;
        this.simTime = 0.0;
        if (this.code) this.init(this.code);
    }

    isFullyExpanded() {
        return this.grower ? this.grower.isFullyExpanded() : true;
    }

    stepExpand() {
        const firstIdx = this.graph.cell.count;
        const expanded = this.grower.expand(this.method);
        if (expanded) {
            this._refreshSignals();
            this.needsTextureUpdate = true;
            this._notifyNewCells(firstIdx);
        }
        return expanded;
    }

    getLogicalInputs() {
        if (!this.graph) return [];
        return this.graph.inputNames.map((name, portIdx) => ({
            name,
            values: Array.from(this.inputValues[portIdx] || [])
        }));
    }

    setInputValue(portIdx, bitIdx, value) {
        const port = this.inputValues[portIdx];
        if (!port || bitIdx < 0 || bitIdx >= port.length) return false;
        port[bitIdx] = value ? 1 : 0;
        this._refreshSignals();
        this.needsTextureUpdate = true;
        return true;
    }

    setInputPortValue(portIdx, value) {
        const port = this.inputValues[portIdx];
        if (!port) return false;
        port.fill(value ? 1 : 0);
        this._refreshSignals();
        this.needsTextureUpdate = true;
        return true;
    }

    setMuscleContraction(amount) {
        if (!this.grower) return;
        this.grower.layout.setMuscleContraction(amount);
    }

    _refreshSignals() {
        if (!this.graph) return;
        this.signalValues = evaluateSignals(this.graph, this.inputValues);
        if (this.grower) this.grower.layout.setSignalValues(this.signalValues);
    }

    _notifyNewCells(startIdx) {
        if (!this.onCellAdded) return;
        const count = this.graph.cell.count;
        for (let i = startIdx; i < count; i++) {
            this.onCellAdded(i, this.graph.cell.name[i], this.graph.cell.parent[i]);
        }
    }

    startAutoExpand(speed) {
        if (speed !== undefined) this.autoExpandSpeed = speed;
        this.isAutoExpanding = true;
    }

    stopAutoExpand() {
        this.isAutoExpanding = false;
        this.expansionsPending = 0;
    }

    // Recompute signal arrival times and the max logic depth of the graph
    _refreshDepth() {
        this.graph.updateTimes();
        let maxT = 0;
        for (let i = 0; i < this.graph.cell.count; i++) {
            if (this.graph.cell.active[i] === 1 && this.graph.cell.lastTime[i] > maxT) {
                maxT = this.graph.cell.lastTime[i];
            }
        }
        this.maxDepth = maxT;
        this.needsTextureUpdate = true;
    }

    startSimulation() {
        this._refreshDepth();
        this.simTime = -TIMING_CONFIG.pauseDuration - TIMING_CONFIG.fadeDuration;
        this.simActive = true;
    }

    stopSimulation() {
        this.simActive = false;
        this.simTime = 0.0;
    }

    setActiveCell(cellId) {
        this.activeCellId = cellId;
        this.activeDescendants.clear();
        if (cellId !== null) {
            this.activeDescendants.add(cellId);
            for (let i = cellId + 1; i < this.graph.cell.count; i++) {
                if (this.activeDescendants.has(this.graph.cell.parent[i])) {
                    this.activeDescendants.add(i);
                }
            }
        }
        this.needsTextureUpdate = true;
        if (this.onActiveCellChanged) {
            this.onActiveCellChanged(cellId);
        }
    }

    set3D(enabled) {
        enabled = !!enabled;
        if (enabled === this.is3D) return;
        this.is3D = enabled;
        if (this.grower) this.grower.layout.is3D = enabled;

        if (enabled && this.graph) {
            // A relaxed 2D sheet has no energy to inflate on its own, so re-seed the
            // active nodes into a compact 3D cloud and let the force sim bloom it out.
            const node = this.grower.layout.node;
            let activeCount = 0;
            for (let i = 0; i < this.graph.cell.count; i++) {
                if (this.graph.cell.active[i] === 1) activeCount++;
            }
            const spread = Math.max(2.0, Math.cbrt(Math.max(activeCount, 1)) * 1.5);
            for (let i = 0; i < this.graph.cell.count; i++) {
                if (this.graph.cell.active[i] !== 1) continue;
                node.x[i] = (Math.random() - 0.5) * 2 * spread;
                node.y[i] = (Math.random() - 0.5) * 2 * spread;
                node.z[i] = (Math.random() - 0.5) * 2 * spread;
                node.vx[i] = node.vy[i] = node.vz[i] = 0;
                this.smoothedX[i] = node.x[i];
                this.smoothedY[i] = node.y[i];
                this.smoothedZ[i] = node.z[i];
            }
            this.camYaw = 0.6;
            this.camPitch = 0.5;
            this.userInteracted = false;
            this._updateCamera();
        }
        this.needsTextureUpdate = true;
    }

    setSurface(enabled) {
        this.surfaceEnabled = !!enabled;
        if (!this.surfaceEnabled) { this.needsTextureUpdate = true; return; }
        // Both surface strategies live in 3D space.
        if (!this.is3D) {
            // Switching to 3D re-seeds a compact cloud; defer the SDF snapshot so
            // the layout can bloom into shape before we freeze it. The loft tracks
            // the layout every frame and needs no bake.
            this.set3D(true);
            if (this.surfaceStrategy === 'sdf') this._pendingBakeFrames = 120;
        } else if (this.surfaceStrategy === 'sdf') {
            this.bakeSurface();
        }
        this.needsTextureUpdate = true;
    }

    setSurfaceStrategy(strategy) {
        if (strategy === this.surfaceStrategy) return;
        this.surfaceStrategy = strategy;
        if (this.surfaceEnabled && strategy === 'sdf' && this.is3D && !this._pendingBakeFrames) {
            this.bakeSurface();
        }
        this.needsTextureUpdate = true;
    }

    // Axis-aligned bounds over active nodes (using the displayed smoothed positions).
    _activeBounds() {
        const active = this.graph.cell.active;
        const sx = this.smoothedX, sy = this.smoothedY, sz = this.smoothedZ;
        let minX = Infinity, minY = Infinity, minZ = Infinity;
        let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
        let n = 0;
        for (let i = 0; i < this.graph.cell.count; i++) {
            if (active[i] !== 1) continue;
            minX = Math.min(minX, sx[i]); maxX = Math.max(maxX, sx[i]);
            minY = Math.min(minY, sy[i]); maxY = Math.max(maxY, sy[i]);
            minZ = Math.min(minZ, sz[i]); maxZ = Math.max(maxZ, sz[i]);
            n++;
        }
        return n === 0 ? null : { minX, minY, minZ, maxX, maxY, maxZ, n };
    }

    // Invoke fn(ax,ay,az, bx,by,bz) for each active edge segment (driver -> terminal).
    _forEachActiveEdge(fn) {
        const graph = this.graph, active = graph.cell.active;
        const sx = this.smoothedX, sy = this.smoothedY, sz = this.smoothedZ;
        let edges = 0;
        for (let netIdx = 0; netIdx < graph.net.count; netIdx++) {
            const driver = graph.net.driverCell[netIdx];
            if (driver === -1 || active[driver] === 0) continue;
            const ax = sx[driver], ay = sy[driver], az = sz[driver];
            for (const pinIdx of graph.getNetPins(netIdx)) {
                const terminal = graph.pin.cell[pinIdx];
                if (terminal === -1 || active[terminal] === 0 || terminal === driver) continue;
                fn(ax, ay, az, sx[terminal], sy[terminal], sz[terminal]);
                if (++edges >= SDF_MAX_EDGES) return;
            }
        }
    }

    // Bake a snapshot signed-distance volume of the current edge layout. The volume
    // is sampled cheaply while raymarching, so per-frame cost no longer scales with
    // edge count. Changing the distance slider does NOT require re-baking; moving the
    // graph does (call this again to refresh the snapshot).
    bakeSurface() {
        if (!this.graph) return;
        const N = SDF_GRID_N;
        const b = this._activeBounds();
        if (!b) { this.sdfVolume = null; return; }
        const { minX, minY, minZ, maxX, maxY, maxZ } = b;

        const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2, cz = (minZ + maxZ) / 2;
        const extent = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1.0);
        // Pad the domain by the max iso distance so the slider works without re-baking.
        const cutoff = SURFACE_MAX_DISTANCE + 2.0;
        const half = extent / 2 + cutoff + 1.0;
        const cube = 2 * half;
        const cell = cube / (N - 1);
        const invCell = 1 / cell;
        const origin = [cx - half, cy - half, cz - half];

        const tiles = Math.ceil(Math.sqrt(N));
        const tilesY = Math.ceil(N / tiles);
        const W = tiles * N, H = tilesY * N;
        // Far field initialised to `cutoff`: a valid lower bound (true distance is
        // larger out there), which keeps sphere-tracing safe while we only compute
        // exact distances in a band around each edge.
        const data = new Float32Array(W * H).fill(cutoff);

        const voxelIndex = (x, y, z) => {
            const tx = z % tiles;
            const ty = (z / tiles) | 0;
            return (ty * N + y) * W + (tx * N + x);
        };

        const stampSegment = (ax, ay, az, bx, by, bz) => {
            const i0 = Math.max(0, Math.floor((Math.min(ax, bx) - origin[0] - cutoff) * invCell));
            const i1 = Math.min(N - 1, Math.ceil((Math.max(ax, bx) - origin[0] + cutoff) * invCell));
            const j0 = Math.max(0, Math.floor((Math.min(ay, by) - origin[1] - cutoff) * invCell));
            const j1 = Math.min(N - 1, Math.ceil((Math.max(ay, by) - origin[1] + cutoff) * invCell));
            const k0 = Math.max(0, Math.floor((Math.min(az, bz) - origin[2] - cutoff) * invCell));
            const k1 = Math.min(N - 1, Math.ceil((Math.max(az, bz) - origin[2] + cutoff) * invCell));

            const ex = bx - ax, ey = by - ay, ez = bz - az;
            const ee = ex * ex + ey * ey + ez * ez || 1e-6;

            for (let k = k0; k <= k1; k++) {
                const wz = origin[2] + k * cell;
                for (let j = j0; j <= j1; j++) {
                    const wy = origin[1] + j * cell;
                    for (let i = i0; i <= i1; i++) {
                        const wx = origin[0] + i * cell;
                        const px = wx - ax, py = wy - ay, pz = wz - az;
                        let h = (px * ex + py * ey + pz * ez) / ee;
                        h = h < 0 ? 0 : (h > 1 ? 1 : h);
                        const dx = px - ex * h, dy = py - ey * h, dz = pz - ez * h;
                        const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
                        const idx = voxelIndex(i, j, k);
                        if (d < data[idx]) data[idx] = d;
                    }
                }
            }
        };

        this._forEachActiveEdge(stampSegment);

        this.sdfVolume = { data, W, H, N, tiles, origin, cell, version: (this._sdfVolVersion = (this._sdfVolVersion || 0) + 1) };
        this._sdfNeedsUpload = true;
        this.needsTextureUpdate = true;
    }

    // Export the active surface strategy as Wavefront OBJ text. The loft mesh is
    // exact (its vertices are the graph nodes). The SDF shell is extracted via
    // marching cubes; `resolution` is the number of cells per axis of the
    // extraction grid, which is independent of the display volume, so exports
    // can be far higher resolution.
    exportSurfaceMesh(resolution = 96) {
        if (!this.graph) return null;
        if (this.surfaceStrategy === 'loft') {
            const mesh = loftToMesh(buildPropagationLoft(this.graph, this.smoothedX, this.smoothedY, this.smoothedZ, this.loftBridging));
            if (mesh.triangleCount === 0) return null;
            return { obj: meshToOBJ(mesh, 'morpho_loft'), triangleCount: mesh.triangleCount, resolution: 0 };
        }
        const res = Math.max(8, Math.min(512, Math.round(resolution)));
        const b = this._activeBounds();
        if (!b) return null;
        const { minX, minY, minZ, maxX, maxY, maxZ } = b;

        const iso = this.surfaceDistance;
        const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2, cz = (minZ + maxZ) / 2;
        const extent = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1.0);
        // Pad enough that the whole iso shell (plus a margin for smooth normals)
        // fits inside the grid with room to close off at the domain edges.
        const pad = iso + 3.0;
        const half = extent / 2 + pad;
        const cube = 2 * half;
        const nx = res + 1;            // corner count per axis
        const cell = cube / res;
        const invCell = 1 / cell;
        const origin = [cx - half, cy - half, cz - half];

        // Compute exact distance-to-nearest-edge in a band around the surface. The
        // far field is left at `cutoff` (> iso) so untouched corners read as outside.
        const cutoff = iso + 3 * cell;
        const field = new Float32Array(nx * nx * nx).fill(cutoff);
        const idx = (i, j, k) => (k * nx + j) * nx + i;

        const stampSegment = (ax, ay, az, bx, by, bz) => {
            const i0 = Math.max(0, Math.floor((Math.min(ax, bx) - origin[0] - cutoff) * invCell));
            const i1 = Math.min(nx - 1, Math.ceil((Math.max(ax, bx) - origin[0] + cutoff) * invCell));
            const j0 = Math.max(0, Math.floor((Math.min(ay, by) - origin[1] - cutoff) * invCell));
            const j1 = Math.min(nx - 1, Math.ceil((Math.max(ay, by) - origin[1] + cutoff) * invCell));
            const k0 = Math.max(0, Math.floor((Math.min(az, bz) - origin[2] - cutoff) * invCell));
            const k1 = Math.min(nx - 1, Math.ceil((Math.max(az, bz) - origin[2] + cutoff) * invCell));

            const ex = bx - ax, ey = by - ay, ez = bz - az;
            const ee = ex * ex + ey * ey + ez * ez || 1e-6;

            for (let k = k0; k <= k1; k++) {
                const wz = origin[2] + k * cell;
                for (let j = j0; j <= j1; j++) {
                    const wy = origin[1] + j * cell;
                    for (let i = i0; i <= i1; i++) {
                        const wx = origin[0] + i * cell;
                        const px = wx - ax, py = wy - ay, pz = wz - az;
                        let h = (px * ex + py * ey + pz * ez) / ee;
                        h = h < 0 ? 0 : (h > 1 ? 1 : h);
                        const dx = px - ex * h, dy = py - ey * h, dz = pz - ez * h;
                        const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
                        const vi = idx(i, j, k);
                        if (d < field[vi]) field[vi] = d;
                    }
                }
            }
        };

        this._forEachActiveEdge(stampSegment);

        const mesh = marchingCubes(field, nx, nx, nx, iso, origin, cell);
        return { obj: meshToOBJ(mesh), triangleCount: mesh.triangleCount, resolution: res };
    }

    resize() {
        const dpr = window.devicePixelRatio || 1;
        const w = Math.floor(this.canvas.clientWidth * dpr);
        const h = Math.floor(this.canvas.clientHeight * dpr);
        if (this.canvas.width !== w || this.canvas.height !== h) {
            this.canvas.width = w;
            this.canvas.height = h;
        }
    }

    loop(timestamp) {
        if (!this.loopRunning) return;
        if (!this.graph) {
            this.loopRunning = false;
            return;
        }
        this.resize();

        const dt = Math.min((timestamp - this.lastFrameTime) / 1000, 0.1);
        this.lastFrameTime = timestamp;

        if (this.isAutoExpanding && this.isRunning) {
            this.expansionsPending += this.autoExpandSpeed * dt * this.graph.cell.count / 100.0;
            while (this.expansionsPending >= 1) {
                this.expansionsPending -= 1;
                if (!this.stepExpand()) {
                    this.isAutoExpanding = false;
                    this.expansionsPending = 0;
                    if (this.onGrowthComplete) this.onGrowthComplete();
                    break;
                }
            }
        }

        if (this.isRunning) {
            this.grower.relaxLayout(2);
            this.needsTextureUpdate = true;
        }

        if (this.graph.cell.capacity > this.smoothedX.length) {
            const newX = new Float32Array(this.graph.cell.capacity);
            const newY = new Float32Array(this.graph.cell.capacity);
            const newZ = new Float32Array(this.graph.cell.capacity);
            newX.set(this.smoothedX);
            newY.set(this.smoothedY);
            newZ.set(this.smoothedZ);
            this.smoothedX = newX;
            this.smoothedY = newY;
            this.smoothedZ = newZ;
        }

        if (this.initializedCount < this.graph.cell.count) {
            this._refreshDepth();
        }
        const nodeZ = this.grower.layout.node.z;
        for (let i = this.initializedCount; i < this.graph.cell.count; i++) {
            const parent = this.graph.cell.parent[i];
            if (parent !== -1 && parent < this.initializedCount) {
                this.smoothedX[i] = this.smoothedX[parent];
                this.smoothedY[i] = this.smoothedY[parent];
                this.smoothedZ[i] = this.smoothedZ[parent];
            } else {
                this.smoothedX[i] = this.grower.layout.node.x[i];
                this.smoothedY[i] = this.grower.layout.node.y[i];
                this.smoothedZ[i] = nodeZ[i];
            }
        }
        this.initializedCount = this.graph.cell.count;

        const easing = 0.1;
        let anyNodeMoved = false;
        let xMin = Infinity, xMax = -Infinity;
        let yMin = Infinity, yMax = -Infinity;
        let zMin = Infinity, zMax = -Infinity;
        let activeCount = 0;

        for (let i = 0; i < this.graph.cell.count; i++) {
            if (this.graph.cell.active[i] === 0) continue;
            const tx = this.grower.layout.node.x[i];
            const ty = this.grower.layout.node.y[i];
            const tz = nodeZ[i];
            const dx = tx - this.smoothedX[i];
            const dy = ty - this.smoothedY[i];
            const dz = tz - this.smoothedZ[i];
            if (Math.abs(dx) > 0.005 || Math.abs(dy) > 0.005 || Math.abs(dz) > 0.005) {
                anyNodeMoved = true;
            }
            this.smoothedX[i] += dx * easing;
            this.smoothedY[i] += dy * easing;
            this.smoothedZ[i] += dz * easing;

            const px = this.smoothedX[i];
            const py = this.smoothedY[i];
            const pz = this.smoothedZ[i];
            xMin = Math.min(xMin, px);
            xMax = Math.max(xMax, px);
            yMin = Math.min(yMin, py);
            yMax = Math.max(yMax, py);
            zMin = Math.min(zMin, pz);
            zMax = Math.max(zMax, pz);
            activeCount++;
        }

        if (this.is3D && activeCount > 0) {
            // Keep the orbit target on the graph centroid; ease toward a fitting distance.
            const cx3 = (xMin + xMax) / 2, cy3 = (yMin + yMax) / 2, cz3 = (zMin + zMax) / 2;
            this.camTarget[0] += (cx3 - this.camTarget[0]) * 0.1;
            this.camTarget[1] += (cy3 - this.camTarget[1]) * 0.1;
            this.camTarget[2] += (cz3 - this.camTarget[2]) * 0.1;

            const radius = 0.5 * Math.hypot(xMax - xMin, yMax - yMin, zMax - zMin);
            this._boundingRadius = radius;
            if (this.autoscale && !this.userInteracted && radius > 0) {
                const fitDist = clamp((radius * AUTOSCALE_PADDING) / Math.sin(CAM_FOV / 2), CAM_MIN_DIST, CAM_MAX_DIST);
                this.camDist += (fitDist - this.camDist) * 0.1;
            }
            this._updateCamera();
        } else if (this.autoscale && !this.userInteracted && activeCount > 0) {
            const graphW = xMax - xMin;
            const graphH = yMax - yMin;
            const fitW = this.canvas.clientWidth - 80;
            const fitY = this.initPanY < 0 ? 145 : 80;
            const fitH = this.canvas.clientHeight - fitY;

            if (graphW > 0 && graphH > 0 && fitW > 0 && fitH > 0) {
                const targetZoom = clamp(Math.min(fitW / graphW, fitH / graphH) / (BASE_GRID_SCALE * AUTOSCALE_PADDING), MIN_ZOOM, MAX_AUTOSCALE_ZOOM);
                this.zoom += (targetZoom - this.zoom) * 0.1;
            }
        }

        if (this._pendingBakeFrames > 0 && --this._pendingBakeFrames === 0) {
            this.bakeSurface();
        }

        if (this.simActive && this.isRunning) {
            this.simTime += dt;
            if (this.simTime > this.maxDepth * this.tStep) {
                this.simTime = -TIMING_CONFIG.pauseDuration - TIMING_CONFIG.fadeDuration;
            }
        }

        if (this.needsTextureUpdate || anyNodeMoved) {
            this._updateWebGLBuffers();
            this.needsTextureUpdate = false;
        }

        this._renderWebGL();
        requestAnimationFrame(this._boundLoop);
    }

    _updateWebGLBuffers() {
        const zArr = this.is3D ? this.smoothedZ : null;
        // The loft is cheap to rebuild (one fan sort per branching node), so it
        // follows the live layout instead of requiring a snapshot like the SDF.
        if (this.surfaceEnabled && this.surfaceStrategy === 'loft' && this.is3D) {
            this.loft = buildPropagationLoft(this.graph, this.smoothedX, this.smoothedY, this.smoothedZ, this.loftBridging);
            this._loftNeedsUpload = true;
        }
        this.glNodeCount = packNodes(
            this.graph,
            this.grower.layout.node.r,
            this.smoothedX,
            this.smoothedY,
            this.activeCellId,
            this.activeDescendants,
            this.nodesData,
            zArr,
            this.signalValues
        );
        this.glLinkCount = packLinks(
            this.graph,
            this.smoothedX,
            this.smoothedY,
            this.activeCellId,
            this.activeDescendants,
            this.linksData,
            zArr
        );
        // Legend contents only change when the graph grows or visibility flips —
        // skip the HTML rebuild on pure layout/simulation frames.
        const legendKey = `${this.graph.cell.count}|${this.visibility}`;
        if (legendKey !== this._legendKey) {
            this._legendKey = legendKey;
            createLegendOverlay(this.container, this.graph, false, this.visibility === 'wires');
        }
        this.needsTextureUpload = true;
    }

    _renderWebGL() {
        const cx = this.canvas.clientWidth / 2;
        const cy = this.canvas.clientHeight / 2;
        const scale = BASE_GRID_SCALE * this.zoom;

        const logDist = Math.log(80 / scale) / Math.log(10);
        const k = Math.floor(logDist);
        const fWeight = logDist - k;
        const step0 = Math.pow(10, k);

        const xMin = (0 - (cx + this.panX)) / scale;
        const xMax = (this.canvas.clientWidth - (cx + this.panX)) / scale;
        const yMin = (0 - (cy + this.panY)) / scale;
        const yMax = (this.canvas.clientHeight - (cy + this.panY)) / scale;

        const numVertLines = Math.floor((xMax - xMin) / step0) + 2;
        const numHorizLines = Math.floor((yMax - yMin) / step0) + 2;

        const showNodes = this.visibility === 'both' || this.visibility === 'nodes';
        const showWires = this.visibility === 'both' || this.visibility === 'wires';

        let camera3D = null;
        if (this.is3D && this._camReady) {
            camera3D = {
                viewProj: this._viewProj,
                pos: this._camPos,
                forward: this._camForward,
                right: this._camRight,
                up: this._camUp,
                fog: this._fog,
                pixPerWorld: this._pixPerWorld,
                tanHalfFov: this._tanHalfFov,
                aspect: this._aspect,
                tMax: this._sdfTMax
            };
        }

        const surfaceOn = camera3D && this.surfaceEnabled;
        const sdf = (surfaceOn && this.surfaceStrategy === 'sdf' && this.sdfVolume)
            ? {
                isoDistance: this.surfaceDistance,
                opacity: this.surfaceOpacity,
                volume: this.sdfVolume,
                upload: this._sdfNeedsUpload
            }
            : null;
        this._sdfNeedsUpload = false;

        const loft = (surfaceOn && this.surfaceStrategy === 'loft' && this.loft)
            ? { ...this.loft, opacity: this.surfaceOpacity, upload: this._loftNeedsUpload }
            : null;
        this._loftNeedsUpload = false;

        this.renderer.render({
            width: this.canvas.clientWidth,
            height: this.canvas.clientHeight,
            panX: this.panX,
            panY: this.panY,
            zoom: this.zoom,
            simTime: this.simTime,
            simActive: this.simActive,
            maxDepth: this.maxDepth,
            tStep: this.tStep,
            colorEdgesByDepth: this.colorEdgesByDepth,
            isDynamic: true,
            camera3D,
            sdf,
            loft,
            grid: camera3D ? null : { numVertLines, numHorizLines, fWeight },
            id: this.viewerId,
            nodesData: this.needsTextureUpload ? this.nodesData : undefined,
            nodeCount: showNodes ? this.glNodeCount : 0,
            linksData: this.needsTextureUpload ? this.linksData : undefined,
            linkCount: showWires ? this.glLinkCount : 0
        });
        
        this.needsTextureUpload = false;
    }

    exportJSON() {
        if (!this.graph) return null;

        const active = this.graph.cell.active;
        const count = this.graph.cell.count;
        const fmt = (num) => parseFloat(num.toPrecision(5));

        const activeIndices = [];
        const indexMap = new Map();
        for (let i = 0; i < count; i++) {
            if (active[i] !== 0) {
                indexMap.set(i, activeIndices.length);
                activeIndices.push(i);
            }
        }

        if (activeIndices.length === 0) return null;

        const x = [];
        const y = [];
        const labels = [];
        const unique_labels = [];
        const labelToIdx = new Map();

        for (const i of activeIndices) {
            x.push(fmt(this.smoothedX[i]));
            y.push(fmt(this.smoothedY[i]));

            const name = this.graph.cell.name[i];
            const type = this.graph.cell.type[i];
            let nodeLabel = name;

            if (type === CELL_TYPES.INPUT || type === CELL_TYPES.OUTPUT) {
                let rootCellIdx = i;
                while (this.graph.cell.parent[rootCellIdx] !== -1 && 
                       this.graph.cell.parent[rootCellIdx] !== rootCellIdx) {
                    rootCellIdx = this.graph.cell.parent[rootCellIdx];
                }
                const rootName = this.graph.cell.name[rootCellIdx];

                let bitIdx = 0;
                if (type === CELL_TYPES.INPUT) {
                    const rootNStart = this.graph.cell.netStart[rootCellIdx];
                    const netStart = this.graph.cell.netStart[i];
                    bitIdx = netStart - rootNStart;
                } else {
                    const rootPStart = this.graph.cell.pinStart[rootCellIdx];
                    const pinStart = this.graph.cell.pinStart[i];
                    bitIdx = pinStart - rootPStart;
                }
                const prefix = type === CELL_TYPES.INPUT ? "in:" : "out:";
                nodeLabel = `${prefix}${rootName}[${bitIdx}]`;
            } else if (type === CELL_TYPES.TISSUE) {
                nodeLabel = this.graph.cell.tissueType[i] === TISSUE_TYPES.HARD ?
                    'Hard' : 'Muscle';
            }

            let labelIdx = labelToIdx.get(nodeLabel);
            if (labelIdx === undefined) {
                labelIdx = unique_labels.length;
                unique_labels.push(nodeLabel);
                labelToIdx.set(nodeLabel, labelIdx);
            }
            labels.push(labelIdx);
        }

        const edges = [];
        for (let netIdx = 0; netIdx < this.graph.net.count; netIdx++) {
            const driver = this.graph.net.driverCell[netIdx];
            if (driver === -1 || active[driver] === 0) continue;

            const driverMapped = indexMap.get(driver);
            if (driverMapped === undefined) continue;

            for (const pinIdx of this.graph.getNetPins(netIdx)) {
                const terminal = this.graph.pin.cell[pinIdx];
                if (terminal === -1 || active[terminal] === 0 || terminal === driver) continue;

                const terminalMapped = indexMap.get(terminal);
                if (terminalMapped === undefined) continue;

                edges.push(driverMapped, terminalMapped);
            }
        }

        return JSON.stringify({ x, y, labels, unique_labels, edges });
    }

    exportMask() {
        if (!this.graph) return null;

        const active = this.graph.cell.active;
        const count = this.graph.cell.count;
        
        const activeIndices = [];
        const indexMap = new Map();
        for (let i = 0; i < count; i++) {
            if (active[i] !== 0) {
                indexMap.set(i, activeIndices.length);
                activeIndices.push(i);
            }
        }
        
        const mask = [];
        if (this.activeCellId !== null) {
            for (const i of this.activeDescendants) {
                if (indexMap.has(i)) {
                    mask.push(indexMap.get(i));
                }
            }
        }
        
        mask.sort((a, b) => a - b);
        return JSON.stringify(mask);
    }

    destroy() {
        this.stopAutoExpand();
        this.stopSimulation();
        this.graph = null;
        
        if (this.interactive) {
            this.canvas.removeEventListener('pointerdown', this._pointerDown);
            window.removeEventListener('pointermove', this._pointerMove);
            window.removeEventListener('pointerup', this._pointerUp);
            window.removeEventListener('pointercancel', this._pointerUp);
            this.canvas.removeEventListener('wheel', this._wheel);
            if (this._preventMiddleClick) {
                this.canvas.removeEventListener('mousedown', this._preventMiddleClick);
                this.canvas.removeEventListener('auxclick', this._preventMiddleClick);
            }
        }

        this.canvas.remove();
        this.tooltip.remove();
    }
}
