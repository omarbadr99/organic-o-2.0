import * as React from "react"
import { useCallback, useEffect, useMemo, useRef } from "react"
import { addPropertyControls, ControlType } from "framer"
import { useScroll, useMotionValueEvent } from "framer-motion"

/**
 * Organic O — from-scratch rebuild.
 *
 * The object is an ANALYTIC PARAMETRIC TUBE, rasterised as a mesh:
 *
 *     P(th, ph) = ( (R(th) + r(th)*ax*cos ph) * e_r(th),
 *                    Z(th) + r(th)*bx*sin ph )
 *
 * Every function of `th` is built only from sin(k*th) / cos(k*th) with INTEGER
 * k, so it is exactly 2*PI-periodic. That single rule is what removes the whole
 * artefact family the previous renderer suffered from: there is no atan2 and so
 * no branch cut, no angular sector, no lobe boundary, no polygon-SDF seam, and
 * the mesh wrap column evaluates to bit-identical values.
 *
 * Shading does not read interpolated normals. The vertex shader forwards only
 * (th, ph); the fragment shader rebuilds the position and the normal from the
 * closed-form derivatives  N = normalize(dP/dth x dP/dph). Mesh density
 * therefore affects the SILHOUETTE only, never the shading.
 *
 * Not present anywhere in this file, by design: raymarching, exit marches,
 * SDF blending, TIR topology, per-ray dispersion, hashes, jitter, grain,
 * fwidth/dFdx/dFdy, curvature from neighbouring normals, rescue paths,
 * debug views.
 */

/* ------------------------------------------------------------------------ *
 * 1. PRESETS — the exact t1 / t2 objects carried over from the old file.
 * ------------------------------------------------------------------------ */

const PRESETS = {
    t1: {
        dials: {
            debug: 0, iso: 0, ink: 0.95, gravity: 0.82, crange: 0.6, light: 0.9,
            glare: 0.85, speed: 3.65, fluid: 0.74, fcenter: 0.19, fthick: 0.47,
            fdepth: 0.235, flag: 0.35, fsmooth: 0.72, spin: 0.16, tilt: 0.45,
            tiltspd: 1, wob: 0.45, wobspd: 0.5, morph: 0.79, morphspd: 1.89,
            ring: 0.71, lobe: 0.17, stretch: 0.14, tube: 0.175, flat: 0.7,
            taper: 0.28, zoom: 3.49, frost: 0.18, wall: 0.2, speckle: 0,
            soft: 0.9, grain: 0, bg: 0.955, optv1: 1, refrfull: 1,
            exposure: 1.15, rolloff: 0.85, lift: 0.015, shellth: 0.16,
            shellcl: 0.7, coresoft: 0.18, fresstr: 1, fresf0: 0.04, reflstr: 1,
            studiorot: 0.5, stripw: 0.22, strips: 0.16, curvresp: 0.6,
            hiwidth: 0.09, hiint: 1, ior: 1.45, refrstr: 0.7, disp: 0.012,
        },
        view: { yaw: 0, pitch: 0 },
        blobs: [
            { color: "#101c33", size: 0.55, speed: 0.32, amt: 1, tail: 0.6, drift: 0.45, follow: false },
            { color: "#386bbc", size: 0.85, speed: -0.15, amt: 0.4, tail: 0.5, drift: 0.7, follow: false },
        ],
    },
    t2: {
        dials: {
            debug: 0, iso: 0, ink: 0.95, gravity: 0.82, crange: 0.6, light: 0.9,
            glare: 0.85, speed: 3.65, fluid: 0.74, fcenter: 0.19, fthick: 0.47,
            fdepth: 0.235, flag: 0.35, fsmooth: 0.72, spin: 0.16, tilt: 0.45,
            tiltspd: 1, wob: 0.64, wobspd: 0.65, morph: 0.84, morphspd: 0.4,
            ring: 0.71, lobe: 0.17, stretch: 0.14, tube: 0.175, flat: 0.7,
            taper: 0.19, zoom: 0.5, frost: 0, wall: 0.2, speckle: 0,
            soft: 0.9, grain: 0, bg: 0.955, optv1: 1, refrfull: 1,
            exposure: 1.15, rolloff: 0.85, lift: 0.015, shellth: 0.16,
            shellcl: 0.7, coresoft: 0.18, fresstr: 1, fresf0: 0.04, reflstr: 1,
            studiorot: 0.5, stripw: 0.22, strips: 0.16, curvresp: 0.6,
            hiwidth: 0.09, hiint: 1, ior: 1.45, refrstr: 0.7, disp: 0.012,
        },
        view: { yaw: 2.54591796875, pitch: 0.0007421874999999742 },
        blobs: [
            { color: "#101c33", size: 0.15, speed: 0.35, amt: 0, tail: 0.6, drift: 0.45, follow: false },
            { color: "#386bbc", size: 0.15, speed: -0.15, amt: 0, tail: 0.5, drift: 0.7, follow: false },
        ],
    },
}

/* `zoom` differs 3.49 -> 0.5 between the presets. It is kept in the schema for
   compatibility but is deliberately NEVER interpolated: camera distance, FOV
   and object scale are constant for the whole journey. */

type Dials = typeof PRESETS.t1.dials
type Blob = typeof PRESETS.t1.blobs[number]
type Preset = { dials: Dials; view: { yaw: number; pitch: number }; blobs: Blob[] }

/* ------------------------------------------------------------------------ *
 * 2. Preset plumbing + interpolation
 * ------------------------------------------------------------------------ */

const clamp = (v: number, a: number, b: number) => (v < a ? a : v > b ? b : v)
const lerp = (a: number, b: number, t: number) => a + (b - a) * t
const TAU = Math.PI * 2

/** Shortest-path angular interpolation. */
function lerpAngle(a: number, b: number, t: number) {
    let d = (b - a) % TAU
    if (d > Math.PI) d -= TAU
    if (d < -Math.PI) d += TAU
    return a + d * t
}

function parseJSON(s: string): Preset | null {
    if (!s || typeof s !== "string") return null
    try {
        const o = JSON.parse(s)
        return o && typeof o === "object" && o.dials ? (o as Preset) : null
    } catch {
        return null
    }
}

function resolvePreset(json: string, name: string, fallback: Preset): Preset {
    const parsed = parseJSON(json)
    if (parsed) return parsed
    const key = typeof name === "string" ? name.trim() : ""
    if (key && (PRESETS as Record<string, Preset>)[key]) {
        return (PRESETS as Record<string, Preset>)[key]
    }
    return fallback
}

/** #rrggbb -> linear-ish rgb. Unknown input falls back to mid grey. */
function hexToLinear(hex: string): [number, number, number] {
    let h = typeof hex === "string" ? hex.trim().replace("#", "") : ""
    if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2]
    if (!/^[0-9a-fA-F]{6}$/.test(h)) h = "808080"
    const n = parseInt(h, 16)
    const srgb = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => v / 255)
    return srgb.map((v) => Math.pow(v, 2.2)) as [number, number, number]
}

const DEFAULT_DIALS = PRESETS.t1.dials

function dialsOf(p: Preset): Dials {
    const src = (p && p.dials) || {}
    const out: Record<string, number> = {}
    for (const k in DEFAULT_DIALS) {
        const v = (src as Record<string, number>)[k]
        out[k] = typeof v === "number" && isFinite(v) ? v : (DEFAULT_DIALS as Record<string, number>)[k]
    }
    return out as Dials
}

function blobsOf(p: Preset): Blob[] {
    const src = p && Array.isArray(p.blobs) ? p.blobs : []
    const out: Blob[] = []
    for (let i = 0; i < 2; i++) {
        const b = src[i] || PRESETS.t1.blobs[i]
        const d = PRESETS.t1.blobs[i]
        const num = (v: unknown, f: number) => (typeof v === "number" && isFinite(v) ? v : f)
        out.push({
            color: typeof b.color === "string" ? b.color : d.color,
            size: num(b.size, d.size),
            speed: num(b.speed, d.speed),
            amt: num(b.amt, d.amt),
            tail: num(b.tail, d.tail),
            drift: num(b.drift, d.drift),
            follow: false,
        })
    }
    return out
}

function viewOf(p: Preset) {
    const v = (p && p.view) || { yaw: 0, pitch: 0 }
    const num = (x: unknown) => (typeof x === "number" && isFinite(x) ? x : 0)
    return { yaw: num(v.yaw), pitch: num(v.pitch) }
}

/* An endpoint reduced to plain arrays once, so the per-frame blend is pure
   arithmetic over fixed-size buffers with no allocation and no property
   lookups by name. */
type Endpoint = {
    dials: Float64Array
    yaw: number
    pitch: number
    blobs: { col: [number, number, number]; size: number; speed: number; amt: number; tail: number; drift: number }[]
}

const DIAL_KEYS = Object.keys(DEFAULT_DIALS)

function toEndpoint(p: Preset): Endpoint {
    const d = dialsOf(p) as unknown as Record<string, number>
    const arr = new Float64Array(DIAL_KEYS.length)
    for (let i = 0; i < DIAL_KEYS.length; i++) arr[i] = d[DIAL_KEYS[i]]
    const v = viewOf(p)
    return {
        dials: arr,
        yaw: v.yaw,
        pitch: v.pitch,
        blobs: blobsOf(p).map((b) => ({
            col: hexToLinear(b.color),
            size: b.size, speed: b.speed, amt: b.amt, tail: b.tail, drift: b.drift,
        })),
    }
}

/** Reusable frame state. One instance lives for the component's lifetime. */
type FrameState = ReturnType<typeof makeFrameState>

function makeFrameState() {
    const d: Record<string, number> = {}
    for (const k of DIAL_KEYS) d[k] = 0
    return {
        d,
        view: { yaw: 0, pitch: 0 },
        blobs: [0, 1].map(() => ({
            col: [0, 0, 0] as number[], size: 0, speed: 0, amt: 0, tail: 0, drift: 0,
        })),
    }
}

/** Interpolate A -> B into `out`. Allocates nothing. */
function blendInto(out: FrameState, A: Endpoint, B: Endpoint, tRaw: number) {
    const t = clamp(tRaw, 0, 1)
    const e = t * t * (3 - 2 * t) // smoothstep easing, C1 at both ends

    for (let i = 0; i < DIAL_KEYS.length; i++) {
        out.d[DIAL_KEYS[i]] = lerp(A.dials[i], B.dials[i], e)
    }
    out.view.yaw = lerpAngle(A.yaw, B.yaw, e)
    out.view.pitch = lerpAngle(A.pitch, B.pitch, e)

    for (let i = 0; i < 2; i++) {
        const x = A.blobs[i], y = B.blobs[i], o = out.blobs[i]
        o.col[0] = lerp(x.col[0], y.col[0], e)
        o.col[1] = lerp(x.col[1], y.col[1], e)
        o.col[2] = lerp(x.col[2], y.col[2], e)
        o.size = lerp(x.size, y.size, e)
        o.speed = lerp(x.speed, y.speed, e)
        o.amt = lerp(x.amt, y.amt, e)
        o.tail = lerp(x.tail, y.tail, e)
        o.drift = lerp(x.drift, y.drift, e)
    }
    return out
}

/* ------------------------------------------------------------------------ *
 * 3. Amplitude derivation — bounds are enforced HERE, on the CPU, so the
 *    shader can never evaluate an invalid configuration.
 * ------------------------------------------------------------------------ */

/* Hard ceilings. R(th) = R0*(1+Rmod) with |Rmod| <= R_MOD_MAX, and
   r(th) = r0*(1+rmod) with |rmod| <= T_MOD_MAX. Choosing
        R0*(1 - R_MOD_MAX) - r0*(1 + T_MOD_MAX) > 0
   guarantees the hole never closes, the tube radius stays strictly positive,
   and both parametric derivatives stay non-degenerate for every (th, ph, t). */
const R_MOD_MAX = 0.52
const T_MOD_MAX = 0.82

/** Scale `vals` in place so their absolute sum never exceeds `maxSum`. */
function capSum(vals: number[], maxSum: number) {
    let s = 0
    for (let i = 0; i < vals.length; i++) s += Math.abs(vals[i])
    if (s <= maxSum || s <= 1e-9) return
    const k = maxSum / s
    for (let i = 0; i < vals.length; i++) vals[i] *= k
}

/** Preallocated uniform block; filled each frame, never reallocated. */
function makeGeo() {
    return {
        R0: 1, r0: 0.27, bx: 0.65, fitRadius: 1.6, asym: 0, smoothK: 0,
        Rmod: [0, 0, 0, 0], Tmod: [0, 0], Zmod: [0, 0], Fl: [0, 0, 0, 0],
        _r: [0, 0, 0, 0, 0, 0], _t: [0, 0, 0],
    }
}
type Geo = ReturnType<typeof makeGeo>

function deriveUniforms(out: Geo, state: FrameState) {
    const d = state.d
    const g = (k: string, f = 0) => {
        const v = d[k]
        return typeof v === "number" && isFinite(v) ? v : f
    }

    const R0 = 1.0
    // ring biases the tube:ring ratio; framing is normalised afterwards.
    const r0 = R0 * (0.19 + clamp(g("tube"), 0, 1) * 0.70) * (1.25 - clamp(g("ring"), 0, 1) * 0.35)

    const fluid = clamp(g("fluid"), 0, 1)

    /* --- centreline radius modulation ---------------------------------------
       Mode 1 breaks the symmetry, mode 2 elongates and mode 3 supplies the
       three structural lobes. Keeping a real k=1 and k=2 presence is what stops
       the silhouette reading as a mechanical trefoil. */
    const R = out._r
    R[0] = (0.40 + clamp(g("stretch"), 0, 1)) * 0.115
    R[1] = clamp(g("stretch"), 0, 1) * 0.85
    R[2] = clamp(g("lobe"), 0, 1) * 0.42
    R[3] = clamp(g("morph"), 0, 1) * 0.13
    R[4] = clamp(g("wob"), 0, 1) * 0.14
    R[5] = fluid * clamp(g("fcenter"), 0, 1) * 0.45
    capSum(R, R_MOD_MAX)
    const aAsym = R[0], aStretch = R[1], aLobe = R[2]
    const aMorph = R[3], aWob = R[4], aFcen = R[5]

    // --- tube radius modulation -----------------------------------------
    const T = out._t
    T[0] = clamp(g("taper"), 0, 1) * 0.78
    T[1] = clamp(g("morph"), 0, 1) * 0.20
    T[2] = fluid * clamp(g("fthick"), 0, 1) * 0.75
    capSum(T, T_MOD_MAX)
    const aTaper = T[0], aTri = T[1], aFthk = T[2]

    // --- depth (Z) modulation --------------------------------------------
    const zScale = R0 * 0.5
    const aZ2 = 0.1
    const aZ3 = clamp(g("morph"), 0, 1) * 0.09
    const aFdep = fluid * clamp(g("fdepth"), 0, 1) * 0.55

    // Guarantee the annulus never degenerates, whatever the incoming dials.
    const rMax = r0 * (1 + T_MOD_MAX)
    const RMin = R0 * (1 - R_MOD_MAX)
    const gap = RMin - rMax
    // If a hand-edited preset asks for an impossible tube, shrink it smoothly.
    const rFix = gap > 0.04 ? 1 : Math.max(0.05, (RMin - 0.04) / Math.max(1e-6, rMax))
    const r0s = r0 * rFix

    const flat = clamp(g("flat"), 0, 1)
    const bx = 1 - flat * 0.5 // axial half-axis; >= 0.5, never 0

    // framing envelope: fixed, deformation-independent
    const fitRadius = R0 * (1 + R_MOD_MAX * 0.55) + r0s * (1 + T_MOD_MAX * 0.5)

    out.R0 = R0
    out.r0 = r0s
    out.bx = bx
    out.fitRadius = fitRadius
    out.asym = aAsym
    out.Rmod[0] = aStretch; out.Rmod[1] = aLobe
    out.Rmod[2] = aMorph;   out.Rmod[3] = aWob
    out.Tmod[0] = aTaper;   out.Tmod[1] = aTri
    out.Zmod[0] = aZ2 * zScale; out.Zmod[1] = aZ3 * zScale
    // fluid responses: centreline, thickness, depth, lag
    out.Fl[0] = aFcen; out.Fl[1] = aFthk
    out.Fl[2] = aFdep * zScale; out.Fl[3] = clamp(g("flag"), 0, 1) * 1.6
    out.smoothK = clamp(g("fsmooth"), 0, 1)
    return out
}

/* ------------------------------------------------------------------------ *
 * 4. Shaders
 * ------------------------------------------------------------------------ */

/* Shared geometry block — textually identical in the vertex and fragment
   stages, so the rasterised surface and the shaded surface can never drift. */
const GEO_GLSL = `
uniform float uTime;
uniform vec4  uRing;    // R0, r0, bx, asymmetry
uniform vec4  uRmod;    // stretch, lobe, morph, wobble  (centreline radius)
uniform vec4  uTmod;    // taper, tri, smoothK, unused   (tube radius)
uniform vec4  uZmod;    // z2, z3, unused, unused        (depth)
uniform vec4  uFl;      // fCentre, fThick, fDepth, lag
uniform vec4  uPh;      // morphPhase, wobPhase, triPhase, zPhase

/* Non-uniform time. Produces holds, releases, overshoot and settling without
   any simulation state, randomness or per-frame history. */
float warpT(float t){
    return t + 0.34 * sin(t * 0.87) - 0.17 * sin(t * 1.61 + 0.9);
}

/* One shared pressure field. Four low-frequency modes with INTEGER angular
   numbers, so it is exactly 2*PI-periodic. Returns (value, d/dth); the sum of
   the coefficients is divided out, so |value| <= 1 by construction.
   The modes travel in opposite directions, which is what reads as mass
   propagating around the ring. */
vec2 pressure2(float th, float t){
    float k  = uTmod.z;                       // fsmooth: damp the high modes
    float c1 = 0.34;
    float c2 = 0.26 * mix(1.0, 0.55, k);
    float c3 = 0.28 * mix(1.0, 0.70, k);
    float c4 = 0.12 * mix(1.0, 0.30, k);
    float s  = c1 + c2 + c3 + c4;             // >= 0.71, never zero
    float w  = warpT(t);

    float a1 =       th - w * 1.00;
    float a2 = 2.0 * th + w * 0.63 + 1.70;
    float a3 = 3.0 * th - w * 0.41 + 3.10;
    float a4 = 4.0 * th + w * 0.29 + 0.55;

    float v = c1*sin(a1) + c2*sin(a2) + c3*sin(a3) + c4*sin(a4);
    float dv = c1*cos(a1) + 2.0*c2*cos(a2) + 3.0*c3*cos(a3) + 4.0*c4*cos(a4);
    return vec2(v, dv) / s;
}

/* Centreline radius R(th) and dR/dth. */
vec2 ringR(float th){
    vec2 p = pressure2(th, uTime);
    float v = uRing.w * cos(th - 0.62)
            + uRmod.x * cos(2.0*th + 0.50)
            + uRmod.y * cos(3.0*th - 0.90)
            + uRmod.z * sin(3.0*th + uPh.x)
            + uRmod.w * sin(2.0*th + uPh.y)
            + uFl.x   * p.x;
    float dv = -1.0 * uRing.w * sin(th - 0.62)
             + -2.0 * uRmod.x * sin(2.0*th + 0.50)
             + -3.0 * uRmod.y * sin(3.0*th - 0.90)
             +  3.0 * uRmod.z * cos(3.0*th + uPh.x)
             +  2.0 * uRmod.w * cos(2.0*th + uPh.y)
             +        uFl.x   * p.y;
    return vec2(uRing.x * (1.0 + v), uRing.x * dv);
}

/* Tube radius r(th) and dr/dth. Thickness lags the centreline. */
vec2 tubeR(float th){
    vec2 p = pressure2(th, uTime - uFl.w * 1.15);
    float v = uTmod.x * cos(th + 0.35)
            + uTmod.y * cos(3.0*th + uPh.z)
            + uFl.y   * p.x;
    float dv = -1.0 * uTmod.x * sin(th + 0.35)
             + -3.0 * uTmod.y * sin(3.0*th + uPh.z)
             +        uFl.y   * p.y;
    return vec2(uRing.y * (1.0 + v), uRing.y * dv);
}

/* Depth Z(th) and dZ/dth. Depth lags further still. */
vec2 ringZ(float th){
    vec2 p = pressure2(th, uTime - uFl.w * 2.30);
    float v = uZmod.x * sin(2.0*th + 0.20)
            + uZmod.y * sin(3.0*th + uPh.w)
            + uFl.z   * p.x;
    float dv = 2.0 * uZmod.x * cos(2.0*th + 0.20)
             + 3.0 * uZmod.y * cos(3.0*th + uPh.w)
             +       uFl.z   * p.y;
    return vec2(v, dv);
}

/* Deterministic guarded normalize. By construction of the amplitude caps the
   fallback is unreachable; it exists so no normalize(~0) can ever occur. */
vec3 safeNorm(vec3 v, vec3 fb){
    float l2 = dot(v, v);
    if (l2 < 1e-18) return fb;
    return v * inversesqrt(l2);
}

struct Surf { vec3 p; vec3 n; float r; float dr; };

/* The surface, its analytic normal and the local tube radius. */
Surf surfaceAt(float th, float ph){
    float cs = cos(th), sn = sin(th);
    float cf = cos(ph), sf = sin(ph);

    vec2 R = ringR(th);
    vec2 r = tubeR(th);
    vec2 Z = ringZ(th);

    float ax = 1.0;
    float bx = uRing.z;

    float rad  = R.x + r.x * ax * cf;      // > 0, guaranteed on the CPU
    float zz   = Z.x + r.x * bx * sf;
    float drad = R.y + r.y * ax * cf;
    float dzz  = Z.y + r.y * bx * sf;

    vec3 P = vec3(rad * cs, rad * sn, zz);

    // dP/dth carries a rad*e_theta term; dP/dph has no e_theta component, so
    // the two are never parallel and the cross product is never zero.
    vec3 dPth = vec3(drad * cs - rad * sn, drad * sn + rad * cs, dzz);
    vec3 dPph = vec3(-r.x * ax * sf * cs, -r.x * ax * sf * sn, r.x * bx * cf);

    Surf s;
    s.p  = P;
    s.n  = safeNorm(cross(dPth, dPph), vec3(cs, sn, 0.0));
    s.r  = r.x;
    s.dr = r.y;
    return s;
}
`

const VERT = `
precision highp float;

attribute vec2 aUV;

uniform mat4 uMVP;
uniform mat3 uRot;

varying vec2 vTP;

${GEO_GLSL}

void main(){
    float th = aUV.x * 6.28318530718;
    float ph = aUV.y * 6.28318530718;
    Surf s = surfaceAt(th, ph);
    vTP = vec2(th, ph);
    gl_Position = uMVP * vec4(uRot * s.p, 1.0);
}
`

/* Depth-only stage. Same vertex maths, trivial fragment stage, so the prepass
   depth matches the colour pass exactly. */
const FRAG_DEPTH = `
precision highp float;
void main(){ gl_FragColor = vec4(0.0); }
`

const FRAG = `
precision highp float;

varying vec2 vTP;

uniform mat3  uRot;
uniform vec3  uCam;

uniform vec4  uInk;      // ink, gravity, coreClear, coreSoft
uniform vec4  uBlob0;    // kappa, phase, amt, tail
uniform vec4  uBlob1;
uniform vec3  uInkCol0;
uniform vec3  uInkCol1;

uniform vec4  uMat;      // frost, wall, shellClarity, soft
uniform vec4  uLite;     // light, glare, stripWidth, stripSoft
uniform vec4  uSpec;     // hiWidth, hiInt, reflStr, curvResp
uniform vec4  uFres;     // f0, strength, ior, refrStr
uniform vec4  uTone;     // exposure, rolloff, lift, disp
uniform vec4  uOut;      // bgLevel, transparent, unused, studioRot

${GEO_GLSL}

/* ---- deterministic ink distribution ---------------------------------- *
 * von Mises kernel: exp(kappa*(cos x - 1)). Exactly 2*PI-periodic, always in
 * (0,1], smooth everywhere, and the exponent is <= 0 so exp cannot overflow.
 * "tail" skews the lobe into a comet shape without breaking periodicity.  */
float ringLobe(float th, float phase, float kappa, float tail){
    float x = th - phase;
    float xs = x + tail * 0.55 * sin(x);
    return exp(kappa * (cos(xs) - 1.0));
}

/* Ink density at a given angle, in [0,1]. Gravity biases the liquid downward
   without ever extinguishing it, so the field stays smooth and non-zero. */
vec2 inkAt(float th, float ygrav){
    float g = mix(1.0, 0.52 + 0.78 * smoothstep(-1.0, 1.0, ygrav), uInk.y);
    float d0 = uBlob0.z * ringLobe(th, uBlob0.y, uBlob0.x, uBlob0.w);
    float d1 = uBlob1.z * ringLobe(th, uBlob1.y, uBlob1.x, uBlob1.w);
    float sum = d0 + d1;
    float tot = clamp(sum * uInk.x * g, 0.0, 1.0);
    /* Blend weight between the two liquid colours. Both terms are >= 0 and the
       denominator carries a fixed offset, so this is smooth everywhere and
       needs no special case when the field vanishes. */
    float mixv = d1 / (sum + 1e-3);
    mixv = mixv * mixv * (1.6 - 0.6 * mixv);   // bias toward the darker liquid
    return vec2(tot, clamp(mixv, 0.0, 1.0));
}

/* Studio strip light in reflection space: the band of directions lying near a
   plane. On a tube that reads as one long coherent ribbon running along the
   body, which is what a real softbox does — not a small round glint.

   The profile is GAUSSIAN, not a smoothstep band, for two reasons. A band has
   two edges, and on a high-curvature section the reflection vector sweeps so
   fast that an edge lands inside a single pixel — MSAA shades once per pixel,
   so it cannot fix that, and it shows up as an aliased hairline along the
   highlight. And taking abs() of the dot product puts a V-shaped slope
   discontinuity down the middle of the ribbon. Squaring the SIGNED dot removes
   the kink, and the Gaussian has no edges and no support boundary at all. */
float ribbon(vec3 R, vec3 n, float hw, float soft){
    float d = dot(R, n);
    float w = max(hw + soft, 1e-3);
    float x = d / w;
    return exp(-min(x * x * 2.2, 40.0));
}

/* Smooth directional gate. x/sqrt(x*x+s*s) is a sigmoid with no clamp and no
   endpoint, so it cannot contribute an edge of its own. */
float gate(float x, float s){
    return 0.5 + 0.5 * (x * inversesqrt(x * x + s * s));
}

vec3 tonemap(vec3 c){
    c = max(c, 0.0) * uTone.x;
    c = c / (1.0 + c * max(uTone.y, 0.0) * 0.58);   // denominator >= 1
    return c + uTone.z;
}

void main(){
    float th = vTP.x;
    float ph = vTP.y;

    /* Rebuild the exact analytic surface for this pixel. Nothing here depends
       on interpolated normals, screen derivatives or mesh density. */
    Surf s = surfaceAt(th, ph);
    vec3 P = uRot * s.p;
    vec3 N = normalize(uRot * s.n);          // s.n is already unit length

    vec3 Vd = uCam - P;
    vec3 V  = safeNorm(Vd, vec3(0.0, 0.0, 1.0));

    float ndv = clamp(dot(N, V), 0.0, 1.0);
    float grz = 1.0 - ndv;                   // in [0,1]

    /* ---- optical path through the local cross-section ----------------------
       For a circular tube section the chord is 2*r*ndv and the squared impact
       parameter is r^2*(1-ndv^2). Both are POLYNOMIAL in ndv — deliberately so.
       An exact concentric-core chord would need sqrt(rc^2 - b^2), whose
       derivative is vertical where the ray grazes the core, and that vertical
       tangent shows up as a hard meniscus hairline inside the body. The liquid
       boundary is instead given a Gaussian radial profile, which is C-infinity
       in ndv and has no support boundary at all.                            */
    float rEff = max(s.r, 1e-4);
    float chordN = 2.0 * ndv;                 // chord / rEff
    float b2n = 1.0 - ndv * ndv;              // (impact parameter / rEff)^2

    /* ---- ink ---------------------------------------------------------- */
    vec2 ink = inkAt(th, -P.y / max(uRing.x, 1e-3));
    float clearFrac = clamp(uInk.z, 0.05, 0.95);
    float inkAmt = clamp(ink.x, 0.0, 1.0);
    float soft = clamp(uInk.w, 0.0, 1.0);

    /* The liquid's geometric EXTENT is fixed by the clear-wall fraction; only
       its DENSITY follows the ink field. Letting density drive the extent as
       well would make faint ink read as a thin centre stripe instead of a
       fainter body. */
    float rc2n = max(clearFrac * clearFrac, 1e-4);
    float kq = mix(2.6, 1.4, soft);
    float q = exp(-clamp(b2n / rc2n * kq, 0.0, 40.0));
    float fill = clearFrac * q * inkAmt;      // in [0, 0.95]

    /* Expressing the liquid as a FRACTION of the shell chord guarantees
       0 <= coreT <= chordN and a non-negative shell path, with no max() kink
       and no possibility of the two crossing over. */
    float coreT = chordN * fill * (rEff / max(uRing.y, 1e-4));

    vec3 inkCol = mix(uInkCol0, uInkCol1, ink.y);
    vec3 absorb = (1.0 - clamp(inkCol, 0.0, 1.0)) * 3.0;
    vec3 inkTrans = exp(-clamp(coreT * absorb, 0.0, 40.0));

    /* ---- shell ------------------------------------------------------------
       Path length through the clear wall. It goes to zero at the silhouette
       (the ray only grazes) and is longest across the body, which is what makes
       the rim read dark and the belly read milky — no explicit edge term is
       needed for that.                                                      */
    float shellPath = chordN * (1.0 - fill);
    float frost0 = clamp(uMat.x, 0.0, 1.0);
    // scattering coefficient: clarity thins it, wall thickness and frost raise it
    float sigS = mix(1.9, 0.62, clamp(uMat.z, 0.0, 1.0)) * (0.55 + uMat.y * 1.5)
               * (1.0 + frost0 * 1.5);
    vec3 shellAbs = vec3(1.06, 0.99, 0.90);   // slightly cool: red extinguishes first
    vec3 shellTrans = exp(-clamp(shellPath * sigS * shellAbs, 0.0, 40.0));

    vec3 trans = inkTrans * shellTrans;

    /* ---- studio ---------------------------------------------------------- */
    float sr = uOut.w * 6.28318530718;
    float cs = cos(sr), sn = sin(sr);
    mat3 studio = mat3(cs, 0.0, -sn, 0.0, 1.0, 0.0, sn, 0.0, cs);

    vec3 Rv = studio * reflect(-V, N);
    vec3 Rn = safeNorm(Rv, vec3(0.0, 1.0, 0.0));

    // cool graded environment: pale cyan sky over a light cool floor
    vec3 envHi = vec3(0.95, 0.98, 1.0);
    vec3 envLo = vec3(0.62, 0.70, 0.80);
    vec3 env = mix(envLo, envHi, clamp(Rn.y * 0.5 + 0.5, 0.0, 1.0));

    float frost = frost0;
    float widen = 1.0 + frost * 1.6;   // frost broadens and dims the ribbons

    /* Curvature proxy: thin sections are more curved. Taken analytically from
       r(th) — never from neighbouring normals. The saturating form is bounded
       without a clamp, so it contributes no slope discontinuity. */
    float ratio = uRing.y / max(rEff, 1e-4);         // > 0 by construction
    float curv = 2.5 * ratio / (ratio + 1.5);
    float curvK = mix(1.0, curv, clamp(uSpec.w, 0.0, 1.0));

    // strip half-widths live in reflection-direction space, so they must stay
    // narrow: 0.2 there would cover most of the sphere of directions.
    float hw = max(uLite.z, 0.01) * 0.52 * widen;
    float hs = max(uLite.w, 0.01) * 0.85 * widen;

    vec3 key   = safeNorm(vec3(-0.46, 0.84, 0.29), vec3(0.0, 1.0, 0.0));
    vec3 fillN = safeNorm(vec3( 0.88, 0.30, 0.36), vec3(1.0, 0.0, 0.0));

    float gKey  = gate(dot(Rn, vec3(-0.36, 0.72, 0.59)) + 0.18, 0.42);
    float gFill = gate(dot(Rn, vec3( 0.82, 0.18, 0.54)) - 0.10, 0.46);

    float r1 = ribbon(Rn, key,   hw,       hs)        * gKey;
    float r2 = ribbon(Rn, fillN, hw * 0.7, hs * 1.25) * gFill;

    // narrow bright core inside the key ribbon
    float hiW = max(uSpec.x, 0.01) * 0.55 * widen;
    float glint = ribbon(Rn, key, hiW, hiW * 2.2) * gKey * uSpec.y * curvK;

    float lightK = clamp(uLite.x, 0.0, 2.0);
    float glareK = clamp(uLite.y, 0.0, 2.0);
    float dim = 1.0 / (1.0 + frost * 1.1);

    vec3 spec = vec3(0.0);
    spec += vec3(1.00, 1.00, 1.00) * r1 * 0.88 * lightK * dim;
    spec += vec3(0.82, 0.90, 1.00) * r2 * 0.42 * lightK * dim;
    spec += vec3(1.00, 1.00, 1.00) * glint * 1.25 * glareK * dim;

    /* ---- fresnel + edge treatment ---------------------------------------- */
    float f0 = clamp(uFres.x, 0.0, 1.0);
    float fres = f0 + (1.0 - f0) * pow(grz, 5.0);
    fres = clamp(fres * clamp(uFres.y, 0.0, 4.0), 0.0, 1.0);

    // thin dark-blue contour, hard against the silhouette only
    float softness = clamp(uMat.w, 0.0, 1.0);
    float contour = smoothstep(mix(0.16, 0.27, softness), 0.015, ndv);
    // restrained cyan fringe, sitting just inside the contour
    float fringe = smoothstep(0.06, 0.26, ndv) * smoothstep(0.62, 0.30, ndv);

    /* Analytic chromatic bias on the fringe. This is a closed-form per-channel
       weight, not three traced rays: continuous, and free of any topology. */
    float disp = clamp(uTone.w, 0.0, 0.2);
    vec3 fringeCol = vec3(0.42 - disp * 6.0, 0.80, 1.0);

    /* Refraction reads the same analytic environment through a bent direction.
       No secondary march, no background texture, no ray topology. */
    float eta = 1.0 / max(uFres.z, 1.02);
    vec3 Rr = refract(-V, N, eta);
    vec3 Rrn = safeNorm(Rr, -N);
    vec3 envR = mix(envLo, envHi, clamp((studio * Rrn).y * 0.5 + 0.5, 0.0, 1.0));
    float refrK = clamp(uFres.w, 0.0, 1.0);

    /* ---- composite ---------------------------------------------------------
       Three stacked layers, each an analytic function of the same smooth
       quantities (ndv, shellPath, coreChord). No branch selects between them. */

    /* (a) Light scattered back out of the clear wall. The amount is driven by
           path length, so it vanishes at the silhouette and peaks across the
           belly; the colour is shaped by two soft wrapped studio lights, which
           is what gives the milky resin its form rather than a flat fill. */
    vec3 keyW  = safeNorm(vec3(-0.40, 0.78, 0.48), vec3(0.0, 1.0, 0.0));
    vec3 fillW = safeNorm(vec3( 0.72, 0.10, 0.68), vec3(1.0, 0.0, 0.0));
    float wrapK = 0.5 + 0.5 * dot(N, keyW);       // smooth, in [0,1]
    float wrapF = 0.5 + 0.5 * dot(N, fillW);
    vec3 scatterCol = mix(vec3(0.82, 0.87, 0.95), vec3(0.94, 0.96, 1.00), frost);
    vec3 shellLight = scatterCol * (0.28 + 0.66 * wrapK * wrapK + 0.24 * wrapF);

    vec3 shellGlow = shellLight * (vec3(1.0) - shellTrans) * (0.58 + 0.42 * ndv);
    // a little of the environment carries through the wall
    shellGlow += envR * refrK * 0.14 * (vec3(1.0) - shellTrans);

    /* (b) The liquid. It absorbs whatever the shell sent inward, then adds its
           own colour so dense ink lands on deep navy, not crushed black. */
    vec3 body = shellGlow * inkTrans;
    float inkOpacity = 1.0 - dot(inkTrans, vec3(0.3333333));
    body += inkCol * 0.62 * inkOpacity * (0.28 + 0.72 * wrapK);

    // (c) the surface itself: fresnel environment + studio ribbons
    vec3 emitted = body;
    emitted += env * fres * clamp(uSpec.z, 0.0, 3.0) * 0.55;
    emitted += spec;
    emitted += fringeCol * fringe * 0.16 * (0.35 + 0.65 * (1.0 - frost));

    // thin dark-blue contour, riding the silhouette only
    emitted = mix(emitted, vec3(0.022, 0.038, 0.088), contour * 0.72);

    /* ---- alpha --------------------------------------------------------------
       What the page shows through is the transmitted fraction, and only the
       part that is not reflected away. Fresnel goes to 1 at the silhouette, so
       the edge closes to opaque on its own and the outline stays crisp.     */
    vec3 through = trans * (1.0 - fres);
    float opacity = clamp(1.0 - dot(through, vec3(0.3333333)), 0.0, 1.0);

    vec3 col;
    float alpha;

    if (uOut.y > 0.5) {
        /* Transparent: a single alpha cannot carry a per-channel tint, so add
           back only the amount by which a channel transmits MORE than the mean,
           referenced to the intended off-white backdrop. Smooth, never
           negative, and it collapses to nothing where transmission is neutral. */
        float m = dot(through, vec3(0.3333333));
        vec3 tint = max(through - vec3(m), vec3(0.0)) * uOut.x;
        col = tonemap(emitted + tint);
        alpha = opacity;
    } else {
        vec3 bg = vec3(uOut.x) * vec3(0.995, 0.997, 1.0);
        col = tonemap(emitted + through * bg);
        alpha = 1.0;
    }

    col = pow(max(col, 0.0), vec3(1.0 / 2.2));
    gl_FragColor = vec4(col * alpha, alpha);   // premultiplied
}
`

/* ------------------------------------------------------------------------ *
 * 5. WebGL engine
 * ------------------------------------------------------------------------ */

const NTH = 448 // segments around the ring
const NPH = 96 // segments around the tube

type Engine = ReturnType<typeof createEngine>

function compile(gl: WebGLRenderingContext, type: number, src: string) {
    const sh = gl.createShader(type)!
    gl.shaderSource(sh, src)
    gl.compileShader(sh)
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(sh)
        gl.deleteShader(sh)
        throw new Error("Organic O shader: " + log)
    }
    return sh
}

function link(gl: WebGLRenderingContext, vs: string, fs: string) {
    const p = gl.createProgram()!
    const v = compile(gl, gl.VERTEX_SHADER, vs)
    const f = compile(gl, gl.FRAGMENT_SHADER, fs)
    gl.attachShader(p, v)
    gl.attachShader(p, f)
    gl.bindAttribLocation(p, 0, "aUV")
    gl.linkProgram(p)
    gl.deleteShader(v)
    gl.deleteShader(f)
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
        const log = gl.getProgramInfoLog(p)
        gl.deleteProgram(p)
        throw new Error("Organic O link: " + log)
    }
    return p
}

function createEngine(canvas: HTMLCanvasElement) {
    const gl = (canvas.getContext("webgl", {
        alpha: true,
        antialias: true,
        depth: true,
        stencil: false,
        premultipliedAlpha: true,
        preserveDrawingBuffer: false,
        powerPreference: "high-performance",
    }) ||
        canvas.getContext("experimental-webgl", {
            alpha: true,
            antialias: true,
            depth: true,
            premultipliedAlpha: true,
        })) as WebGLRenderingContext | null

    if (!gl) throw new Error("Organic O: WebGL unavailable")

    const prog = link(gl, VERT, FRAG)
    const depthProg = link(gl, VERT, FRAG_DEPTH)

    // --- mesh: a plain (th, ph) grid; positions come from the vertex shader.
    const cols = NTH + 1
    const rows = NPH + 1
    const uv = new Float32Array(cols * rows * 2)
    let o = 0
    for (let j = 0; j < rows; j++) {
        for (let i = 0; i < cols; i++) {
            uv[o++] = i / NTH
            uv[o++] = j / NPH
        }
    }
    /* The wrap columns/rows repeat u=0 at u=1 and v=0 at v=1. Because every
       geometry function is exactly 2*PI-periodic they evaluate identically,
       so the wrap is invisible rather than merely well hidden. */
    const idx = new Uint16Array(NTH * NPH * 6)
    o = 0
    for (let j = 0; j < NPH; j++) {
        for (let i = 0; i < NTH; i++) {
            const a = j * cols + i
            const b = a + 1
            const c = a + cols
            const d = c + 1
            /* Wound so that (a->b) x (a->c) = dP/dth x dP/dph, i.e. the same
               outward normal the shader computes. Front faces are therefore
               the outside of the tube. */
            idx[o++] = a; idx[o++] = b; idx[o++] = c
            idx[o++] = b; idx[o++] = d; idx[o++] = c
        }
    }

    const vbo = gl.createBuffer()!
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo)
    gl.bufferData(gl.ARRAY_BUFFER, uv, gl.STATIC_DRAW)

    const ibo = gl.createBuffer()!
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo)
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW)

    const count = idx.length

    const locOf = (p: WebGLProgram, names: string[]) => {
        const m: Record<string, WebGLUniformLocation | null> = {}
        for (const n of names) m[n] = gl.getUniformLocation(p, n)
        return m
    }
    const NAMES = [
        "uTime", "uRing", "uRmod", "uTmod", "uZmod", "uFl", "uPh",
        "uMVP", "uRot", "uCam", "uInk", "uBlob0", "uBlob1", "uInkCol0",
        "uInkCol1", "uMat", "uLite", "uSpec", "uFres", "uTone", "uOut",
    ]
    const U = locOf(prog, NAMES)
    const UD = locOf(depthProg, NAMES)

    gl.enable(gl.DEPTH_TEST)
    gl.enable(gl.CULL_FACE)
    gl.cullFace(gl.BACK)
    gl.frontFace(gl.CCW)
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)

    const mvp = new Float32Array(16)
    const rot = new Float32Array(9)

    function setGeometryUniforms(
        L: Record<string, WebGLUniformLocation | null>,
        g: Geo,
        time: number,
        phases: number[]
    ) {
        gl.uniform1f(L.uTime, time)
        gl.uniform4f(L.uRing, g.R0, g.r0, g.bx, g.asym)
        gl.uniform4f(L.uRmod, g.Rmod[0], g.Rmod[1], g.Rmod[2], g.Rmod[3])
        gl.uniform4f(L.uTmod, g.Tmod[0], g.Tmod[1], g.smoothK, 0)
        gl.uniform4f(L.uZmod, g.Zmod[0], g.Zmod[1], 0, 0)
        gl.uniform4f(L.uFl, g.Fl[0], g.Fl[1], g.Fl[2], g.Fl[3])
        gl.uniform4f(L.uPh, phases[0], phases[1], phases[2], phases[3])
        gl.uniformMatrix4fv(L.uMVP, false, mvp)
        gl.uniformMatrix3fv(L.uRot, false, rot)
    }

    function draw(frame: {
        g: Geo
        state: FrameState
        time: number
        phases: number[]
        rx: number
        ry: number
        rz: number
        w: number
        h: number
        transparent: boolean
        scale: number
    }) {
        const { g, state, w, h } = frame
        const d = state.d
        const bgLevel = clamp(d.bg, 0, 1)

        gl.viewport(0, 0, w, h)

        if (frame.transparent) gl.clearColor(0, 0, 0, 0)
        else {
            gl.clearColor(bgLevel * 0.995, bgLevel * 0.997, bgLevel, 1)
        }
        gl.clearDepth(1)
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)

        // --- fixed camera. Distance, FOV and scale never animate. ---------
        const fov = 0.42 // radians, constant
        const aspect = w / Math.max(1, h)
        const fit = g.fitRadius / Math.max(0.05, frame.scale)
        const dist = (fit / Math.tan(fov * 0.5)) * 1.06
        const near = Math.max(0.05, dist - fit * 2.2)
        const far = dist + fit * 2.2
        const f = 1 / Math.tan(fov * 0.5)
        const C = (far + near) / (near - far)
        const D = (2 * far * near) / (near - far)

        /* perspective * translate(0,0,-dist), folded into one matrix.
           Vertical FOV is fixed, so apparent size follows container HEIGHT. */
        mvp.fill(0)
        mvp[0] = f / aspect
        mvp[5] = f
        mvp[10] = C
        mvp[11] = -1
        mvp[14] = D - C * dist
        mvp[15] = dist

        /* --- object rotation -------------------------------------------------
           The preset "yaw" turns the O about its OWN axis (the one through the
           hole), which is how the reference journey reads: the deformation
           pattern rotates while the object stays face-on. Rotating about the
           vertical instead would swing it edge-on halfway through and collapse
           the screen envelope, which the fixed-framing rule forbids.
           R = Rx(rx) * Ry(ry) * Rz(rz), column-major. */
        const ca = Math.cos(frame.rx), sa = Math.sin(frame.rx)
        const cb = Math.cos(frame.ry), sb = Math.sin(frame.ry)
        const cc = Math.cos(frame.rz), sc = Math.sin(frame.rz)
        rot[0] = cb * cc
        rot[1] = ca * sc + sa * sb * cc
        rot[2] = sa * sc - ca * sb * cc
        rot[3] = -cb * sc
        rot[4] = ca * cc - sa * sb * sc
        rot[5] = sa * cc + ca * sb * sc
        rot[6] = sb
        rot[7] = -sa * cb
        rot[8] = ca * cb

        gl.bindBuffer(gl.ARRAY_BUFFER, vbo)
        gl.enableVertexAttribArray(0)
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0)
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo)

        // ---- pass 1: depth only. Guarantees one winning fragment per pixel,
        // so the colour pass is order-independent and can never show mesh
        // traversal order as banding.
        gl.useProgram(depthProg)
        gl.colorMask(false, false, false, false)
        gl.depthMask(true)
        gl.depthFunc(gl.LESS)
        gl.disable(gl.BLEND)
        setGeometryUniforms(UD, g, frame.time, frame.phases)
        gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, 0)

        // ---- pass 2: colour
        gl.useProgram(prog)
        gl.colorMask(true, true, true, true)
        gl.depthMask(false)
        gl.depthFunc(gl.LEQUAL)
        gl.enable(gl.BLEND)
        setGeometryUniforms(U, g, frame.time, frame.phases)

        gl.uniform3f(U.uCam, 0, 0, dist)

        const b0 = state.blobs[0]
        const b1 = state.blobs[1]
        const kappa = (size: number) => 1.0 / (0.06 + clamp(size, 0, 1) * 0.55)

        gl.uniform4f(U.uInk,
            clamp(d.ink, 0, 1),
            clamp(d.gravity, 0, 1),
            clamp(1 - (d.shellth * 0.45 + d.wall * 0.25), 0.35, 0.94),
            clamp(d.coresoft, 0, 1))
        gl.uniform4f(U.uBlob0, kappa(b0.size), frame.phases[4], clamp(b0.amt, 0, 2), clamp(b0.tail, 0, 1))
        gl.uniform4f(U.uBlob1, kappa(b1.size), frame.phases[5], clamp(b1.amt, 0, 2), clamp(b1.tail, 0, 1))
        gl.uniform3f(U.uInkCol0, b0.col[0], b0.col[1], b0.col[2])
        gl.uniform3f(U.uInkCol1, b1.col[0], b1.col[1], b1.col[2])

        gl.uniform4f(U.uMat, clamp(d.frost, 0, 1), clamp(d.wall, 0, 1), clamp(d.shellcl, 0, 1), clamp(d.soft, 0, 1))
        gl.uniform4f(U.uLite, clamp(d.light, 0, 2), clamp(d.glare, 0, 2), clamp(d.stripw, 0.01, 1), clamp(d.strips, 0.01, 1))
        gl.uniform4f(U.uSpec, clamp(d.hiwidth, 0.01, 1), clamp(d.hiint, 0, 3), clamp(d.reflstr, 0, 3), clamp(d.curvresp, 0, 1))
        gl.uniform4f(U.uFres, clamp(d.fresf0, 0, 1), clamp(d.fresstr, 0, 4), Math.max(1.02, d.ior), clamp(d.refrstr, 0, 1))
        gl.uniform4f(U.uTone, Math.max(0.05, d.exposure), Math.max(0, d.rolloff), clamp(d.lift, 0, 0.2), clamp(d.disp, 0, 0.2))
        gl.uniform4f(U.uOut, bgLevel, frame.transparent ? 1 : 0, 0, clamp(d.studiorot, 0, 1))

        gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, 0)
    }

    function dispose() {
        gl.deleteBuffer(vbo)
        gl.deleteBuffer(ibo)
        gl.deleteProgram(prog)
        gl.deleteProgram(depthProg)
        const ext = gl.getExtension("WEBGL_lose_context")
        if (ext) ext.loseContext()
    }

    return { gl, draw, dispose }
}

/* ------------------------------------------------------------------------ *
 * 6. Component
 * ------------------------------------------------------------------------ */

/**
 * @framerSupportedLayoutWidth any
 * @framerSupportedLayoutHeight any
 * @framerIntrinsicWidth 520
 * @framerIntrinsicHeight 520
 * @framerDisableUnlink
 */
export default function OrganicO(props: any) {
    const {
        presetAName = "t1",
        presetBName = "t2",
        presetAJson = "",
        presetBJson = "",
        scrollStart = 0,
        scrollEnd = 1,
        transparentBg = true,
        interactive = false,
        quality = 1,
        scale = 1,
        freeze = false,
        style,
    } = props

    const hostRef = useRef<HTMLDivElement | null>(null)
    const canvasRef = useRef<HTMLCanvasElement | null>(null)
    const { scrollYProgress } = useScroll()

    /* Each endpoint is normalised once, when the preset actually changes —
       never per frame. */
    const A = useMemo(
        () => toEndpoint(resolvePreset(presetAJson, presetAName, PRESETS.t1)),
        [presetAJson, presetAName]
    )
    const B = useMemo(
        () => toEndpoint(resolvePreset(presetBJson, presetBName, PRESETS.t2)),
        [presetBJson, presetBName]
    )

    /* Mutable frame state. Deliberately NOT React state: nothing here may
       trigger a re-render, so the RAF loop never touches the React tree. */
    const live = useRef({
        A,
        B,
        progress: 0,
        transparent: !!transparentBg,
        scale: 1,
        dpr: 1,
        freeze: false,
        interactive: false,
        visible: true,
        dragYaw: 0,
        dragPitch: 0,
    })

    live.current.A = A
    live.current.B = B
    live.current.transparent = !!transparentBg
    live.current.scale = clamp(Number(scale) || 1, 0.2, 5)
    live.current.dpr = clamp(Number(quality) || 1, 0.5, 3)
    live.current.freeze = !!freeze
    live.current.interactive = !!interactive

    // ---- scroll, coalesced to one write per frame (no state updates) -----
    const applyProgress = useCallback(
        (v: number) => {
            const span = Math.max(1e-6, scrollEnd - scrollStart)
            live.current.progress = clamp((v - scrollStart) / span, 0, 1)
        },
        [scrollStart, scrollEnd]
    )

    useMotionValueEvent(scrollYProgress, "change", applyProgress)
    useEffect(() => {
        applyProgress(scrollYProgress.get())
    }, [applyProgress, scrollYProgress])

    // ---- the single GL loop ------------------------------------------------
    useEffect(() => {
        const canvas = canvasRef.current
        const host = hostRef.current
        if (!canvas || !host) return

        let engine: Engine
        try {
            engine = createEngine(canvas)
        } catch (err) {
            // Fail quietly in Framer rather than tearing down the page.
            if (typeof console !== "undefined") console.warn(String(err))
            return
        }

        let raf = 0
        let running = true
        let last = 0
        let clock = 0
        let w = 0
        let h = 0

        // reused every frame: the render loop allocates nothing
        const frameState = makeFrameState()
        const geo = makeGeo()

        const resize = () => {
            const r = host.getBoundingClientRect()
            const dpr = live.current.dpr
            const nw = Math.max(1, Math.round(r.width * dpr))
            const nh = Math.max(1, Math.round(r.height * dpr))
            if (nw !== w || nh !== h) {
                w = nw
                h = nh
                canvas.width = w
                canvas.height = h
            }
        }

        const ro =
            typeof ResizeObserver !== "undefined"
                ? new ResizeObserver(() => resize())
                : null
        ro?.observe(host)

        const io =
            typeof IntersectionObserver !== "undefined"
                ? new IntersectionObserver(
                      ([e]) => {
                          live.current.visible = e.isIntersecting
                      },
                      { rootMargin: "140px" }
                  )
                : null
        io?.observe(host)

        const onLost = (e: Event) => {
            e.preventDefault()
            running = false
        }
        canvas.addEventListener("webglcontextlost", onLost, false)

        resize()

        const frame = (now: number) => {
            raf = requestAnimationFrame(frame)
            if (!running) return

            const dt = last ? Math.min(0.05, (now - last) / 1000) : 0
            last = now

            const L = live.current
            if (!L.visible) return
            if (!L.freeze) clock += dt

            resize()
            if (w < 2 || h < 2) return

            const state = blendInto(frameState, L.A, L.B, L.progress)
            const g = deriveUniforms(geo, state)
            const d = state.d

            // one global time base; `speed` is a rate, never a position jump
            const T = clock * Math.max(0, d.speed) * 0.11

            const phases = [
                T * Math.max(0, d.morphspd) * 0.42,          // morph
                T * Math.max(0, d.wobspd) * 0.55,            // wobble
                T * Math.max(0, d.morphspd) * 0.27 + 1.9,    // tri-thickness
                T * Math.max(0, d.tiltspd) * 0.31 + 0.7,     // depth
                T * state.blobs[0].speed * 1.7 + state.blobs[0].drift * 2.0, // ink 0
                T * state.blobs[1].speed * 1.7 + state.blobs[1].drift * 2.0, // ink 1
            ]

            /* Orientation only. Distance, FOV and scale are never animated.
               rz carries the preset yaw (about the hole axis) plus the slow
               spin; rx/ry carry the gentle studio sway that gives the O its
               sense of depth. */
            const ts = Math.max(0.05, d.tiltspd)
            const spin = Math.sin(T * 0.23) * clamp(d.spin, 0, 1) * 0.20
            const swayX = Math.sin(T * 0.29 * ts + 0.4) * clamp(d.tilt, 0, 1) * 0.19
            const swayY = Math.sin(T * 0.21 * ts + 1.9) * clamp(d.tilt, 0, 1) * 0.26

            engine.draw({
                g,
                state,
                time: T,
                phases,
                rx: state.view.pitch + swayX + L.dragPitch,
                ry: swayY + L.dragYaw,
                rz: state.view.yaw + spin,
                w,
                h,
                transparent: L.transparent,
                scale: L.scale,
            })
        }

        raf = requestAnimationFrame(frame)

        return () => {
            running = false
            cancelAnimationFrame(raf)
            ro?.disconnect()
            io?.disconnect()
            canvas.removeEventListener("webglcontextlost", onLost)
            engine.dispose()
        }
    }, [])

    // ---- optional drag-to-orbit -------------------------------------------
    useEffect(() => {
        const host = hostRef.current
        if (!host || !interactive) return
        let down = false
        let px = 0
        let py = 0
        const range = clamp(PRESETS.t1.dials.crange, 0, 1)

        const dn = (e: PointerEvent) => {
            down = true
            px = e.clientX
            py = e.clientY
            host.setPointerCapture?.(e.pointerId)
        }
        const mv = (e: PointerEvent) => {
            if (!down) return
            const L = live.current
            L.dragYaw += ((e.clientX - px) / 220) * range
            L.dragPitch = clamp(L.dragPitch + ((e.clientY - py) / 260) * range, -1.1, 1.1)
            px = e.clientX
            py = e.clientY
        }
        const up = (e: PointerEvent) => {
            down = false
            host.releasePointerCapture?.(e.pointerId)
        }

        host.addEventListener("pointerdown", dn)
        host.addEventListener("pointermove", mv)
        host.addEventListener("pointerup", up)
        host.addEventListener("pointercancel", up)
        return () => {
            host.removeEventListener("pointerdown", dn)
            host.removeEventListener("pointermove", mv)
            host.removeEventListener("pointerup", up)
            host.removeEventListener("pointercancel", up)
        }
    }, [interactive])

    /* Shadow/filter suppression is unconditional and applied AFTER ...style,
       so a Framer layer effect cannot reintroduce a halo around the canvas. */
    const noFx: React.CSSProperties = {
        boxShadow: "none",
        filter: "none",
        WebkitFilter: "none",
        backdropFilter: "none",
        WebkitBackdropFilter: "none",
    } as React.CSSProperties

    return (
        <div
            ref={hostRef}
            style={{
                position: "relative",
                width: "100%",
                height: "100%",
                overflow: "hidden",
                background: "transparent",
                touchAction: interactive ? "none" : "auto",
                ...style,
                ...noFx,
            }}
        >
            <canvas
                ref={canvasRef}
                style={{
                    display: "block",
                    width: "100%",
                    height: "100%",
                    background: "transparent",
                    pointerEvents: interactive ? "auto" : "none",
                    ...noFx,
                }}
            />
        </div>
    )
}

addPropertyControls(OrganicO, {
    presetAName: {
        type: ControlType.String,
        title: "Preset A",
        defaultValue: "t1",
        placeholder: "t1",
    },
    presetBName: {
        type: ControlType.String,
        title: "Preset B",
        defaultValue: "t2",
        placeholder: "t2",
    },
    presetAJson: {
        type: ControlType.String,
        title: "Preset A JSON",
        displayTextArea: true,
        defaultValue: "",
        placeholder: "(optional) overrides Preset A",
    },
    presetBJson: {
        type: ControlType.String,
        title: "Preset B JSON",
        displayTextArea: true,
        defaultValue: "",
        placeholder: "(optional) overrides Preset B",
    },
    scrollStart: {
        type: ControlType.Number,
        title: "Scroll Start",
        min: 0, max: 1, step: 0.01, defaultValue: 0,
    },
    scrollEnd: {
        type: ControlType.Number,
        title: "Scroll End",
        min: 0, max: 1, step: 0.01, defaultValue: 1,
    },
    transparentBg: {
        type: ControlType.Boolean,
        title: "Transparent BG",
        defaultValue: true,
    },
    interactive: {
        type: ControlType.Boolean,
        title: "Interactive",
        defaultValue: false,
    },
    quality: {
        type: ControlType.Number,
        title: "Quality",
        min: 0.5, max: 3, step: 0.5, defaultValue: 1,
        description: "Device pixel ratio. 1 is the intended production value.",
    },
    scale: {
        type: ControlType.Number,
        title: "Scale",
        min: 0.2, max: 5, step: 0.05, defaultValue: 1,
        description: "Static framing only — never animated.",
    },
    freeze: {
        type: ControlType.Boolean,
        title: "Freeze",
        defaultValue: false,
    },
})
