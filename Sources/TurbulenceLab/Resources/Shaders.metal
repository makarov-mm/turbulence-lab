#include <metal_stdlib>
using namespace metal;

// ============================================================
// Shared uniform structures (must match the Swift definitions)
// ============================================================

struct SimUniforms {
    float dt;
    float time;
    float viscosity;
    float flowSpeed;

    float confinement;
    float dyeAmount;
    float pad0;
    float pad1;

    float4x4 worldToWing;

    float4 gridSize;    // xyz = grid dimensions
    float4 domainSize;  // xyz = physical domain extents
    float4 wing;        // x = chord, y = half span
};

struct RenderUniforms {
    float4x4 viewProj;
    float4x4 worldToWing;
    float4 camPos;      // xyz = camera position
    float4 camRight;    // xyz = right vector,  w = aspect ratio
    float4 camUp;       // xyz = up vector,     w = tan(fov / 2)
    float4 camFwd;      // xyz = forward vector
    float4 domainSize;  // xyz = physical domain extents
    float4 wing;        // x = chord, y = half span
    float4 misc;        // x = mode, y = exposure, z = time
};

constexpr sampler linSampler(coord::normalized, address::clamp_to_edge, filter::linear);

// ============================================================
// Helpers
// ============================================================

inline float3 cellUVW(uint3 gid, float3 grid) {
    return (float3(gid) + 0.5) / grid;
}

inline float3 uvwToWorld(float3 uvw, float3 dom) {
    return (uvw - 0.5) * dom;
}

inline float3 worldToUVW(float3 p, float3 dom) {
    return p / dom + 0.5;
}

inline bool outOfGrid(uint3 gid, float4 gridSize) {
    return gid.x >= uint(gridSize.x) || gid.y >= uint(gridSize.y) || gid.z >= uint(gridSize.z);
}

inline float hash11(uint n) {
    n = (n << 13u) ^ n;
    n = n * (n * n * 15731u + 789221u) + 1376312589u;
    return float(n & 0x7fffffffu) / float(0x7fffffff);
}

inline float3 hsv2rgb(float3 c) {
    float4 K = float4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    float3 p = fabs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}

inline float3 fireColor(float t) {
    t = clamp(t, 0.0, 1.0);
    float3 c = mix(float3(0.0), float3(0.55, 0.05, 0.05), smoothstep(0.0, 0.30, t));
    c = mix(c, float3(1.00, 0.45, 0.08), smoothstep(0.30, 0.65, t));
    c = mix(c, float3(1.00, 0.95, 0.80), smoothstep(0.65, 1.00, t));
    return c;
}

// ============================================================
// NACA 0012 wing signed distance field
// Local frame: x along the chord (leading edge at -chord/2),
// y = thickness direction, z = span direction.
// ============================================================

inline float nacaHalfThickness(float xc) {
    float s = sqrt(max(xc, 0.0));
    float x2 = xc * xc;
    return 0.6 * (0.2969 * s - 0.1260 * xc - 0.3516 * x2 + 0.2843 * x2 * xc - 0.1015 * x2 * x2);
}

inline float wingSDF(float3 pWorld, float4x4 worldToWing, float chord, float halfSpan) {
    float3 p = (worldToWing * float4(pWorld, 1.0)).xyz;
    float cx = p.x + 0.5 * chord;
    float xc = clamp(cx / chord, 0.0, 1.0);
    float t = chord * nacaHalfThickness(xc);
    float dy = fabs(p.y) - t;
    float dxOut = max(-cx, cx - chord);
    float d2d = (dxOut > 0.0) ? length(float2(dxOut, max(dy, 0.0))) : dy;
    float dz = fabs(p.z) - halfSpan;
    return max(d2d, dz);
}

inline float3 wingNormal(float3 p, float4x4 m, float chord, float halfSpan) {
    const float e = 0.0015;
    float dx = wingSDF(p + float3(e, 0, 0), m, chord, halfSpan) - wingSDF(p - float3(e, 0, 0), m, chord, halfSpan);
    float dy = wingSDF(p + float3(0, e, 0), m, chord, halfSpan) - wingSDF(p - float3(0, e, 0), m, chord, halfSpan);
    float dz = wingSDF(p + float3(0, 0, e), m, chord, halfSpan) - wingSDF(p - float3(0, 0, e), m, chord, halfSpan);
    return normalize(float3(dx, dy, dz) + 1e-6);
}

// ============================================================
// Utility kernels
// ============================================================

kernel void clearTexture(
    texture3d<float, access::write> tex [[texture(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= tex.get_width() || gid.y >= tex.get_height() || gid.z >= tex.get_depth()) return;
    tex.write(float4(0.0), gid);
}

kernel void initVelocity(
    texture3d<float, access::write> vel [[texture(0)]],
    constant SimUniforms& u [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (outOfGrid(gid, u.gridSize)) return;
    vel.write(float4(u.flowSpeed, 0.0, 0.0, 0.0), gid);
}

// ============================================================
// Semi-Lagrangian advection of velocity (RK2 backtrace)
// plus explicit viscous diffusion, clamped for stability.
// ============================================================

kernel void advectVelocity(
    texture3d<float, access::sample> velIn [[texture(0)]],
    texture3d<float, access::write>  velOut [[texture(1)]],
    constant SimUniforms& u [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (outOfGrid(gid, u.gridSize)) return;
    float3 grid = u.gridSize.xyz;
    float3 dom  = u.domainSize.xyz;

    float3 uvw = cellUVW(gid, grid);
    float3 p   = uvwToWorld(uvw, dom);

    float3 v    = velIn.sample(linSampler, uvw).xyz;
    float3 pMid = p - 0.5 * u.dt * v;
    float3 vMid = velIn.sample(linSampler, worldToUVW(pMid, dom)).xyz;
    float3 pBk  = p - u.dt * vMid;
    float3 vNew = velIn.sample(linSampler, worldToUVW(pBk, dom)).xyz;

    // Explicit Laplacian diffusion. The coefficient is clamped so the
    // scheme stays stable; numerical diffusion dominates at low nu anyway.
    float dx = dom.x / grid.x;
    float k = min(u.viscosity * u.dt / (dx * dx), 0.16);
    if (k > 0.0) {
        float3 t = 1.0 / grid;
        float3 sum =
              velIn.sample(linSampler, uvw + float3( t.x, 0, 0)).xyz
            + velIn.sample(linSampler, uvw + float3(-t.x, 0, 0)).xyz
            + velIn.sample(linSampler, uvw + float3(0,  t.y, 0)).xyz
            + velIn.sample(linSampler, uvw + float3(0, -t.y, 0)).xyz
            + velIn.sample(linSampler, uvw + float3(0, 0,  t.z)).xyz
            + velIn.sample(linSampler, uvw + float3(0, 0, -t.z)).xyz;
        vNew += k * (sum - 6.0 * vNew);
    }

    velOut.write(float4(vNew, 0.0), gid);
}

// ============================================================
// Vorticity: omega = curl(v). Stores xyz = curl, w = |curl|.
// ============================================================

inline float3 readVel(texture3d<float, access::read> t, int3 c, int3 mx) {
    c = clamp(c, int3(0), mx);
    return t.read(uint3(c)).xyz;
}

kernel void computeVorticity(
    texture3d<float, access::read>  vel  [[texture(0)]],
    texture3d<float, access::write> vort [[texture(1)]],
    constant SimUniforms& u [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (outOfGrid(gid, u.gridSize)) return;
    int3 c  = int3(gid);
    int3 mx = int3(u.gridSize.xyz) - 1;
    float dx = u.domainSize.x / u.gridSize.x;
    float inv2dx = 0.5 / dx;

    float3 vr = readVel(vel, c + int3(1, 0, 0), mx);
    float3 vl = readVel(vel, c - int3(1, 0, 0), mx);
    float3 vt = readVel(vel, c + int3(0, 1, 0), mx);
    float3 vb = readVel(vel, c - int3(0, 1, 0), mx);
    float3 vf = readVel(vel, c + int3(0, 0, 1), mx);
    float3 vk = readVel(vel, c - int3(0, 0, 1), mx);

    float3 w;
    w.x = ((vt.z - vb.z) - (vf.y - vk.y)) * inv2dx;
    w.y = ((vf.x - vk.x) - (vr.z - vl.z)) * inv2dx;
    w.z = ((vr.y - vl.y) - (vt.x - vb.x)) * inv2dx;

    vort.write(float4(w, length(w)), gid);
}

// ============================================================
// Vorticity confinement force + boundary conditions + wing mask
// ============================================================

kernel void confineAndBounds(
    texture3d<float, access::read>  velIn  [[texture(0)]],
    texture3d<float, access::read>  vort   [[texture(1)]],
    texture3d<float, access::write> velOut [[texture(2)]],
    constant SimUniforms& u [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (outOfGrid(gid, u.gridSize)) return;
    int3 c  = int3(gid);
    int3 mx = int3(u.gridSize.xyz) - 1;
    float3 grid = u.gridSize.xyz;
    float3 dom  = u.domainSize.xyz;
    float dx = dom.x / grid.x;

    float3 v = velIn.read(gid).xyz;

    // Vorticity confinement: F = eps * dx * (N x omega)
    if (u.confinement > 0.0) {
        float4 wC = vort.read(gid);
        float gxp = vort.read(uint3(clamp(c + int3(1,0,0), int3(0), mx))).w;
        float gxm = vort.read(uint3(clamp(c - int3(1,0,0), int3(0), mx))).w;
        float gyp = vort.read(uint3(clamp(c + int3(0,1,0), int3(0), mx))).w;
        float gym = vort.read(uint3(clamp(c - int3(0,1,0), int3(0), mx))).w;
        float gzp = vort.read(uint3(clamp(c + int3(0,0,1), int3(0), mx))).w;
        float gzm = vort.read(uint3(clamp(c - int3(0,0,1), int3(0), mx))).w;
        float3 eta = float3(gxp - gxm, gyp - gym, gzp - gzm) * (0.5 / dx);
        float3 N = eta / (length(eta) + 1e-5);
        v += u.dt * u.confinement * dx * cross(N, wC.xyz);
    }

    float3 uvw = cellUVW(gid, grid);

    // Inflow with a tiny time-dependent perturbation to break symmetry
    if (gid.x < 2) {
        float py = 0.02 * u.flowSpeed * sin(6.2832 * (uvw.z * 3.0 + 0.37 * u.time));
        float pz = 0.02 * u.flowSpeed * sin(6.2832 * (uvw.y * 3.0 - 0.29 * u.time));
        v = float3(u.flowSpeed, py, pz);
    }

    // Free-slip side walls
    if (gid.y == 0 || gid.y == uint(mx.y)) v.y = 0.0;
    if (gid.z == 0 || gid.z == uint(mx.z)) v.z = 0.0;

    // Solid wing: no-slip
    float3 p = uvwToWorld(uvw, dom);
    if (wingSDF(p, u.worldToWing, u.wing.x, u.wing.y) < 0.0) {
        v = float3(0.0);
    }

    velOut.write(float4(v, 0.0), gid);
}

// ============================================================
// Pressure projection: divergence, Jacobi, gradient subtraction
// ============================================================

kernel void computeDivergence(
    texture3d<float, access::read>  vel [[texture(0)]],
    texture3d<float, access::write> div [[texture(1)]],
    constant SimUniforms& u [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (outOfGrid(gid, u.gridSize)) return;
    int3 c  = int3(gid);
    int3 mx = int3(u.gridSize.xyz) - 1;
    float dx = u.domainSize.x / u.gridSize.x;
    float inv2dx = 0.5 / dx;

    float vx = readVel(vel, c + int3(1,0,0), mx).x - readVel(vel, c - int3(1,0,0), mx).x;
    float vy = readVel(vel, c + int3(0,1,0), mx).y - readVel(vel, c - int3(0,1,0), mx).y;
    float vz = readVel(vel, c + int3(0,0,1), mx).z - readVel(vel, c - int3(0,0,1), mx).z;

    div.write(float4((vx + vy + vz) * inv2dx), gid);
}

kernel void jacobiPressure(
    texture3d<float, access::read>  pIn  [[texture(0)]],
    texture3d<float, access::read>  div  [[texture(1)]],
    texture3d<float, access::write> pOut [[texture(2)]],
    constant SimUniforms& u [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (outOfGrid(gid, u.gridSize)) return;
    int3 c  = int3(gid);
    int3 mx = int3(u.gridSize.xyz) - 1;
    float dx = u.domainSize.x / u.gridSize.x;

    float l = pIn.read(uint3(clamp(c - int3(1,0,0), int3(0), mx))).x;
    float r = pIn.read(uint3(clamp(c + int3(1,0,0), int3(0), mx))).x;
    float b = pIn.read(uint3(clamp(c - int3(0,1,0), int3(0), mx))).x;
    float t = pIn.read(uint3(clamp(c + int3(0,1,0), int3(0), mx))).x;
    float k = pIn.read(uint3(clamp(c - int3(0,0,1), int3(0), mx))).x;
    float f = pIn.read(uint3(clamp(c + int3(0,0,1), int3(0), mx))).x;
    float d = div.read(gid).x;

    pOut.write(float4((l + r + b + t + k + f - d * dx * dx) / 6.0), gid);
}

kernel void subtractGradient(
    texture3d<float, access::read>  velIn  [[texture(0)]],
    texture3d<float, access::read>  press  [[texture(1)]],
    texture3d<float, access::write> velOut [[texture(2)]],
    constant SimUniforms& u [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (outOfGrid(gid, u.gridSize)) return;
    int3 c  = int3(gid);
    int3 mx = int3(u.gridSize.xyz) - 1;
    float3 grid = u.gridSize.xyz;
    float3 dom  = u.domainSize.xyz;
    float dx = dom.x / grid.x;
    float inv2dx = 0.5 / dx;

    float pr = press.read(uint3(clamp(c + int3(1,0,0), int3(0), mx))).x;
    float pl = press.read(uint3(clamp(c - int3(1,0,0), int3(0), mx))).x;
    float pt = press.read(uint3(clamp(c + int3(0,1,0), int3(0), mx))).x;
    float pb = press.read(uint3(clamp(c - int3(0,1,0), int3(0), mx))).x;
    float pf = press.read(uint3(clamp(c + int3(0,0,1), int3(0), mx))).x;
    float pk = press.read(uint3(clamp(c - int3(0,0,1), int3(0), mx))).x;

    float3 v = velIn.read(gid).xyz;
    v -= float3(pr - pl, pt - pb, pf - pk) * inv2dx;

    float3 p = uvwToWorld(cellUVW(gid, grid), dom);
    if (wingSDF(p, u.worldToWing, u.wing.x, u.wing.y) < 0.0) {
        v = float3(0.0);
    }

    velOut.write(float4(v, 0.0), gid);
}

// ============================================================
// Dye advection and injection (colored sheets at the inlet)
// ============================================================

kernel void advectDye(
    texture3d<float, access::sample> dyeIn  [[texture(0)]],
    texture3d<float, access::sample> vel    [[texture(1)]],
    texture3d<float, access::write>  dyeOut [[texture(2)]],
    constant SimUniforms& u [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (outOfGrid(gid, u.gridSize)) return;
    float3 grid = u.gridSize.xyz;
    float3 dom  = u.domainSize.xyz;

    float3 uvw = cellUVW(gid, grid);
    float3 p   = uvwToWorld(uvw, dom);
    float3 v   = vel.sample(linSampler, uvw).xyz;
    float3 pBk = p - u.dt * v;

    float4 d = dyeIn.sample(linSampler, worldToUVW(pBk, dom));
    d *= 0.996;

    if (gid.x <= 1) {
        float stripes = pow(0.5 + 0.5 * sin(uvw.y * 3.14159 * 18.0), 12.0);
        float zMask = smoothstep(0.05, 0.18, uvw.z) * smoothstep(0.95, 0.82, uvw.z);
        float a = u.dyeAmount * stripes * zMask;
        float3 col = hsv2rgb(float3(fract(uvw.y * 2.0 + 0.55), 0.75, 1.0));
        d = max(d, float4(col * a, a));
    }

    dyeOut.write(d, gid);
}

// ============================================================
// Q-criterion: Q = 0.5 * (|Omega|^2 - |S|^2), normalized by
// (flowSpeed / dx)^2 so the render threshold is dimensionless.
// ============================================================

kernel void computeQ(
    texture3d<float, access::read>  vel [[texture(0)]],
    texture3d<float, access::write> qt  [[texture(1)]],
    constant SimUniforms& u [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (outOfGrid(gid, u.gridSize)) return;
    int3 c  = int3(gid);
    int3 mx = int3(u.gridSize.xyz) - 1;
    float dx = u.domainSize.x / u.gridSize.x;
    float inv2dx = 0.5 / dx;

    float3 vr = readVel(vel, c + int3(1,0,0), mx);
    float3 vl = readVel(vel, c - int3(1,0,0), mx);
    float3 vt = readVel(vel, c + int3(0,1,0), mx);
    float3 vb = readVel(vel, c - int3(0,1,0), mx);
    float3 vf = readVel(vel, c + int3(0,0,1), mx);
    float3 vk = readVel(vel, c - int3(0,0,1), mx);

    // Velocity gradient tensor J, rows = d(vel)/d(x, y, z)
    float3 dvdx = (vr - vl) * inv2dx;
    float3 dvdy = (vt - vb) * inv2dx;
    float3 dvdz = (vf - vk) * inv2dx;

    float3x3 J = float3x3(dvdx, dvdy, dvdz); // columns are dvdx, dvdy, dvdz
    float3x3 Jt = transpose(J);
    float3x3 S = 0.5 * (J + Jt);
    float3x3 W = 0.5 * (J - Jt);

    float s2 = 0.0, w2 = 0.0;
    for (int i = 0; i < 3; i++) {
        s2 += dot(S[i], S[i]);
        w2 += dot(W[i], W[i]);
    }

    float q = 0.5 * (w2 - s2);
    float fs = max(u.flowSpeed, 0.05);
    float qn = q * (dx * dx) / (fs * fs);
    qt.write(float4(qn), gid);
}

// ============================================================
// Tracer particles
// ============================================================

kernel void updateParticles(
    device float4* particles [[buffer(0)]],
    constant SimUniforms& u [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    texture3d<float, access::sample> vel [[texture(0)]],
    uint id [[thread_position_in_grid]])
{
    if (id >= count) return;

    float4 pr = particles[id];
    float3 p = pr.xyz;
    float life = pr.w;
    float3 dom = u.domainSize.xyz;

    float3 v = vel.sample(linSampler, worldToUVW(p, dom)).xyz;
    p += v * u.dt;
    life -= u.dt;

    bool dead =
        life <= 0.0 ||
        p.x >  0.5 * dom.x - 0.005 ||
        fabs(p.y) > 0.5 * dom.y ||
        fabs(p.z) > 0.5 * dom.z ||
        wingSDF(p, u.worldToWing, u.wing.x, u.wing.y) < 0.002;

    if (dead) {
        uint seed = id * 4u + uint(u.time * 977.0);
        float r1 = hash11(seed + 1u);
        float r2 = hash11(seed + 2u);
        float r3 = hash11(seed + 3u);
        float r4 = hash11(seed + 4u);
        p = float3(
            -0.5 * dom.x + 0.01 + 0.15 * r3,
            (r1 - 0.5) * 0.92 * dom.y,
            (r2 - 0.5) * 0.92 * dom.z);
        life = 2.0 + 6.0 * r4;
    }

    particles[id] = float4(p, life);
}

// ============================================================
// Fullscreen volume raymarching (vorticity / Q-criterion / dye)
// with a sphere-traced wing composited into the volume.
// ============================================================

struct VSOut {
    float4 pos [[position]];
    float2 ndc;
};

vertex VSOut fullscreenVS(uint vid [[vertex_id]]) {
    float2 v[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VSOut o;
    o.pos = float4(v[vid], 0.0, 1.0);
    o.ndc = v[vid];
    return o;
}

inline float2 boxIntersect(float3 ro, float3 rd, float3 h) {
    float3 inv = 1.0 / rd;
    float3 t0 = (-h - ro) * inv;
    float3 t1 = ( h - ro) * inv;
    float3 tmn = min(t0, t1);
    float3 tmx = max(t0, t1);
    return float2(max(max(tmn.x, tmn.y), tmn.z), min(min(tmx.x, tmx.y), tmx.z));
}

inline float3 backgroundColor(float3 rd) {
    float g = 0.5 + 0.5 * rd.y;
    return mix(float3(0.015, 0.018, 0.030), float3(0.045, 0.060, 0.095), g);
}

fragment float4 raymarchFS(
    VSOut in [[stage_in]],
    constant RenderUniforms& r [[buffer(0)]],
    texture3d<float, access::sample> vort [[texture(0)]],
    texture3d<float, access::sample> dye  [[texture(1)]],
    texture3d<float, access::sample> qtex [[texture(2)]])
{
    float aspect = r.camRight.w;
    float tf     = r.camUp.w;
    float3 rd = normalize(
        r.camFwd.xyz +
        in.ndc.x * aspect * tf * r.camRight.xyz +
        in.ndc.y * tf * r.camUp.xyz);
    float3 ro = r.camPos.xyz;

    float3 halfExtent = 0.5 * r.domainSize.xyz;
    float2 tb = boxIntersect(ro, rd, halfExtent);
    float3 bg = backgroundColor(rd);

    if (tb.y <= max(tb.x, 0.0)) {
        return float4(pow(bg, float3(1.0 / 2.2)), 1.0);
    }

    float tn = max(tb.x, 0.0);
    float tx = tb.y;

    // Sphere-trace the wing inside the box
    float tWing = 1e9;
    {
        float t = tn;
        for (int i = 0; i < 80; i++) {
            float3 p = ro + rd * t;
            float d = wingSDF(p, r.worldToWing, r.wing.x, r.wing.y);
            if (d < 0.001) { tWing = t; break; }
            t += max(d * 0.8, 0.0015);
            if (t > tx) break;
        }
    }

    int mode = int(r.misc.x);
    float exposure = r.misc.y;
    float tEnd = min(tx, tWing);

    const int STEPS = 128;
    float stepLen = (tx - tn) / float(STEPS);
    float jitter = fract(sin(dot(in.pos.xy, float2(12.9898, 78.233))) * 43758.5453);
    float t = tn + stepLen * jitter;

    float3 acc = float3(0.0);
    float T = 1.0;

    for (int i = 0; i < STEPS; i++) {
        if (t >= tEnd || T < 0.02) break;
        float3 p = ro + rd * t;
        float3 uvw = p / r.domainSize.xyz + 0.5;

        float dens = 0.0;
        float3 col = float3(0.0);

        if (mode == 0) {
            // Vorticity magnitude volume, fire colormap
            float w = vort.sample(linSampler, uvw).w;
            float s = clamp(w * 0.05, 0.0, 1.5);
            dens = s * 6.0;
            col = fireColor(min(s, 1.0));
        } else if (mode == 1) {
            // Q-criterion, colored by vorticity direction
            float qv = qtex.sample(linSampler, uvw).x;
            float s = smoothstep(0.02, 0.12, qv);
            dens = s * 14.0;
            float3 wv = vort.sample(linSampler, uvw).xyz;
            col = 0.55 + 0.45 * normalize(wv + float3(1e-5));
        } else {
            // Colored dye sheets
            float4 dv = dye.sample(linSampler, uvw);
            dens = dv.a * 9.0;
            col = (dv.a > 1e-4) ? dv.rgb / max(dv.a, 1e-4) : float3(0.0);
        }

        float a = 1.0 - exp(-dens * stepLen);
        acc += T * a * col;
        T *= 1.0 - a;
        t += stepLen;
    }

    float3 tail;
    if (tWing < tx) {
        float3 p = ro + rd * tWing;
        float3 n = wingNormal(p, r.worldToWing, r.wing.x, r.wing.y);
        float3 l = normalize(float3(-0.5, 0.85, 0.35));
        float diff = max(dot(n, l), 0.0);
        float3 hv = normalize(l - rd);
        float spec = pow(max(dot(n, hv), 0.0), 48.0);
        float rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
        float3 base = float3(0.72, 0.74, 0.78);
        tail = base * (0.12 + 0.88 * diff) + spec * 0.6 + rim * float3(0.95, 0.20, 0.12) * 0.55;
    } else {
        tail = bg;
    }

    float3 c = acc + T * tail;
    c = 1.0 - exp(-c * exposure);
    c = pow(c, float3(1.0 / 2.2));
    return float4(c, 1.0);
}

// ============================================================
// Particle rendering (additive points, colored by speed)
// ============================================================

struct PVSOut {
    float4 pos [[position]];
    float size [[point_size]];
    float3 color;
    float alpha;
};

vertex PVSOut particleVS(
    uint vid [[vertex_id]],
    const device float4* particles [[buffer(0)]],
    constant RenderUniforms& r [[buffer(1)]],
    texture3d<float, access::sample> vel [[texture(0)]])
{
    float4 pr = particles[vid];
    float4 clip = r.viewProj * float4(pr.xyz, 1.0);

    PVSOut o;
    if (clip.w <= 0.01) {
        o.pos = float4(0.0, 0.0, 2.0, 1.0); // clipped away
        o.size = 0.0;
        o.color = float3(0.0);
        o.alpha = 0.0;
        return o;
    }

    float3 uvw = pr.xyz / r.domainSize.xyz + 0.5;
    float speed = length(vel.sample(linSampler, uvw).xyz);

    o.pos = clip;
    o.size = clamp(7.0 / clip.w, 1.0, 4.0);
    o.color = mix(float3(0.20, 0.55, 1.00), float3(1.00, 0.95, 0.85), saturate(speed * 0.6));
    o.alpha = 0.45 * smoothstep(0.0, 0.4, pr.w);
    return o;
}

fragment float4 particleFS(
    PVSOut in [[stage_in]],
    float2 pc [[point_coord]])
{
    float d = length(pc - 0.5) * 2.0;
    float a = in.alpha * pow(saturate(1.0 - d), 2.0);
    return float4(in.color * a, a);
}
