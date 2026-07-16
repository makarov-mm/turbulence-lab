# Turbulence Lab: NACA 0012 in 3D (Swift + Metal)

[![GitHub Sponsors](https://img.shields.io/github/sponsors/makarov-mm?style=flat&logo=github)](https://github.com/sponsors/makarov-mm)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Swift](https://img.shields.io/badge/Swift-F05138?logo=swift&logoColor=white)
![Metal](https://img.shields.io/badge/Metal-000000?logo=apple&logoColor=white)
![macOS](https://img.shields.io/badge/macOS-000000?logo=apple&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/makarov-mm/)
[![Threads](https://img.shields.io/badge/Threads-000000?logo=threads&logoColor=white)](https://www.threads.net/@m.m.makarov)
[![Instagram](https://img.shields.io/badge/Instagram-E4405F?logo=instagram&logoColor=white)](https://www.instagram.com/m.m.makarov/)

Real-time 3D incompressible Navier-Stokes simulation of flow around a NACA 0012 wing at high angle of attack, running entirely on the GPU. This is the 3D successor of the classic 2D VB6 version: same numerics (semi-Lagrangian advection + Jacobi pressure projection), but with a full 3D grid, volume rendering and interactive wing rotation.

## Screenshot

![Screenshot](screenshot.png)

## Requirements

- macOS 13 or later
- Apple silicon strongly recommended (M1 or newer)
- Xcode 15+ or a recent Swift toolchain

## Build and run

Quick run:

```bash
cd TurbulenceLab
swift run -c release
```

Build a standalone app bundle:

```bash
./build.sh          # release build + dist/TurbulenceLab.app
./build.sh run      # build and launch immediately
./build.sh clean    # remove build artifacts
```

The script compiles the package in release mode, assembles `dist/TurbulenceLab.app` with a proper Info.plist and the shader resource bundle, and applies an ad-hoc code signature so the app can be launched from Finder.

Or open `Package.swift` in Xcode and run the `TurbulenceLab` scheme (select My Mac as the destination).

## Controls

| Input                          | Action                                  |
|--------------------------------|-----------------------------------------|
| Left mouse drag                | Rotate the wing relative to the flow (vertical = angle of attack, horizontal = yaw) |
| Option + drag or right drag    | Orbit the camera                        |
| Scroll wheel                   | Zoom                                    |
| Sidebar sliders                | All fluid and rendering parameters, applied in real time |

## Visualization modes

1. **Vorticity**: volume rendering of vorticity magnitude with a fire colormap. Shear layers and the separated wake glow like smoke.
2. **Q-criterion**: dimensionless Q = 0.5 (|Omega|^2 - |S|^2), rendered as dense semi-transparent structures colored by the local vorticity direction. Best for spotting coherent vortex cores (leading-edge vortex, tip vortices).
3. **Dye**: colored dye sheets injected at the inlet and advected through the domain, similar to streaklines in a wind tunnel.

Tracer particles (200k, additively blended, colored by local speed) can be toggled on top of any mode.

## Simulation details

- Grid: 128 x 64 x 64 cells (cubic cells), domain 2 x 1 x 1
- Semi-Lagrangian advection with RK2 backtrace (unconditionally stable)
- Pressure projection: 26 Jacobi iterations with a warm start from the previous frame
- Vorticity confinement to counteract numerical dissipation
- Explicit clamped Laplacian diffusion for the viscosity slider (at low viscosity, numerical diffusion dominates, as in any first-order semi-Lagrangian scheme)
- Wing: analytic NACA 0012 signed distance field, extruded along the span. Rotation is applied by transforming sample points into the wing frame, so rotating the wing costs nothing
- Boundary conditions: fixed inflow with a small time-dependent perturbation, free-slip side walls, open outflow, no-slip on the wing
- Rendering: single-pass fragment shader that sphere-traces the wing SDF and raymarches the volume in front of it (128 jittered steps, emission-absorption compositing), plus a point-sprite pass for particles

## Tuning

- Grid resolution: `gridSize` and the texture dimensions in `FluidSolver.swift` (keep cells cubic: width/depth ratios must match `domainSize`)
- Jacobi iterations: `jacobiIterations` in `FluidSolver.swift`
- Particle count: `count` in `ParticleSystem.swift`
- Raymarch quality: `STEPS` in `raymarchFS` in `Shaders.metal`

## Known simplifications

- The pressure solve does not treat the wing as an internal Neumann boundary; velocity is simply zeroed inside the solid before and after projection. This is standard for real-time demos and looks correct, but do not use it for lift/drag numbers.
- Particles are blended additively without depth testing against the wing, so a few may shine through it at grazing angles.

## License

MIT License

Copyright (c) 2026 Mykhailo Makarov

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Support

If you found this project interesting or useful, you can support my work:

[![GitHub Sponsors](https://img.shields.io/github/sponsors/makarov-mm?style=flat&logo=github)](https://github.com/sponsors/makarov-mm)
