import Metal
import MetalKit
import QuartzCore
import simd

final class Renderer: NSObject, MTKViewDelegate {
    let device: MTLDevice
    let camera = Camera()

    private let commandQueue: MTLCommandQueue
    private let solver: FluidSolver
    private let particles: ParticleSystem
    private let params: SimulationParams

    private let raymarchPSO: MTLRenderPipelineState
    private let particlePSO: MTLRenderPipelineState

    // Wing geometry (world units, domain is 2 x 1 x 1 centered at origin)
    private let wingCenter = SIMD3<Float>(-0.25, 0.0, 0.0)
    private let wingChord: Float = 0.7
    private let wingHalfSpan: Float = 0.33

    private var simTime: Float = 0
    private var needsReset = true
    private var frameCounter = 0
    private var lastStatsTime = CACurrentMediaTime()
    private var lastCommandBuffer: MTLCommandBuffer?

    init(view: MTKView, params: SimulationParams) {
        guard let device = view.device ?? MTLCreateSystemDefaultDevice() else {
            fatalError("Metal is not supported on this machine")
        }
        self.device = device
        self.params = params
        view.device = device

        guard let queue = device.makeCommandQueue() else {
            fatalError("Failed to create a command queue")
        }
        commandQueue = queue

        // Compile shaders from the bundled source file
        guard let url = Bundle.module.url(forResource: "Shaders", withExtension: "metal"),
              let source = try? String(contentsOf: url, encoding: .utf8) else {
            fatalError("Shaders.metal not found in the bundle")
        }
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: source, options: nil)
        } catch {
            fatalError("Shader compilation failed: \(error)")
        }

        do {
            solver = try FluidSolver(device: device, library: library)
            particles = try ParticleSystem(device: device, library: library, domainSize: solver.domainSize)
        } catch {
            fatalError("Pipeline creation failed: \(error)")
        }

        // Raymarch pipeline
        do {
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = library.makeFunction(name: "fullscreenVS")
            desc.fragmentFunction = library.makeFunction(name: "raymarchFS")
            desc.colorAttachments[0].pixelFormat = view.colorPixelFormat
            raymarchPSO = try! device.makeRenderPipelineState(descriptor: desc)
        }

        // Particle pipeline with additive blending
        do {
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = library.makeFunction(name: "particleVS")
            desc.fragmentFunction = library.makeFunction(name: "particleFS")
            let att = desc.colorAttachments[0]!
            att.pixelFormat = view.colorPixelFormat
            att.isBlendingEnabled = true
            att.rgbBlendOperation = .add
            att.alphaBlendOperation = .add
            att.sourceRGBBlendFactor = .one
            att.destinationRGBBlendFactor = .one
            att.sourceAlphaBlendFactor = .one
            att.destinationAlphaBlendFactor = .one
            particlePSO = try! device.makeRenderPipelineState(descriptor: desc)
        }

        super.init()
    }

    // MARK: - Uniforms

    private func worldToWingMatrix() -> simd_float4x4 {
        let aoa = params.angleOfAttackDeg * .pi / 180.0
        let yaw = params.yawDeg * .pi / 180.0
        // Inverse of: translate(center) * rotY(yaw) * rotZ(-aoa)
        return rotationZ(aoa) * rotationY(-yaw) * translationMatrix(-wingCenter)
    }

    private func makeSimUniforms(dt: Float) -> SimUniforms {
        var u = SimUniforms()
        u.dt = dt
        u.time = simTime
        u.viscosity = params.viscosity
        u.flowSpeed = params.flowSpeed
        u.confinement = params.confinement
        u.dyeAmount = params.dyeAmount
        u.worldToWing = worldToWingMatrix()
        u.gridSize = SIMD4<Float>(
            Float(solver.gridSize.width),
            Float(solver.gridSize.height),
            Float(solver.gridSize.depth), 0)
        u.domainSize = SIMD4<Float>(solver.domainSize, 0)
        u.wing = SIMD4<Float>(wingChord, wingHalfSpan, 0, 0)
        return u
    }

    private func makeRenderUniforms(aspect: Float) -> RenderUniforms {
        var r = RenderUniforms()
        r.viewProj = camera.viewProjection(aspect: aspect)
        r.worldToWing = worldToWingMatrix()
        r.camPos = SIMD4<Float>(camera.position, 0)
        r.camRight = SIMD4<Float>(camera.right, aspect)
        r.camUp = SIMD4<Float>(camera.up, tan(camera.fovyRadians * 0.5))
        r.camFwd = SIMD4<Float>(camera.forward, 0)
        r.domainSize = SIMD4<Float>(solver.domainSize, 0)
        r.wing = SIMD4<Float>(wingChord, wingHalfSpan, 0, 0)
        r.misc = SIMD4<Float>(Float(params.mode.rawValue), params.exposure, simTime, 0)
        return r
    }

    // MARK: - MTKViewDelegate

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        let dt: Float = 1.0 / 60.0

        if params.resetRequested {
            params.resetRequested = false
            needsReset = true
        }

        if needsReset {
            // Ensure the GPU is idle before rewriting the shared particle buffer
            lastCommandBuffer?.waitUntilCompleted()
            particles.seedCPU()
            simTime = 0
        }

        guard let commandBuffer = commandQueue.makeCommandBuffer() else { return }

        let simUniforms = makeSimUniforms(dt: dt)

        if needsReset {
            solver.reset(commandBuffer: commandBuffer, uniforms: simUniforms)
            needsReset = false
        }

        if !params.isPaused {
            solver.step(
                commandBuffer: commandBuffer,
                uniforms: simUniforms,
                computeQ: params.mode == .qCriterion)
            if params.showParticles {
                particles.update(
                    commandBuffer: commandBuffer,
                    uniforms: simUniforms,
                    velocity: solver.currentVelocity)
            }
            simTime += dt
        }

        // Render
        if let rpd = view.currentRenderPassDescriptor,
           let drawable = view.currentDrawable,
           let enc = commandBuffer.makeRenderCommandEncoder(descriptor: rpd) {

            let aspect = Float(view.drawableSize.width / max(view.drawableSize.height, 1))
            var renderUniforms = makeRenderUniforms(aspect: aspect)

            enc.setRenderPipelineState(raymarchPSO)
            enc.setFragmentBytes(&renderUniforms, length: MemoryLayout<RenderUniforms>.stride, index: 0)
            enc.setFragmentTexture(solver.vorticityTex, index: 0)
            enc.setFragmentTexture(solver.currentDye, index: 1)
            enc.setFragmentTexture(solver.qTex, index: 2)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)

            if params.showParticles {
                enc.setRenderPipelineState(particlePSO)
                enc.setVertexBuffer(particles.buffer, offset: 0, index: 0)
                enc.setVertexBytes(&renderUniforms, length: MemoryLayout<RenderUniforms>.stride, index: 1)
                enc.setVertexTexture(solver.currentVelocity, index: 0)
                enc.drawPrimitives(type: .point, vertexStart: 0, vertexCount: particles.count)
            }

            enc.endEncoding()
            commandBuffer.present(drawable)
        }

        commandBuffer.commit()
        lastCommandBuffer = commandBuffer

        updateStats()
    }

    private func updateStats() {
        frameCounter += 1
        let now = CACurrentMediaTime()
        let elapsed = now - lastStatsTime
        if elapsed >= 0.5 {
            let fps = Double(frameCounter) / elapsed
            frameCounter = 0
            lastStatsTime = now
            params.statusText = String(format: "Time: %.2f s    %.1f fps", simTime, fps)
        }
    }
}
