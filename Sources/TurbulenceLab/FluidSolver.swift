import Metal
import simd

final class FluidSolver {
    let gridSize = MTLSize(width: 128, height: 64, depth: 64)
    let domainSize = SIMD3<Float>(2.0, 1.0, 1.0)
    let jacobiIterations = 26

    private let device: MTLDevice

    // Ping-pong textures
    private var velocityA: MTLTexture
    private var velocityB: MTLTexture
    private var pressureA: MTLTexture
    private var pressureB: MTLTexture
    private var dyeA: MTLTexture
    private var dyeB: MTLTexture

    private(set) var divergenceTex: MTLTexture
    private(set) var vorticityTex: MTLTexture
    private(set) var qTex: MTLTexture

    // Compute pipelines
    private let clearPSO: MTLComputePipelineState
    private let initVelocityPSO: MTLComputePipelineState
    private let advectVelocityPSO: MTLComputePipelineState
    private let vorticityPSO: MTLComputePipelineState
    private let confinePSO: MTLComputePipelineState
    private let divergencePSO: MTLComputePipelineState
    private let jacobiPSO: MTLComputePipelineState
    private let gradientPSO: MTLComputePipelineState
    private let dyePSO: MTLComputePipelineState
    private let qPSO: MTLComputePipelineState

    var currentVelocity: MTLTexture { velocityA }
    var currentDye: MTLTexture { dyeA }

    init(device: MTLDevice, library: MTLLibrary) throws {
        self.device = device

        let grid = gridSize
        func makeTexture(_ format: MTLPixelFormat) -> MTLTexture {
            let desc = MTLTextureDescriptor()
            desc.textureType = .type3D
            desc.pixelFormat = format
            desc.width = grid.width
            desc.height = grid.height
            desc.depth = grid.depth
            desc.usage = [.shaderRead, .shaderWrite]
            desc.storageMode = .private
            return device.makeTexture(descriptor: desc)!
        }

        velocityA = makeTexture(.rgba16Float)
        velocityB = makeTexture(.rgba16Float)
        pressureA = makeTexture(.r16Float)
        pressureB = makeTexture(.r16Float)
        dyeA = makeTexture(.rgba16Float)
        dyeB = makeTexture(.rgba16Float)
        divergenceTex = makeTexture(.r16Float)
        vorticityTex = makeTexture(.rgba16Float)
        qTex = makeTexture(.r16Float)

        func pso(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                fatalError("Missing kernel function: \(name)")
            }
            return try device.makeComputePipelineState(function: fn)
        }

        clearPSO = try pso("clearTexture")
        initVelocityPSO = try pso("initVelocity")
        advectVelocityPSO = try pso("advectVelocity")
        vorticityPSO = try pso("computeVorticity")
        confinePSO = try pso("confineAndBounds")
        divergencePSO = try pso("computeDivergence")
        jacobiPSO = try pso("jacobiPressure")
        gradientPSO = try pso("subtractGradient")
        dyePSO = try pso("advectDye")
        qPSO = try pso("computeQ")
    }

    private var threadgroup: MTLSize { MTLSize(width: 8, height: 8, depth: 4) }

    private var threadgroupCount: MTLSize {
        MTLSize(
            width: (gridSize.width + 7) / 8,
            height: (gridSize.height + 7) / 8,
            depth: (gridSize.depth + 3) / 4
        )
    }

    private func dispatch(_ enc: MTLComputeCommandEncoder, _ pso: MTLComputePipelineState) {
        enc.setComputePipelineState(pso)
        enc.dispatchThreadgroups(threadgroupCount, threadsPerThreadgroup: threadgroup)
    }

    func reset(commandBuffer: MTLCommandBuffer, uniforms: SimUniforms) {
        var u = uniforms
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setBytes(&u, length: MemoryLayout<SimUniforms>.stride, index: 0)

        enc.setTexture(velocityA, index: 0)
        dispatch(enc, initVelocityPSO)
        enc.setTexture(velocityB, index: 0)
        dispatch(enc, initVelocityPSO)

        for tex in [pressureA, pressureB, dyeA, dyeB, divergenceTex, vorticityTex, qTex] {
            enc.setTexture(tex, index: 0)
            dispatch(enc, clearPSO)
        }
        enc.endEncoding()
    }

    func step(commandBuffer: MTLCommandBuffer, uniforms: SimUniforms, computeQ: Bool) {
        var u = uniforms
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setBytes(&u, length: MemoryLayout<SimUniforms>.stride, index: 0)

        // 1. Advect velocity: A -> B
        enc.setTexture(velocityA, index: 0)
        enc.setTexture(velocityB, index: 1)
        dispatch(enc, advectVelocityPSO)

        // 2. Vorticity from B
        enc.setTexture(velocityB, index: 0)
        enc.setTexture(vorticityTex, index: 1)
        dispatch(enc, vorticityPSO)

        // 3. Confinement + inflow + walls + wing mask: B -> A
        enc.setTexture(velocityB, index: 0)
        enc.setTexture(vorticityTex, index: 1)
        enc.setTexture(velocityA, index: 2)
        dispatch(enc, confinePSO)

        // 4. Divergence of A
        enc.setTexture(velocityA, index: 0)
        enc.setTexture(divergenceTex, index: 1)
        dispatch(enc, divergencePSO)

        // 5. Jacobi pressure iterations (warm start from previous frame)
        var pIn = pressureA
        var pOut = pressureB
        for _ in 0..<jacobiIterations {
            enc.setTexture(pIn, index: 0)
            enc.setTexture(divergenceTex, index: 1)
            enc.setTexture(pOut, index: 2)
            dispatch(enc, jacobiPSO)
            swap(&pIn, &pOut)
        }
        // After an even number of swaps the latest pressure is in pIn
        pressureA = pIn
        pressureB = pOut

        // 6. Subtract pressure gradient: A -> B (final velocity)
        enc.setTexture(velocityA, index: 0)
        enc.setTexture(pressureA, index: 1)
        enc.setTexture(velocityB, index: 2)
        dispatch(enc, gradientPSO)

        // 7. Advect dye with the final velocity: dyeA -> dyeB
        enc.setTexture(dyeA, index: 0)
        enc.setTexture(velocityB, index: 1)
        enc.setTexture(dyeB, index: 2)
        dispatch(enc, dyePSO)

        // 8. Q-criterion (only when that mode is active)
        if computeQ {
            enc.setTexture(velocityB, index: 0)
            enc.setTexture(qTex, index: 1)
            dispatch(enc, qPSO)
        }

        enc.endEncoding()

        // Final velocity lives in B, make it current
        swap(&velocityA, &velocityB)
        swap(&dyeA, &dyeB)
    }
}
