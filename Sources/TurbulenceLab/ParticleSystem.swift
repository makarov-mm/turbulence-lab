import Metal
import simd

final class ParticleSystem {
    let count = 200_000

    let buffer: MTLBuffer
    private let updatePSO: MTLComputePipelineState
    private let domainSize: SIMD3<Float>

    init(device: MTLDevice, library: MTLLibrary, domainSize: SIMD3<Float>) throws {
        self.domainSize = domainSize
        guard let buf = device.makeBuffer(
            length: count * MemoryLayout<SIMD4<Float>>.stride,
            options: .storageModeShared) else {
            fatalError("Failed to allocate particle buffer")
        }
        buffer = buf

        guard let fn = library.makeFunction(name: "updateParticles") else {
            fatalError("Missing kernel function: updateParticles")
        }
        updatePSO = try device.makeComputePipelineState(function: fn)

        seedCPU()
    }

    func seedCPU() {
        let ptr = buffer.contents().bindMemory(to: SIMD4<Float>.self, capacity: count)
        for i in 0..<count {
            let x = (Float.random(in: 0...1) - 0.5) * domainSize.x * 0.98
            let y = (Float.random(in: 0...1) - 0.5) * domainSize.y * 0.92
            let z = (Float.random(in: 0...1) - 0.5) * domainSize.z * 0.92
            let life = Float.random(in: 0.2...8.0)
            ptr[i] = SIMD4<Float>(x, y, z, life)
        }
    }

    func update(commandBuffer: MTLCommandBuffer, uniforms: SimUniforms, velocity: MTLTexture) {
        var u = uniforms
        var n = UInt32(count)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(updatePSO)
        enc.setBuffer(buffer, offset: 0, index: 0)
        enc.setBytes(&u, length: MemoryLayout<SimUniforms>.stride, index: 1)
        enc.setBytes(&n, length: MemoryLayout<UInt32>.stride, index: 2)
        enc.setTexture(velocity, index: 0)
        let tg = MTLSize(width: 256, height: 1, depth: 1)
        let groups = MTLSize(width: (count + 255) / 256, height: 1, depth: 1)
        enc.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
        enc.endEncoding()
    }
}
