import simd

// Layouts must match the structs in Shaders.metal exactly.

struct SimUniforms {
    var dt: Float = 0
    var time: Float = 0
    var viscosity: Float = 0
    var flowSpeed: Float = 0

    var confinement: Float = 0
    var dyeAmount: Float = 0
    var pad0: Float = 0
    var pad1: Float = 0

    var worldToWing: simd_float4x4 = matrix_identity_float4x4

    var gridSize: SIMD4<Float> = .zero
    var domainSize: SIMD4<Float> = .zero
    var wing: SIMD4<Float> = .zero
}

struct RenderUniforms {
    var viewProj: simd_float4x4 = matrix_identity_float4x4
    var worldToWing: simd_float4x4 = matrix_identity_float4x4
    var camPos: SIMD4<Float> = .zero
    var camRight: SIMD4<Float> = .zero   // w = aspect
    var camUp: SIMD4<Float> = .zero      // w = tan(fov / 2)
    var camFwd: SIMD4<Float> = .zero
    var domainSize: SIMD4<Float> = .zero
    var wing: SIMD4<Float> = .zero
    var misc: SIMD4<Float> = .zero       // x = mode, y = exposure, z = time
}
