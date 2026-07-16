import simd

final class Camera {
    var azimuth: Float = -0.55
    var elevation: Float = 0.32
    var distance: Float = 2.7
    var target = SIMD3<Float>(0, 0, 0)
    let fovyRadians: Float = 50.0 * .pi / 180.0

    var position: SIMD3<Float> {
        let ce = cos(elevation)
        return target + distance * SIMD3<Float>(
            ce * cos(azimuth),
            sin(elevation),
            ce * sin(azimuth)
        )
    }

    var forward: SIMD3<Float> {
        simd_normalize(target - position)
    }

    var right: SIMD3<Float> {
        simd_normalize(simd_cross(forward, SIMD3<Float>(0, 1, 0)))
    }

    var up: SIMD3<Float> {
        simd_cross(right, forward)
    }

    func orbit(dx: Float, dy: Float) {
        azimuth += dx * 0.008
        elevation = clampf(elevation + dy * 0.008, -1.45, 1.45)
    }

    func zoom(_ delta: Float) {
        distance = clampf(distance * (1.0 - delta * 0.04), 1.2, 8.0)
    }

    func viewProjection(aspect: Float) -> simd_float4x4 {
        let view = lookAtMatrix(eye: position, center: target, up: SIMD3<Float>(0, 1, 0))
        let proj = perspectiveMatrix(fovyRadians: fovyRadians, aspect: aspect, near: 0.05, far: 50.0)
        return proj * view
    }
}
