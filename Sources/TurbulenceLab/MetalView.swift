import SwiftUI
import MetalKit

final class InteractiveMTKView: MTKView {
    weak var renderer: Renderer?
    var params: SimulationParams?

    override var acceptsFirstResponder: Bool { true }

    // Left drag: rotate the wing relative to the flow.
    // Option + left drag or right drag: orbit the camera.
    override func mouseDragged(with event: NSEvent) {
        if event.modifierFlags.contains(.option) {
            renderer?.camera.orbit(dx: Float(event.deltaX), dy: Float(event.deltaY))
        } else if let p = params {
            p.angleOfAttackDeg = clampf(p.angleOfAttackDeg + Float(event.deltaY) * 0.3, -10, 45)
            p.yawDeg = clampf(p.yawDeg - Float(event.deltaX) * 0.3, -35, 35)
        }
    }

    override func rightMouseDragged(with event: NSEvent) {
        renderer?.camera.orbit(dx: Float(event.deltaX), dy: Float(event.deltaY))
    }

    override func scrollWheel(with event: NSEvent) {
        renderer?.camera.zoom(Float(event.scrollingDeltaY))
    }
}

struct MetalContainerView: NSViewRepresentable {
    @EnvironmentObject var params: SimulationParams

    final class Coordinator {
        var renderer: Renderer?
    }

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    func makeNSView(context: Context) -> InteractiveMTKView {
        let view = InteractiveMTKView(frame: .zero, device: MTLCreateSystemDefaultDevice())
        view.colorPixelFormat = .bgra8Unorm
        view.preferredFramesPerSecond = 60
        view.clearColor = MTLClearColor(red: 0.02, green: 0.02, blue: 0.03, alpha: 1)

        let renderer = Renderer(view: view, params: params)
        context.coordinator.renderer = renderer
        view.delegate = renderer
        view.renderer = renderer
        view.params = params
        return view
    }

    func updateNSView(_ nsView: InteractiveMTKView, context: Context) {}
}
