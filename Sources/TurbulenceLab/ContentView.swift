import SwiftUI

struct ContentView: View {
    @EnvironmentObject var params: SimulationParams

    var body: some View {
        HStack(spacing: 0) {
            MetalContainerView()
                .frame(minWidth: 640, maxWidth: .infinity, maxHeight: .infinity)

            Divider()

            ControlPanel()
                .frame(width: 300)
        }
    }
}

struct ControlPanel: View {
    @EnvironmentObject var params: SimulationParams

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                Text("NACA 0012 Turbulence Lab")
                    .font(.headline)

                Group {
                    labeledSlider(
                        title: String(format: "Angle of attack: %.1f deg", params.angleOfAttackDeg),
                        value: $params.angleOfAttackDeg, range: -10...45)

                    labeledSlider(
                        title: String(format: "Yaw: %.1f deg", params.yawDeg),
                        value: $params.yawDeg, range: -35...35)

                    labeledSlider(
                        title: String(format: "Viscosity: %.5f", params.viscosity),
                        value: $params.viscosityExp, range: -5.0 ... -2.0)

                    labeledSlider(
                        title: String(format: "Flow speed: %.2f", params.flowSpeed),
                        value: $params.flowSpeed, range: 0.2...3.0)

                    labeledSlider(
                        title: String(format: "Vorticity confinement: %.2f", params.confinement),
                        value: $params.confinement, range: 0...0.6)

                    labeledSlider(
                        title: String(format: "Dye injection: %.2f", params.dyeAmount),
                        value: $params.dyeAmount, range: 0...2)

                    labeledSlider(
                        title: String(format: "Exposure: %.2f", params.exposure),
                        value: $params.exposure, range: 0.3...3.0)
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("Visualization mode").font(.subheadline)
                    Picker("", selection: $params.mode) {
                        ForEach(VisualizationMode.allCases) { mode in
                            Text(mode.title).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                }

                Toggle("Tracer particles", isOn: $params.showParticles)

                HStack(spacing: 12) {
                    Button(params.isPaused ? "Resume" : "Pause") {
                        params.isPaused.toggle()
                    }
                    Button("Reset") {
                        params.resetRequested = true
                    }
                }

                Text(params.statusText)
                    .font(.system(.caption, design: .monospaced))
                    .foregroundColor(.secondary)

                Divider()

                VStack(alignment: .leading, spacing: 4) {
                    Text("Controls").font(.subheadline)
                    Text("Drag: rotate wing relative to the flow")
                    Text("Option + drag or right drag: orbit camera")
                    Text("Scroll: zoom")
                }
                .font(.caption)
                .foregroundColor(.secondary)

                Text("3D incompressible Navier-Stokes: semi-Lagrangian advection + Jacobi pressure projection, 128 x 64 x 64 grid, fully on GPU.")
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }
            .padding(16)
        }
    }

    private func labeledSlider(title: String, value: Binding<Float>, range: ClosedRange<Float>) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.caption)
            Slider(value: value, in: range)
        }
    }
}
