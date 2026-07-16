import Foundation
import Combine

enum VisualizationMode: Int, CaseIterable, Identifiable {
    case vorticityVolume = 0
    case qCriterion = 1
    case dyeSmoke = 2

    var id: Int { rawValue }

    var title: String {
        switch self {
        case .vorticityVolume: return "Vorticity"
        case .qCriterion:      return "Q-criterion"
        case .dyeSmoke:        return "Dye"
        }
    }
}

final class SimulationParams: ObservableObject {
    // Wing orientation relative to the flow (also driven by mouse drag)
    @Published var angleOfAttackDeg: Float = 18.0
    @Published var yawDeg: Float = 0.0

    // Fluid parameters
    @Published var viscosityExp: Float = -4.0   // nu = 10^exp
    @Published var flowSpeed: Float = 1.0
    @Published var confinement: Float = 0.22
    @Published var dyeAmount: Float = 1.0

    // Rendering
    @Published var mode: VisualizationMode = .vorticityVolume
    @Published var showParticles: Bool = true
    @Published var exposure: Float = 1.3

    // Control
    @Published var isPaused: Bool = false
    @Published var resetRequested: Bool = false

    // Status published by the renderer
    @Published var statusText: String = ""

    var viscosity: Float {
        pow(10.0, viscosityExp)
    }
}
