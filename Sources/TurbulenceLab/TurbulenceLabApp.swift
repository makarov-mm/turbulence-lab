import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        // Needed so the window comes to the front when launched via `swift run`
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }
}

@main
struct TurbulenceLabApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    @StateObject private var params = SimulationParams()

    var body: some Scene {
        WindowGroup("Turbulence Lab: NACA 0012 in 3D") {
            ContentView()
                .environmentObject(params)
                .frame(minWidth: 1100, minHeight: 680)
        }
    }
}
