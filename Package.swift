// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "TurbulenceLab",
    platforms: [
        .macOS(.v13)
    ],
    targets: [
        .executableTarget(
            name: "TurbulenceLab",
            path: "Sources/TurbulenceLab",
            resources: [
                .copy("Resources/Shaders.metal")
            ]
        )
    ]
)
