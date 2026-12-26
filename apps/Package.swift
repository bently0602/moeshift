// swift-tools-version:5.10
// The MoEShift apps: one window per model that downloads and prepares the model, then starts and
// stops the bundled engine. Build them with ./build.sh (no Xcode needed); see README.md.
import PackageDescription

let package = Package(
    name: "MoEShiftApps",
    platforms: [.macOS(.v14)],
    targets: [
        .target(name: "MoEShiftAppKit"),
        .executableTarget(name: "FlashNextApp", dependencies: ["MoEShiftAppKit"]),
        .executableTarget(name: "A3BApp", dependencies: ["MoEShiftAppKit"]),
        .executableTarget(name: "FlashNextCoderApp", dependencies: ["MoEShiftAppKit"]),
        .executableTarget(name: "Qwen4App", dependencies: ["MoEShiftAppKit"]),
        .executableTarget(name: "NemoChonkApp", dependencies: ["MoEShiftAppKit"]),
        .executableTarget(name: "InklingApp", dependencies: ["MoEShiftAppKit"]),
        .executableTarget(name: "InklingUnboundApp", dependencies: ["MoEShiftAppKit"]),
        .executableTarget(name: "Qwen4UnboundApp", dependencies: ["MoEShiftAppKit"]),
    ]
)
