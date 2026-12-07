import AppKit
import Foundation
import SwiftUI

/// The state behind one app's window.
@MainActor
final class AppModel: ObservableObject {
    private(set) var spec: ModelSpec
    let store: SettingsStore
    let engine: Engine
    private(set) var preparer: Preparer

    @Published var settings: AppSettings {
        didSet {
            if settings != oldValue { try? store.save(settings) }
            if settings.imageInput, !oldValue.imageInput { fetchVisionIfNeeded() }
        }
    }
    /// The settings as loaded, for the self-test to restore.
    private(set) var saved: AppSettings
    @Published private(set) var installed: InstalledModel?
    @Published var showingSetup = false
    // View state lives here: SwiftUI's @State is a macro, and the Command Line Tools ship no macro plugins.
    @Published var portText = ""
    @Published private(set) var portProblem: String?
    @Published var showLog = false
    /// What the image input download is doing, for the setting's caption; nil when idle.
    @Published private(set) var visionStatus: String?

    init(spec: ModelSpec) {
        store = SettingsStore(spec: spec)
        engine = Engine(store: store)
        let loaded = store.load()
        var initial = loaded ?? AppSettings.defaults(for: spec)
        if spec.quant != nil, initial.quant == nil {
            // The previous app only offered Q4. Remember its location when migrating to Q6.
            initial.quantFolders = [Qwen4Quant.q4.rawValue: initial.modelFolder]
            initial.quant = .q6
            initial.modelFolder = ModelSpec.qwen4.defaultFolder
        }
        if spec.quant != nil, let quant = initial.quant {
            self.spec = ModelSpec.qwen4Model(quant)
        } else {
            self.spec = spec
        }
        preparer = Preparer(spec: self.spec)
        settings = initial
        saved = initial
        if loaded != initial { try? store.save(settings) }
        portText = String(settings.port)
        refreshInstalled()
    }

    func folder(for quant: Qwen4Quant) -> String {
        if settings.quant == quant { return settings.modelFolder }
        return settings.quantFolders?[quant.rawValue] ?? ModelSpec.qwen4Model(quant).defaultFolder
    }

    func selectQuant(_ quant: Qwen4Quant) {
        guard let old = spec.quant, old != quant, preparer.phase != .running,
              !engine.state.isRunning, engine.state != .stopping else { return }
        var next = settings
        var folders = next.quantFolders ?? [:]
        folders[old.rawValue] = next.modelFolder
        next.quantFolders = folders
        next.modelFolder = folder(for: quant)
        next.quant = quant
        spec = ModelSpec.qwen4Model(quant)
        preparer = Preparer(spec: spec)
        settings = next
        refreshInstalled()
        showingSetup = installed == nil
    }

    func refreshInstalled() {
        installed = InstalledModel.find(spec: spec, in: settings.modelFolder)
    }

    /// Saves the port field when it holds a usable port, and says what is wrong with it otherwise.
    func applyPort() {
        guard let port = Int(portText.trimmingCharacters(in: .whitespaces)), (1024...65535).contains(port) else {
            portProblem = "Enter a port from 1024 to 65535."
            return
        }
        settings.port = port
        portProblem = port != engine.port && Engine.portInUse(port) ? "Port \(port) is in use by another program." : nil
    }

    /// Stops the engine and starts it again with the current settings (a new port).
    func restartEngine() {
        engine.restart { [weak self] in self?.startEngine() }
    }

    func startEngine() {
        if Int(portText) != settings.port {
            portText = String(settings.port)
            portProblem = nil
        }
        refreshInstalled()
        guard let installed else {
            showingSetup = true
            return
        }
        let folder = URL(fileURLWithPath: settings.modelFolder)
        if settings.draftMode == .dflash2, let draft = spec.dflash2,
           InstalledModel.dflash2URL(draft, settings: settings) == nil {
            fetchDFlash2AndStart(draft, in: folder)
            return
        }
        fetchDraftIfMissing(installed)
        fetchVisionIfNeeded()
        do {
            try ConfigWriter.write(spec: spec, model: installed, settings: settings, store: store)
        } catch {
            engine.log.note("— \(error.localizedDescription)")
            return
        }
        engine.start(config: store.configURL, port: settings.port, alias: spec.alias,
                     apiKey: settings.engineAPIKey)
    }

    @Published private(set) var dflash2Status: String?
    private var dflash2Task: Task<Void, Never>?

    private func fetchDFlash2AndStart(_ draft: PinnedFile, in folder: URL) {
        guard dflash2Task == nil else { return }
        dflash2Status = "Downloading DFlash2 (431 MB)…"
        dflash2Task = Task {
            defer { dflash2Task = nil }
            do {
                try await Downloader(url: draft.url, destination: folder.appendingPathComponent(draft.file.name),
                                     size: draft.file.size, sha256: draft.file.sha256) { _ in }.run()
                dflash2Status = nil
                if settings.draftMode == .dflash2, settings.modelFolder == folder.path, !engine.state.isRunning {
                    startEngine()
                }
            } catch {
                dflash2Status = nil
                if settings.draftMode == .dflash2, settings.modelFolder == folder.path, !engine.state.isRunning {
                    engine.fail("DFlash2 download failed. " + error.localizedDescription)
                }
            }
        }
    }

    private var draftTask: Task<Void, Never>?

    /// A model prepared before its profile had a draft model gets the draft in the background; the
    /// engine uses it from its next start and drafts from repeated text alone until then.
    private func fetchDraftIfMissing(_ installed: InstalledModel) {
        guard let draft = spec.draft, installed.draft == nil, draftTask == nil else { return }
        let folder = URL(fileURLWithPath: settings.modelFolder)
        let destination = folder.appendingPathComponent(draft.file.name)
        engine.log.note("— downloading the draft model \(draft.file.name) (\(formatBytes(draft.file.size))) for faster replies; it is used from the next start")
        let log = engine.log
        draftTask = Task {
            do {
                try await Downloader(url: draft.url, destination: destination, size: draft.file.size,
                                     sha256: draft.file.sha256) { _ in }.run()
                log.note("— draft model ready; restart the engine to use it")
                refreshInstalled()
            } catch {
                log.note("— draft model download failed: \(error.localizedDescription)")
                draftTask = nil
            }
        }
    }

    private var visionTask: Task<Void, Never>?

    /// With image input on, downloads the vision encoder into the model folder in the background; the
    /// engine loads it from its next start and serves text only until then.
    private func fetchVisionIfNeeded() {
        guard settings.imageInput, let vision = spec.vision, visionTask == nil,
              InstalledModel.fileURL(vision, in: URL(fileURLWithPath: settings.modelFolder)) == nil else { return }
        let destination = URL(fileURLWithPath: settings.modelFolder).appendingPathComponent(vision.file.name)
        engine.log.note("— downloading the vision encoder \(vision.file.name) (\(formatBytes(vision.file.size))) for image input; it is used from the next start")
        visionStatus = "Downloading the image model (\(formatBytes(vision.file.size)))…"
        let log = engine.log
        visionTask = Task {
            do {
                try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
                try await Downloader(url: vision.url, destination: destination, size: vision.file.size,
                                     sha256: vision.file.sha256) { [weak self] progress in
                    Task { @MainActor in
                        self?.visionStatus = String(format: "Downloading the image model: %.0f%%",
                                                    Double(progress.done) * 100 / Double(max(progress.total, 1)))
                    }
                }.run()
                log.note("— vision encoder ready; image input works from the next start")
                visionStatus = engine.state.isRunning ? "Ready. Restart the engine to use it." : nil
                refreshInstalled()
            } catch {
                log.note("— vision encoder download failed: \(error.localizedDescription)")
                visionStatus = "The download failed: \(error.localizedDescription)"
            }
            visionTask = nil
        }
    }

    func prepare(source: URL?) {
        preparer.start(settings: settings, source: source) { [weak self] _ in
            self?.refreshInstalled()
            self?.showingSetup = false
        }
    }

    /// The engine's port while it runs, otherwise the one it will start on.
    var activePort: Int { engine.port ?? settings.port }
    /// Anthropic clients take the server's base URL and add `/v1/messages` themselves; OpenAI
    /// clients take the URL with `/v1`.
    var localBaseURL: String { "http://127.0.0.1:\(activePort)" }
    var localURL: String { localBaseURL + "/v1" }
    var networkBaseURLs: [String] { localNetworkAddresses().map { "http://\($0):\(activePort)" } }

    /// Opens the engine's web chat in the default browser.
    func openChat() {
        if let url = URL(string: localBaseURL + "/") { NSWorkspace.shared.open(url) }
    }
}

func copyToPasteboard(_ text: String) {
    NSPasteboard.general.clearContents()
    NSPasteboard.general.setString(text, forType: .string)
}

/// The app entry point both app targets call with their model.
public enum MoEShiftLauncher {
    @MainActor static var model: AppModel!

    @MainActor
    public static func main(spec: ModelSpec) {
        if SelfTest.runIfRequested(spec: spec) { return }
        model = AppModel(spec: spec)
        MoEShiftApp.main()
    }
}

final class MoEShiftAppDelegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated {
            MoEShiftLauncher.model?.preparer.cancel()
            MoEShiftLauncher.model?.engine.stopAndWait()
        }
    }
}

struct MoEShiftApp: App {
    @NSApplicationDelegateAdaptor(MoEShiftAppDelegate.self) private var delegate

    var body: some Scene {
        Window(MoEShiftLauncher.model.spec.displayName, id: "main") {
            RootView(model: MoEShiftLauncher.model)
        }
        .windowResizability(.contentSize)
    }
}
