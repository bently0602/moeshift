import AppKit
import Foundation
import SwiftUI

/// The state behind one app's window.
@MainActor
final class AppModel: ObservableObject {
    let spec: ModelSpec
    let store: SettingsStore
    let engine: Engine
    let preparer: Preparer

    @Published var settings: AppSettings {
        didSet { if settings != oldValue { try? store.save(settings) } }
    }
    /// The settings as loaded, for the self-test to restore.
    private(set) var saved: AppSettings
    @Published private(set) var installed: InstalledModel?
    @Published var showingSetup = false
    // View state lives here: SwiftUI's @State is a macro, and the Command Line Tools ship no macro plugins.
    @Published var portText = ""
    @Published private(set) var portProblem: String?
    @Published var showLog = false

    init(spec: ModelSpec) {
        self.spec = spec
        store = SettingsStore(spec: spec)
        engine = Engine(store: store)
        preparer = Preparer(spec: spec)
        let loaded = store.load()
        let initial = loaded ?? AppSettings.defaults(for: spec)
        settings = initial
        saved = initial
        if loaded == nil { try? store.save(settings) }
        portText = String(settings.port)
        refreshInstalled()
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
        fetchDraftIfMissing(installed)
        do {
            try ConfigWriter.write(spec: spec, model: installed, settings: settings, store: store)
        } catch {
            engine.log.note("— \(error.localizedDescription)")
            return
        }
        engine.start(config: store.configURL, port: settings.port, alias: spec.alias,
                     apiKey: settings.engineAPIKey)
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
