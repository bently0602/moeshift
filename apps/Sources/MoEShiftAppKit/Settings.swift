import Foundation
import Security

enum Qwen4DraftMode: String, Codable {
    case undrafted, mtp, dflash2
}

/// The KV cache's type (`cache-type-k` and `cache-type-v`), for an app whose spec offers the choice.
enum KVCacheType: String, Codable, CaseIterable {
    case f16, q8_0
}

enum ChatToolMode: String, Codable, CaseIterable {
    case readOnly, local, all, automatic

    var appPolicy: String? {
        switch self {
        case .readOnly, .local: nil
        case .all, .automatic: rawValue
        }
    }
}

/// What the user chose. Saved as settings.json (mode 0600, since it holds the API key) in
/// ~/Library/Application Support/MoEShift/<alias>/.
public struct AppSettings: Codable, Equatable {
    public var modelFolder: String
    public var downloadFolder: String
    public var port: Int
    public var shareOnNetwork: Bool
    /// Whether network clients must send the API key. Only used while sharing on the network.
    public var requireAPIKey: Bool
    public var apiKey: String
    public var deleteDownload: Bool
    /// Reasoning effort for requests that set none: none, low, medium or high (thinking unlimited).
    /// nil until the user picks one: the model's default.
    public var reasoningEffort: String?
    /// Context limit in tokens (`ctx-size`), one of `contextSizes`. nil until the user picks one:
    /// the profile's (131,072).
    public var contextSize: Int?

    /// The limits offered. The engine grows its caches with the conversation, so a lower limit
    /// caps memory and refuses longer requests rather than saving memory up front.
    public static let contextSizes = [16_384, 32_768, 65_536, 131_072]

    /// Thinking tokens for Low, Medium and High (`reasoning-budget-low`/`-medium`/`-high`), for
    /// the Thinking setting and for clients that send that effort. nil: the engine's default
    /// (1,024, 4,096, unlimited).
    public var lowBudget: Int?
    public var mediumBudget: Int?
    public var highBudget: Int?
    /// Whether the engine serves llama.cpp's web chat at its base URL, for chatting in a browser.
    public var webChat: Bool
    /// Whether the engine loads the spec's vision encoder, so requests may include images. Off by
    /// default: the encoder is downloaded when this is turned on and costs memory only while on.
    public var imageInput: Bool = false
    var quant: Qwen4Quant?
    var quantFolders: [String: String]?
    var draftMode: Qwen4DraftMode = .mtp
    var chatToolMode: ChatToolMode = .readOnly
    /// The KV cache type, for a spec with `kvCacheDefault`. nil until the user picks one: the spec's.
    var kvCache: KVCacheType?
    /// The file cache limit in GB (`moe-file-cache-limit`), one of `fileCacheLimits`: prompts read the
    /// experts through macOS's file cache when they are at most this size. nil until the user picks
    /// one: the spec's `fileCacheLimitDefault`.
    var fileCacheLimit: Int?

    /// The file cache limits offered, in GB. `automaticFileCacheLimit` is the engine's own rule.
    static let automaticFileCacheLimit = -1
    static let fileCacheLimits = [automaticFileCacheLimit, 0, 16, 18, 20, 24]
    /// The engine's automatic limit on this Mac: a third of its memory.
    static var automaticFileCacheBytes: Int64 { Int64(ProcessInfo.processInfo.physicalMemory / 3) }

    /// The built-in tools that change things, added to the profile's read-only ones.
    public static let writeTools = ["exec_shell_command", "write_file", "edit_file", "apply_diff"]

    public static let defaultLowBudget = 1_024
    public static let defaultMediumBudget = 4_096
    public static let budgetRange = 64...131_072

    static func defaults(for spec: ModelSpec) -> AppSettings {
        return AppSettings(
            modelFolder: spec.defaultFolder,
            downloadFolder: Volumes.defaultDownloadFolder(needing: spec.downloadBytes).path,
            port: spec.defaultPort,
            shareOnNetwork: false,
            requireAPIKey: true,
            apiKey: newAPIKey(),
            deleteDownload: true,
            reasoningEffort: nil,
            contextSize: nil,
            lowBudget: nil,
            mediumBudget: nil,
            highBudget: nil,
            webChat: true, quant: spec.quant)
    }

    /// The key the engine requires, or nil when it requires none.
    var engineAPIKey: String? { shareOnNetwork && requireAPIKey ? apiKey : nil }

    var canUseChatTools: Bool { webChat && (!shareOnNetwork || requireAPIKey) }
}

extension AppSettings {
    private enum LegacyToolKey: String, CodingKey { case chatWriteTools }

    /// Settings saved before requireAPIKey existed still load, with the key required; settings saved
    /// before contextSize, the thinking budgets, webChat, imageInput, chatWriteTools, kvCache or
    /// fileCacheLimit existed load with the defaults.
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelFolder = try c.decode(String.self, forKey: .modelFolder)
        downloadFolder = try c.decode(String.self, forKey: .downloadFolder)
        port = try c.decode(Int.self, forKey: .port)
        shareOnNetwork = try c.decode(Bool.self, forKey: .shareOnNetwork)
        requireAPIKey = try c.decodeIfPresent(Bool.self, forKey: .requireAPIKey) ?? true
        apiKey = try c.decode(String.self, forKey: .apiKey)
        deleteDownload = try c.decode(Bool.self, forKey: .deleteDownload)
        reasoningEffort = try c.decodeIfPresent(String.self, forKey: .reasoningEffort)
        contextSize = try c.decodeIfPresent(Int.self, forKey: .contextSize)
        lowBudget = try c.decodeIfPresent(Int.self, forKey: .lowBudget)
        mediumBudget = try c.decodeIfPresent(Int.self, forKey: .mediumBudget)
        highBudget = try c.decodeIfPresent(Int.self, forKey: .highBudget)
        webChat = try c.decodeIfPresent(Bool.self, forKey: .webChat) ?? true
        imageInput = try c.decodeIfPresent(Bool.self, forKey: .imageInput) ?? false
        quant = try c.decodeIfPresent(Qwen4Quant.self, forKey: .quant)
        quantFolders = try c.decodeIfPresent([String: String].self, forKey: .quantFolders)
        draftMode = try c.decodeIfPresent(Qwen4DraftMode.self, forKey: .draftMode) ?? .mtp
        kvCache = try c.decodeIfPresent(KVCacheType.self, forKey: .kvCache)
        fileCacheLimit = try c.decodeIfPresent(Int.self, forKey: .fileCacheLimit)
        let legacy = try decoder.container(keyedBy: LegacyToolKey.self)
        let writesAllowed = try legacy.decodeIfPresent(Bool.self, forKey: .chatWriteTools) ?? false
        chatToolMode = try c.decodeIfPresent(ChatToolMode.self, forKey: .chatToolMode)
            ?? (writesAllowed ? .local : .readOnly)
    }
}

/// 48 hex characters from the system's secure random generator.
func newAPIKey() -> String {
    var bytes = [UInt8](repeating: 0, count: 24)
    _ = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
    return bytes.map { String(format: "%02x", $0) }.joined()
}

struct SettingsStore {
    let folder: URL

    init(spec: ModelSpec) {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        folder = support.appendingPathComponent("MoEShift/\(spec.profileAlias)")
    }

    var settingsURL: URL { folder.appendingPathComponent("settings.json") }
    var configURL: URL { folder.appendingPathComponent("config.json") }
    var pidURL: URL { folder.appendingPathComponent("engine.pid") }

    func load() -> AppSettings? {
        guard let data = try? Data(contentsOf: settingsURL) else { return nil }
        return try? JSONDecoder().decode(AppSettings.self, from: data)
    }

    func save(_ settings: AppSettings) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try writePrivate(try encoder.encode(settings), to: settingsURL)
    }

    func writePrivate(_ data: Data, to url: URL) throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
    }
}

/// Free space and the default download folder.
enum Volumes {
    static func freeBytes(at path: String) -> Int64? {
        var url = URL(fileURLWithPath: path)
        // The folder may not exist yet: ask the nearest existing parent.
        while !FileManager.default.fileExists(atPath: url.path) && url.path != "/" {
            url.deleteLastPathComponent()
        }
        let values = try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage
    }

    static func sameVolume(_ a: String, _ b: String) -> Bool {
        func volume(_ path: String) -> URL? {
            var url = URL(fileURLWithPath: path)
            while !FileManager.default.fileExists(atPath: url.path) && url.path != "/" {
                url.deleteLastPathComponent()
            }
            return (try? url.resourceValues(forKeys: [.volumeURLKey]))?.volume
        }
        return volume(a) != nil && volume(a) == volume(b)
    }

    /// The external local drive with the most free space, if it can hold the download; otherwise
    /// ~/Downloads. Downloading to another drive spares the internal SSD a full extra write.
    static func defaultDownloadFolder(needing bytes: Int64) -> URL {
        let keys: [URLResourceKey] = [.volumeIsInternalKey, .volumeIsLocalKey, .volumeIsReadOnlyKey,
                                      .volumeIsRootFileSystemKey, .volumeAvailableCapacityForImportantUsageKey]
        let volumes = FileManager.default.mountedVolumeURLs(includingResourceValuesForKeys: keys,
                                                           options: [.skipHiddenVolumes]) ?? []
        let best = volumes.compactMap { url -> (URL, Int64)? in
            guard let v = try? url.resourceValues(forKeys: Set(keys)),
                  v.volumeIsLocal == true, v.volumeIsReadOnly != true, v.volumeIsRootFileSystem != true,
                  v.volumeIsInternal != true,
                  let free = v.volumeAvailableCapacityForImportantUsage, free > bytes + (10 << 30) else { return nil }
            return (url, free)
        }.max { $0.1 < $1.1 }
        if let best { return best.0.appendingPathComponent("MoEShift Downloads") }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Downloads/MoEShift")
    }
}

/// The prepared files in a model folder: experts/ with its manifest, and the stripped GGUF or, from
/// an earlier setup, the original one (all shards).
struct InstalledModel: Equatable {
    let gguf: URL
    let experts: URL
    let stripped: Bool
    /// The spec's draft model, once it is in the model folder (the download checks its SHA-256).
    var draft: URL? = nil
    /// The spec's vision encoder, once it is in the model folder.
    var vision: URL? = nil

    static func find(spec: ModelSpec, in folder: String) -> InstalledModel? {
        let base = URL(fileURLWithPath: folder)
        let experts = base.appendingPathComponent("experts")
        let fm = FileManager.default
        guard fm.fileExists(atPath: experts.appendingPathComponent("manifest.json").path) else { return nil }
        let draft = draftURL(spec: spec, in: base)
        let vision = fileURL(spec.vision, in: base)
        let stripped = base.appendingPathComponent(spec.strippedName)
        if fm.fileExists(atPath: stripped.path) {
            return InstalledModel(gguf: stripped, experts: experts, stripped: true, draft: draft, vision: vision)
        }
        let shards = spec.files.map { base.appendingPathComponent($0.name) }
        let complete = zip(shards, spec.files).allSatisfy { url, file in
            ((try? fm.attributesOfItem(atPath: url.path))?[.size] as? Int64) == file.size
        }
        return complete ? InstalledModel(gguf: shards[0], experts: experts, stripped: false, draft: draft, vision: vision) : nil
    }

    static func dflash2URL(_ checkpoint: PinnedFile, settings: AppSettings) -> URL? {
        let folders = [settings.modelFolder] + Qwen4Quant.allCases.map {
            settings.quantFolders?[$0.rawValue] ?? ModelSpec.qwen4Model($0).defaultFolder
        }
        for folder in folders {
            if let url = fileURL(checkpoint, in: URL(fileURLWithPath: folder)) { return url }
        }
        return nil
    }

    static func draftURL(spec: ModelSpec, in folder: URL) -> URL? { fileURL(spec.draft, in: folder) }

    /// A pinned file in the model folder at its exact size (the download checks its SHA-256).
    static func fileURL(_ pinned: PinnedFile?, in folder: URL) -> URL? {
        guard let pinned else { return nil }
        let url = folder.appendingPathComponent(pinned.file.name)
        let size = (try? FileManager.default.attributesOfItem(atPath: url.path))?[.size] as? Int64
        return size == pinned.file.size ? url : nil
    }
}

/// A complete original GGUF (every shard at its exact size) that is already on disk, so setup can
/// use it instead of downloading: in the model folder, or where the experts were extracted from
/// (manifest.json records the source path).
enum OriginalGGUF {
    static func find(spec: ModelSpec, modelFolder: String) -> URL? {
        var folders = [URL(fileURLWithPath: modelFolder)]
        let manifest = URL(fileURLWithPath: modelFolder).appendingPathComponent("experts/manifest.json")
        if let data = try? Data(contentsOf: manifest),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let source = json["source"] as? [String: Any],
           let files = source["model_files"] as? [String], let first = files.first {
            folders.append(URL(fileURLWithPath: first).deletingLastPathComponent())
        }
        let fm = FileManager.default
        for folder in folders {
            let complete = spec.files.allSatisfy { file in
                ((try? fm.attributesOfItem(atPath: folder.appendingPathComponent(file.name).path))?[.size] as? Int64) == file.size
            }
            if complete { return folder.appendingPathComponent(spec.files[0].name) }
        }
        return nil
    }
}

/// Writes the router configuration from the bundled profile and the user's choices.
enum ConfigWriter {
    /// Match the offline fallbacks in tools/moe/onboarding.py.
    static func withoutDraft(args: inout [String: Any], env: inout [String: Any]) {
        if args["spec-type"] as? String == "draft-mtp" {
            args["spec-type"] = "none"
            for key in ["fit", "spec-draft-model", "spec-draft-n-max", "spec-draft-p-min"] {
                args.removeValue(forKey: key)
            }
            env["LLAMA_MOE_DECODE_ROWS"] = 1
            env["LLAMA_MOE_DECODE_WINDOW"] = 12
            return
        }
        args["spec-type"] = "ngram-simple"
        args["spec-draft-n-max"] = 1
        args["spec-draft-model"] = nil
        args["spec-draft-p-min"] = nil
        env["LLAMA_MOE_DECODE_ROWS"] = 2
        env["LLAMA_MOE_DECODE_WINDOW"] = 12
        env["LLAMA_DFLASH_SHARE_EMBD"] = nil
    }

    /// The Qwen4 decode settings for at most one drafted token: 2-row checks in a 12-slot window.
    static func oneDraft(_ env: Any?) -> [String: Any] {
        var env = env as? [String: Any] ?? [:]
        env["LLAMA_MOE_DECODE_ROWS"] = 2
        env["LLAMA_MOE_DECODE_WINDOW"] = 12
        return env
    }

    static func profileTemplate() throws -> URL {
        if let url = Bundle.main.url(forResource: "moeshift", withExtension: "json") { return url }
        throw AppError("The app bundle has no moeshift.json; build it with apps/build.sh.")
    }

    static func write(spec: ModelSpec, model: InstalledModel, settings: AppSettings, store: SettingsStore) throws {
        let data = try Data(contentsOf: try profileTemplate())
        guard let template = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let models = template["models"] as? [String: Any],
              var profile = models[spec.profileAlias] as? [String: Any],
              var args = profile["args"] as? [String: Any] else {
            throw AppError("moeshift.json has no profile for \(spec.alias).")
        }
        if spec.quant != nil { args["alias"] = spec.alias }
        args["model"] = model.gguf.path
        args["moe-experts"] = model.experts.path
        if spec.draft != nil {
            if let draft = model.draft {
                args["spec-draft-model"] = draft.path
            } else {
                var env = profile["env"] as? [String: Any] ?? [:]
                withoutDraft(args: &args, env: &env)
                profile["env"] = env
            }
        }
        if let checkpoint = spec.dflash2 {
            args.removeValue(forKey: "spec-draft-model")
            switch settings.draftMode {
            case .undrafted:
                args["spec-type"] = "none"
                profile["env"] = oneDraft(profile["env"])
            case .mtp: args["spec-type"] = "draft-mtp"
            case .dflash2:
                // DFlash2 was measured with one drafted token in 2-row checks; the profile's two-token
                // checks and wider window are for the MTP layer.
                args["spec-draft-n-max"] = 1
                profile["env"] = oneDraft(profile["env"])
                guard let file = InstalledModel.dflash2URL(checkpoint, settings: settings) else {
                    throw AppError("The DFlash2 checkpoint is missing from the model folder.")
                }
                args["spec-type"] = "draft-dflash2"
                args["spec-draft-model"] = file.path
            }
        }
        // Image input: only with the setting on and the encoder downloaded; text-only otherwise.
        if settings.imageInput, spec.vision != nil, let vision = model.vision {
            args["mmproj"] = vision.path
        }
        // The web chat's tools: none without the web chat or when anyone on the network could call
        // them (the engine enforces this too); the shell and file-changing ones only when allowed.
        if !settings.canUseChatTools {
            args["tools"] = nil
        } else if settings.chatToolMode == .local {
            let readOnly = (args["tools"] as? String ?? "").split(separator: ",").map(String.init)
            args["tools"] = (readOnly + AppSettings.writeTools).joined(separator: ",")
        }
        args["reasoning-effort"] = settings.reasoningEffort ?? spec.defaultReasoningEffort
        if let size = settings.contextSize { args["ctx-size"] = size }
        if let kvDefault = spec.kvCacheDefault {
            let type = (settings.kvCache ?? kvDefault).rawValue
            args["cache-type-k"] = type
            args["cache-type-v"] = type
        }
        // The engine's own rule (a third of memory) unless the user or the spec picks a limit.
        let fileCacheLimit = settings.fileCacheLimit ?? spec.fileCacheLimitDefault
        if fileCacheLimit != AppSettings.automaticFileCacheLimit {
            guard AppSettings.fileCacheLimits.contains(fileCacheLimit) else {
                throw AppError("The file cache limit must be one of \(AppSettings.fileCacheLimits.filter { $0 >= 0 }.map(String.init).joined(separator: ", ")) GB, or automatic.")
            }
            args["moe-file-cache-limit"] = fileCacheLimit
        }
        for (key, value) in [("reasoning-budget-low", settings.lowBudget), ("reasoning-budget-medium", settings.mediumBudget),
                             ("reasoning-budget-high", settings.highBudget)] {
            guard let value else { continue }
            guard AppSettings.budgetRange.contains(value) else {
                throw AppError("Thinking limits must be from \(AppSettings.budgetRange.lowerBound) to \(AppSettings.budgetRange.upperBound) tokens.")
            }
            args[key] = value
        }
        profile["args"] = args
        var config: [String: Any] = [
            "host": settings.shareOnNetwork ? "0.0.0.0" : "127.0.0.1",
            "port": settings.port,
            "models": [spec.alias: profile],
            "web-chat": settings.webChat,
        ]
        if settings.canUseChatTools, let policy = settings.chatToolMode.appPolicy { config["chat-tools"] = policy }
        if let key = settings.engineAPIKey { config["api-key"] = key }
        else if settings.shareOnNetwork { config["no-api-key"] = true }
        let out = try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted, .sortedKeys])
        try store.writePrivate(out, to: store.configURL)
    }
}

struct AppError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

func formatBytes(_ bytes: Int64) -> String {
    String(format: "%.1f GB", Double(bytes) / 1e9)
}
