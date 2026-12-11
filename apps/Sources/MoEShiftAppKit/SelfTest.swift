import Foundation

/// Headless checks of the app's non-UI paths, run from a built bundle:
///
///   <App>.app/Contents/MacOS/<exe> --selftest-engine [--port N] [--draft-mode MODE] [--lan | --local] [--no-web-chat] [--write-tools] [--model-folder DIR] [--image-input] [--kv-cache f16|q8_0] [--file-cache-limit GB|auto] [--switch-port M]
///       starts the engine with the saved settings (and this port, shared on the network with the
///       saved API key, or this model folder, image input on, this KV cache type or file cache limit), waits until the model is loaded,
///       checks what /props reports for images, stops it. With --switch-port, it first
///       enters port M as the port field does, restarts the engine on it and checks that only M answers.
///   <App>.app/Contents/MacOS/<exe> --selftest-prepare MODEL_FOLDER DOWNLOAD_FOLDER [SOURCE_GGUF]
///       runs setup into those folders (downloading unless SOURCE_GGUF is given), keeping the download.
///
/// Neither changes the saved settings.
enum SelfTest {
    @MainActor
    static func runIfRequested(spec: ModelSpec) -> Bool {
        let args = CommandLine.arguments
        setvbuf(stdout, nil, _IOLBF, 0)  // progress lines reach a log file as they happen
        if args.contains("--selftest-engine") {
            Task { @MainActor in exit(await engine(spec: spec)) }
        } else if let i = args.firstIndex(of: "--selftest-prepare"), args.count >= i + 3 {
            let source = args.count > i + 3 ? URL(fileURLWithPath: args[i + 3]) : nil
            Task { @MainActor in exit(await prepare(spec: spec, model: args[i + 1], download: args[i + 2], source: source)) }
        } else {
            return false
        }
        dispatchMain()
    }

    @MainActor
    private static func engine(spec: ModelSpec) async -> Int32 {
        let model = AppModel(spec: spec)
        defer { model.settings = model.saved }
        let args = CommandLine.arguments
        if let i = args.firstIndex(of: "--port"), i + 1 < args.count, let port = Int(args[i + 1]) {
            model.settings.port = port
        }
        if let i = args.firstIndex(of: "--quant") {
            guard spec.quant != nil, i + 1 < args.count, let quant = Qwen4Quant(rawValue: args[i + 1]) else { return 1 }
            model.selectQuant(quant)
        }
        if let i = args.firstIndex(of: "--draft-mode") {
            guard spec.dflash2 != nil, i + 1 < args.count, let mode = Qwen4DraftMode(rawValue: args[i + 1]) else {
                print("selftest: --draft-mode takes undrafted, mtp or dflash2 on Qwen4")
                return 1
            }
            model.settings.draftMode = mode
        }
        if args.contains("--lan") { model.settings.shareOnNetwork = true }
        if args.contains("--local") { model.settings.shareOnNetwork = false }
        if args.contains("--write-tools") { model.settings.chatToolMode = .local }
        if args.contains("--no-key") { model.settings.requireAPIKey = false }
        if args.contains("--no-web-chat") { model.settings.webChat = false }
        if let i = args.firstIndex(of: "--effort"), i + 1 < args.count { model.settings.reasoningEffort = args[i + 1] }
        if let i = args.firstIndex(of: "--budgets"), i + 1 < args.count {
            // LOW,MEDIUM,HIGH in tokens; HIGH may be -1 (no limit).
            let parts = args[i + 1].split(separator: ",").map { Int($0) }
            guard parts.count == 3, let low = parts[0], let medium = parts[1], let high = parts[2],
                  AppSettings.budgetRange.contains(low), AppSettings.budgetRange.contains(medium),
                  high == -1 || AppSettings.budgetRange.contains(high) else {
                print("selftest: --budgets takes LOW,MEDIUM,HIGH from \(AppSettings.budgetRange.lowerBound) to \(AppSettings.budgetRange.upperBound) tokens, HIGH or -1")
                return 1
            }
            model.settings.lowBudget = low
            model.settings.mediumBudget = medium
            model.settings.highBudget = high == -1 ? nil : high
        }
        if let i = args.firstIndex(of: "--kv-cache"), i + 1 < args.count {
            guard model.spec.kvCacheDefault != nil, let type = KVCacheType(rawValue: args[i + 1]) else {
                print("selftest: --kv-cache takes f16 or q8_0, in an app that offers the KV cache setting")
                return 1
            }
            model.settings.kvCache = type
        }
        if let i = args.firstIndex(of: "--file-cache-limit"), i + 1 < args.count {
            let limit = args[i + 1] == "auto" ? AppSettings.automaticFileCacheLimit : Int(args[i + 1])
            guard let limit, AppSettings.fileCacheLimits.contains(limit) else {
                print("selftest: --file-cache-limit takes auto or one of \(AppSettings.fileCacheLimits.filter { $0 >= 0 }.map(String.init).joined(separator: ", ")) (GB)")
                return 1
            }
            model.settings.fileCacheLimit = limit
        }
        if let i = args.firstIndex(of: "--context"), i + 1 < args.count, let size = Int(args[i + 1]) {
            guard AppSettings.contextSizes.contains(size) else {
                print("selftest: --context takes one of \(AppSettings.contextSizes.map(String.init).joined(separator: ", "))")
                return 1
            }
            model.settings.contextSize = size
        }
        if let i = args.firstIndex(of: "--model-folder"), i + 1 < args.count {
            model.settings.modelFolder = args[i + 1]
            model.refreshInstalled()
        }
        // After the model folder: turning image input on fetches the encoder into it if missing.
        if args.contains("--image-input") { model.settings.imageInput = true }
        guard let installed = model.installed else {
            print("selftest: no prepared model in \(model.settings.modelFolder)")
            return 1
        }
        print("selftest: model \(installed.gguf.path)")
        // decided before the start: an encoder still downloading is used from the next start
        let expectVision = model.settings.imageInput && model.installed?.vision != nil
        var start = Date()
        model.startEngine()
        guard await ready(model.engine) else { return 1 }
        print(String(format: "selftest: ready on port %d after %.1f s", model.engine.port ?? 0, Date().timeIntervalSince(start)))
        // The Anthropic URL, as an Anthropic client uses it: base URL + /v1/messages, key in x-api-key.
        if let url = URL(string: model.localBaseURL + "/v1/messages") {
            var request = URLRequest(url: url)
            request.httpMethod = "POST"
            request.timeoutInterval = 300
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")
            if let key = model.settings.engineAPIKey { request.setValue(key, forHTTPHeaderField: "x-api-key") }
            let body: [String: Any] = ["model": model.spec.alias, "max_tokens": 1, "thinking": ["type": "disabled"],
                                       "messages": [["role": "user", "content": "Hi"]]]
            request.httpBody = try? JSONSerialization.data(withJSONObject: body)
            let reply = try? await URLSession.shared.data(for: request)
            let status = reply.flatMap { ($0.1 as? HTTPURLResponse)?.statusCode } ?? 0
            let type = reply.flatMap { try? JSONSerialization.jsonObject(with: $0.0) as? [String: Any] }?["type"] as? String
            print("selftest: \(url.absoluteString): HTTP \(status), type \(type ?? "none"), expected 200 and message")
            guard status == 200, type == "message" else {
                model.engine.stopAndWait()
                return 1
            }
        }
        // The web chat page at the base URL, as Open Chat opens it; with the setting off the engine
        // serves no page there.
        if let url = URL(string: model.localBaseURL + "/") {
            let reply = try? await URLSession.shared.data(from: url)
            let response = reply?.1 as? HTTPURLResponse
            let status = response?.statusCode ?? 0
            let html = (response?.value(forHTTPHeaderField: "Content-Type") ?? "").hasPrefix("text/html")
            let expected = model.settings.webChat ? 200 : 404
            print("selftest: \(url.absoluteString): HTTP \(status)\(html ? ", HTML" : ""), expected \(expected)\(model.settings.webChat ? ", HTML" : "")")
            guard status == expected, html == model.settings.webChat else {
                model.engine.stopAndWait()
                return 1
            }
        }
        // Image input: the web chat offers attachments when /props reports vision, which it should
        // exactly when the setting is on and the encoder is in the model folder (/props is served
        // with the web chat).
        if model.settings.webChat, let url = URL(string: model.localBaseURL + "/props") {
            var request = URLRequest(url: url)
            if let key = model.settings.engineAPIKey { request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
            let reply = try? await URLSession.shared.data(for: request)
            let props = reply.flatMap { try? JSONSerialization.jsonObject(with: $0.0) as? [String: Any] }
            let vision = (props?["modalities"] as? [String: Any])?["vision"] as? Bool
            let expected = expectVision
            print("selftest: \(url.absoluteString): vision \(vision.map(String.init) ?? "missing"), expected \(expected)")
            guard vision == expected else {
                model.engine.stopAndWait()
                return 1
            }
        }
        if model.settings.shareOnNetwork, let url = model.networkBaseURLs.first.flatMap({ URL(string: $0 + "/v1/chat/completions") }) {
            // A body that is not a JSON object is refused before inference: 401 without the key,
            // 400 once past it.
            var request = URLRequest(url: url)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = Data("[]".utf8)
            let status = (try? await URLSession.shared.data(for: request)).flatMap { ($0.1 as? HTTPURLResponse)?.statusCode } ?? 0
            let expected = model.settings.requireAPIKey ? 401 : 400
            print("selftest: \(url.absoluteString) without a key: HTTP \(status), expected \(expected)")
            guard status == expected else {
                model.engine.stopAndWait()
                return 1
            }
        }
        if let i = args.firstIndex(of: "--switch-port"), i + 1 < args.count {
            let old = model.engine.port ?? 0
            model.portText = args[i + 1]
            model.applyPort()
            if let problem = model.portProblem {
                print("selftest: failed: \(problem)")
                model.engine.stopAndWait()
                return 1
            }
            start = Date()
            model.restartEngine()
            while model.engine.state == .ready { try? await Task.sleep(nanoseconds: 50_000_000) }
            guard await ready(model.engine) else { return 1 }
            let port = model.engine.port ?? 0
            print(String(format: "selftest: ready on port %d after %.1f s; old port %d answers: %@, new port answers: %@",
                         port, Date().timeIntervalSince(start), old, String(Engine.portInUse(old)), String(Engine.portInUse(port))))
            guard port == model.settings.port, !Engine.portInUse(old), Engine.portInUse(port) else {
                model.engine.stopAndWait()
                return 1
            }
        }
        model.engine.stopAndWait()
        print("selftest: stopped; running = \(model.engine.state.isRunning)")
        return 0
    }

    @MainActor
    private static func ready(_ engine: Engine) async -> Bool {
        while true {
            switch engine.state {
            case .ready:
                return true
            case .failed(let message):
                print("selftest: failed: \(message)\n\(engine.log.text)")
                return false
            default:
                try? await Task.sleep(nanoseconds: 200_000_000)
            }
        }
    }

    @MainActor
    private static func prepare(spec: ModelSpec, model folder: String, download: String, source: URL?) async -> Int32 {
        var settings = AppSettings.defaults(for: spec)
        settings.modelFolder = folder
        settings.downloadFolder = download
        settings.deleteDownload = false
        let preparer = Preparer(spec: spec)
        var lastStep = ""
        var lastReport = Date.distantPast
        var result: Int32?
        preparer.start(settings: settings, source: source) { installed in
            print("selftest: prepared \(installed.gguf.path)")
            result = 0
        }
        while result == nil {
            if case .failed(let message) = preparer.phase {
                print("selftest: failed: \(message)")
                result = 1
                break
            }
            if preparer.step != lastStep || Date().timeIntervalSince(lastReport) > 30 {
                lastStep = preparer.step
                lastReport = Date()
                print("selftest: \(preparer.step) \(preparer.detail)")
            }
            try? await Task.sleep(nanoseconds: 250_000_000)
        }
        return result ?? 1
    }
}
