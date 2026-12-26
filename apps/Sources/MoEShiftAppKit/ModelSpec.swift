import Foundation

/// One file of a model's GGUF on Hugging Face, with the size and SHA-256 Hugging Face reports for it.
public struct ModelFile: Sendable {
    public let remotePath: String
    public let size: Int64
    public let sha256: String
    /// The name it is saved under, when that is not the remote one: a shard taken from another
    /// repository must carry the model's shard name for the GGUF loader to find it.
    public var localName: String? = nil
    /// The repository and revision it comes from, when not the spec's.
    public var repo: String? = nil
    public var revision: String? = nil

    public var name: String { localName ?? (remotePath as NSString).lastPathComponent }
}

/// A file the profile loads besides the model, pinned to the tested version: a speculative draft model
/// (`spec-draft-model`) or a vision encoder (`mmproj`). It lives in the model folder next to the
/// prepared files.
public struct PinnedFile: Sendable {
    public let repo: String
    public let revision: String
    public let file: ModelFile

    public var url: URL {
        URL(string: "https://huggingface.co/\(repo)/resolve/\(revision)/\(file.remotePath)?download=true")!
    }
}

/// Everything an app needs to know about its model. The tuned settings are not here: they come from
/// the bundled copy of configs/moeshift.json, the profile named `alias`.
public struct ModelSpec: Sendable {
    public let alias: String
    public let displayName: String
    public let repo: String
    public let files: [ModelFile]
    /// Bytes of the prepared `experts/` folder.
    public let expertBytes: Int64
    /// The GGUF without expert tensors that `moeshift experts strip` writes.
    public let strippedName: String
    public let defaultPort: Int
    public let tagline: String
    /// Thinking for requests that set no reasoning effort, until the user picks one.
    public let defaultReasoningEffort: String
    /// The Hugging Face revision downloaded: a commit for files pinned to the tested version.
    public var revision = "main"
    /// The draft model of a profile with draft-model speculative decoding, or nil.
    public var draft: PinnedFile? = nil
    /// The vision encoder for image input, downloaded when the user turns image input on, or nil.
    public var vision: PinnedFile? = nil
    /// The KV cache type the app starts with, for a spec whose app lets the user choose it; nil keeps
    /// the profile's `cache-type-k`/`cache-type-v` with no choice offered.
    var kvCacheDefault: KVCacheType? = nil
    /// What the KV cache setting says under each type, from this model's measurements.
    var kvCacheCaptions: [KVCacheType: String] = [:]
    /// The file cache limit in GB the app starts with (`moe-file-cache-limit`), or
    /// `AppSettings.automaticFileCacheLimit` for the engine's own rule (a third of memory).
    var fileCacheLimitDefault = AppSettings.automaticFileCacheLimit

    public var dflash2: PinnedFile? = nil

    var quant: Qwen4Quant?
    var profileAlias: String { quant == nil ? alias : "qwen4-35b-a3b-ud-q4-k-xl" }
    var defaultFolder: String {
        let name = quant.map { "qwen4-35b-a3b-ud-\($0.rawValue.lowercased())-k-xl" } ?? alias
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".moeshift/models/\(name)").path
    }

    public static let qwen4 = qwen4Model(.q6)

    static func qwen4Model(_ quant: Qwen4Quant) -> ModelSpec {
        let level = quant.rawValue
        let stem = "Qwen4-35B-A3B-UD-\(level)_K_XL"
        let first: (Int64, String)
        let experts: Int64
        switch quant {
        case .q4:
            first = (24_719_106_144, "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6")
            experts = 21_944_598_528
        case .q6:
            first = (30_450_999_392, "106ea147064cf7844dd3c078c294542cdf71280bb71cd9fed33a3cfebbf41f33")
            experts = 27_279_753_216
        case .q8:
            first = (40_530_169_952, "30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8")
            experts = 35_836_133_376
        }
        // Shard 2 is the per-layer n-gram table, the same for every quant. Unsloth's is IQ4_NL (Q4) or
        // Q8_0 (Q6, Q8); ISTA-DASLab's BF16 copy is the checkpoint's values, saved under the shard's name.
        // Against it, Q8_0 gave mean KLD 0.010-0.018 and IQ4_NL 0.033-0.035, where Q4 against Q6 weights
        // is 0.046 (MACM5MAX36GB.md, Qwen4 n-gram table type).
        let files = [
            ModelFile(remotePath: "UD-\(level)_K_XL/\(stem)-00001-of-00002.gguf",
                      size: first.0, sha256: first.1),
            ModelFile(remotePath: "ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
                      size: 40_960_917_696,
                      sha256: "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49",
                      localName: "\(stem)-00002-of-00002.gguf",
                      repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                      revision: "5ad37d0645bfce69cab202c1077fad1243e25bed"),
        ]
        return ModelSpec(
            alias: "qwen4",
            displayName: "Qwen4-35B-A3B",
            repo: "unsloth/Qwen4-35B-A3B-GGUF",
            files: files,
            expertBytes: experts,
            // A new name, so a folder prepared with unsloth's table is set up again.
            strippedName: "\(stem)-ngram-bf16-les.gguf",
            defaultPort: 8084,
            tagline: "unsloth UD-\(level)_K_XL, BF16 n-gram table",
            defaultReasoningEffort: "high",
            // Dec 7, 2026: Qwen's updated MTP layer (block 40 only, in shard 1).
            // Its second and third drafted tokens are accepted far more often, which the profile's
            // two-token drafts need (MACM5MAX36GB.md, Qwen4 MTP update of December 7).
            revision: "400b9113d44de8dfb8541a690aebbeaf8f597d3b",
            // f16, as in the profile, unless the user picks q8_0. Q6 against f16: q8_0 gave mean KLD
            // 0.010-0.016 and the same top token 97.0-97.8% at 8k and 32k; f16 peaked 1.7 GiB higher at
            // 125k tokens, at about the same speed (MACM5MAX36GB.md, Qwen4's KV cache type in the app).
            kvCacheDefault: .f16,
            kvCacheCaptions: qwen4KVCaptions,
            dflash2: PinnedFile(
                repo: "foobarbif/Qwen4-35B-A3B-DFlash2-GGUF",
                revision: "968bfc9877f4b31a46abe753342e83eb85fb830d",
                file: ModelFile(remotePath: "dflash2-Qwen4-35B-A3B-Q8_0.gguf",
                                size: 431_124_512,
                                sha256: "1e439e77bc50babc765e0797434f5b30856005e05d64ad2ce21759bc5409704a")),
            quant: quant)
    }

    static let qwen4KVCaptions: [KVCacheType: String] = [
        .f16: "Stores the conversation's attention cache at full precision. At 125k tokens it uses about 1.8 GB more memory than q8_0, at about the same speed.",
        .q8_0: "Stores the conversation's attention cache at 8 bits: half the memory of f16, at about the same speed. Answers differ from f16 more than in Inkling: the next token changes about 2.5% of the time.",
    ]

    public var downloadBytes: Int64 { files.reduce(0) { $0 + $1.size } }
    /// Approximate size of the stripped GGUF: everything but the experts.
    public var strippedBytes: Int64 { downloadBytes - expertBytes }
    /// What stays in the model folder after preparing.
    public var keptBytes: Int64 { expertBytes + strippedBytes }

    public func url(for file: ModelFile) -> URL {
        URL(string: "https://huggingface.co/\(file.repo ?? repo)/resolve/\(file.revision ?? revision)/\(file.remotePath)?download=true")!
    }

    public static let flashNext = ModelSpec(
        alias: "qwen-3.8-flash-next-rco-gsq-iq3-xxs",
        displayName: "Qwen 3.8 Flash Next",
        repo: "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
        files: [
            ModelFile(remotePath: "IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                      size: 47_039_860_096,
                      sha256: "219ea929900dfa9ef091f3aa473fdba6874b65fcb36526d7d851ac9e95856d15"),
            ModelFile(remotePath: "IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
                      size: 28_800_138_432,
                      sha256: "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"),
        ],
        expertBytes: 42_912_972_800,
        strippedName: "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-les.gguf",
        defaultPort: 8080,
        tagline: "GSQ-RCO IQ3_XXS",
        // Gave the unlimited output on all 16 measured problems and caps runaway thinking.
        defaultReasoningEffort: "medium")

    /// Flash Next with half of its routed experts removed (256 of 512 per layer), chosen for code,
    /// agentic tool use and vision. Shard 2, the per-layer n-gram table, is byte for byte the same
    /// as Flash Next's.
    public static let flashNextCoder = ModelSpec(
        alias: "qwen-3.8-flash-next-coder-rco-gsq-iq1-m",
        displayName: "Qwen 3.8 Flash Next Coder",
        repo: "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF",
        files: [
            ModelFile(remotePath: "IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf",
                      size: 29_608_446_496,
                      sha256: "bfa3644db4adfff072fc946c20994f2909d2cf89879d83f80a4c811d4016c211"),
            ModelFile(remotePath: "IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf",
                      size: 28_800_138_432,
                      sha256: "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"),
        ],
        expertBytes: 25_146_163_200,
        strippedName: "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-les.gguf",
        defaultPort: 8082,
        tagline: "GSQ-RCO Coder, 256 of 512 experts",
        defaultReasoningEffort: "medium")

    public static let a3b = ModelSpec(
        alias: "qwen-3.6-35b-a3b-q6-xl",
        displayName: "Qwen3.6 35B A3B",
        repo: "unsloth/Qwen3.6-35B-A3B-GGUF",
        files: [
            ModelFile(remotePath: "Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf",
                      size: 31_843_777_504,
                      sha256: "f6b6c6d5cfa6f00d964eeb7add28eb14ce7481734d506b90681007678cd2c484"),
        ],
        expertBytes: 29_154_607_104,
        strippedName: "Qwen3.6-35B-A3B-UD-Q6_K_XL-les.gguf",
        defaultPort: 8081,
        tagline: "unsloth UD-Q6_K_XL",
        defaultReasoningEffort: "high",
        // Red Hat's DSpark draft (Apache 2.0) as a GGUF: guesses one or two tokens where the text does
        // not repeat; 0.57 GB.
        draft: PinnedFile(
            repo: "Anbeeld/Qwen3.6-35B-A3B-DSpark-GGUF",
            revision: "c906bddc2f2177c7881fe1bdd0d8db77cb5cd1a7",
            file: ModelFile(remotePath: "Qwen3.6-35B-A3B-DSpark-Q4_K_M.gguf",
                            size: 569_584_128,
                            sha256: "16b60f4f9070f6bcee55c1f74db8abfd622374298fa8f01d4f5469559bcf3fa8")))

    public static let nemoChonk = ModelSpec(
        alias: "nemochonk-nano-95b-a7b-preview-gsq-rco-iq3-s",
        displayName: "NemoChonk Nano 95B A7B Preview",
        repo: "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
        files: [
            ModelFile(remotePath: "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf",
                      size: 39_965_122_144,
                      sha256: "39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409"),
        ],
        expertBytes: 35_609_640_960,
        strippedName: "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S-les.gguf",
        defaultPort: 8087,
        tagline: "GSQ-RCO IQ3_S · Text only",
        defaultReasoningEffort: "high",
        revision: "e91443894077fb5c48c426c242fe05e277bf9137",
        draft: PinnedFile(
            repo: "agentionai/NemoChonk-Nano-95B-A7B-Preview-Gyro-GGUF",
            revision: "5eb066b1af7d2dcd2c94064b6dd99bf721649419",
            file: ModelFile(remotePath: "mtp-Nano-95B-A7B-Q6_K.gguf",
                            size: 1_800_448_864,
                            sha256: "e62d1b55235da4b624439e9e74149d8fd65b2396b64c583a3e192eba49bfdffd")))

    /// Inkling 2 Mini, a looped MoE: the middle 12 of its 24 layers run three times, 128 experts per
    /// layer. Its template has no thinking switch, only an effort level (0.0 for none), so thinking
    /// is capped by budget like the other models'.
    public static let inkling = ModelSpec(
        alias: "inkling-2-mini-rco-gsq-iq3-s",
        displayName: "Inkling 2 Mini",
        repo: "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF",
        files: [
            ModelFile(remotePath: "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
                      size: 11_425_259_648,
                      sha256: "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"),
        ],
        expertBytes: 9_523_298_304,
        strippedName: "Inkling-2-Mini-GSQ-RCO-IQ3_S-les.gguf",
        defaultPort: 8083,
        tagline: "GSQ-RCO IQ3_S",
        defaultReasoningEffort: "medium",
        revision: "f0da1097633dd7c2f5733e4077cff861be122245",
        draft: inklingDraft,
        vision: inklingVision,
        // f16 by default in the app; the profile keeps q8_0 (MACM5MAX36GB.md, Inkling at long context:
        // f16 gave 4% faster prompts at 125k tokens, the same generation speed, 2.3 GB more peak memory).
        kvCacheDefault: .f16,
        kvCacheCaptions: inklingKVCaptions)

    static let inklingKVCaptions: [KVCacheType: String] = [
        .f16: "Stores the conversation's attention cache at full precision. At 128k tokens it uses about 2.3 GB more memory than q8_0, which leaves less room for caching the model's experts.",
        .q8_0: "Stores the conversation's attention cache at 8 bits: half the memory of f16, with prompts about 4% slower at 128k tokens. Answers can differ slightly from f16.",
    ]

    /// ISTA-DASLab's DSpark draft for Inkling 2 Mini (0.40 GB): guesses up to two tokens where the text
    /// does not repeat.
    static let inklingDraft = PinnedFile(
        repo: "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF",
        revision: "f0da1097633dd7c2f5733e4077cff861be122245",
        file: ModelFile(remotePath: "dspark-Inkling-2-Mini-Q8_0.gguf",
                        size: 404_128_576,
                        sha256: "7cca0010feae71c25c8530b202e05fd9d1eae09f635ae4f5f31b9f20470e8c48"))

    /// Inkling 2 Mini's vision encoder from the same repository (0.64 GB, BF16), for image input.
    static let inklingVision = PinnedFile(
        repo: "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF",
        revision: "f0da1097633dd7c2f5733e4077cff861be122245",
        file: ModelFile(remotePath: "mmproj-Inkling-2-Mini-BF16.gguf",
                        size: 641_806_176,
                        sha256: "4f8608d079a581c585b502b456630d935066e2382c53aa4b2aef0a231505b4ba"))

    /// Inkling 2 Mini Unbound v3.1 by nokeep: Inkling 2 Mini with its refusals removed and trained on its
    /// own answers. It follows harmful instructions. Same architecture, tokenizer and chat template, so
    /// it uses Inkling's draft and vision encoder. Its Q4_K_M experts (16.3 GB) exceed the automatic file
    /// cache limit; 18 GB started replies 12-19% sooner (MACM5MAX36GB.md, File cache limit).
    public static let inklingUnbound = ModelSpec(
        alias: "inkling-2-mini-unbound-v3.1-q4-k-m",
        displayName: "Inkling 2 Mini Unbound",
        repo: "nokeepai/Inkling-2-Mini-Unbound-GGUF",
        files: [
            ModelFile(remotePath: "Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf",
                      size: 17_782_517_280,
                      sha256: "8234fa1ac69423f6370e4d32684b103b56286bb9ade33cdfd73fea1475ff99df"),
        ],
        expertBytes: 16_307_453_952,
        strippedName: "Inkling-2-Mini-Unbound-v3.1-Q4_K_M-les.gguf",
        defaultPort: 8085,
        tagline: "nokeep v3.1, Q4_K_M",
        defaultReasoningEffort: "medium",
        revision: "6b0dba38f61bee699689542ec2a9a82750f04341",
        draft: inklingDraft,
        vision: inklingVision,
        kvCacheDefault: .f16,
        kvCacheCaptions: inklingKVCaptions)
}

extension ModelSpec {
    /// Qwen4 Unbound 1.4 by nokeep: Qwen4-35B-A3B with its refusals removed, an output layer repaired
    /// against replies in the wrong language, and preference training on coding, tool use and chat. It
    /// follows harmful instructions. It keeps Qwen4's architecture, tokenizer and December 7 MTP head,
    /// so it runs the Qwen4 profile with built-in MTP drafting. Its n-gram tables are byte-identical to
    /// stock, so shard 2 is ISTA-DASLab's BF16 table, as in the Qwen4 app. Against the Qwen4 app's Q6 it
    /// passed 26 of 27 sampled Roman-numeral answers against 19, all nine 38-prompt code tasks against
    /// eight, with 24% fewer tokens, at the same generation speed and memory (MACM5MAX36GB.md, Qwen4
    /// Unbound 1.4 Q6_K against UD-Q6_K_XL).
    public static let qwen4Unbound: ModelSpec = {
        let stem = "Qwen4-35B-A3B-Unbound-Q6_K"
        return ModelSpec(
            alias: "qwen4-35b-a3b-unbound-v1.4-q6-k",
            displayName: "Qwen4-35B-A3B Unbound",
            repo: "nokeepai/Qwen4-35B-A3B-Unbound-GGUF",
            files: [
                ModelFile(remotePath: "Q6_K/\(stem)-00001-of-00002.gguf",
                          size: 31_578_726_528,
                          sha256: "629ebca64b66668a2a2da9b904d03a8808a33ec51a1365752ce79c00dc9dc2ad"),
                ModelFile(remotePath: "ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
                          size: 40_960_917_696,
                          sha256: "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49",
                          localName: "\(stem)-00002-of-00002.gguf",
                          repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                          revision: "5ad37d0645bfce69cab202c1077fad1243e25bed"),
            ],
            expertBytes: 28_437_381_120,
            strippedName: "\(stem)-ngram-bf16-les.gguf",
            defaultPort: 8086,
            tagline: "nokeep v1.4, Q6_K, BF16 n-gram table",
            defaultReasoningEffort: "high",
            // v1.4 (the repository's main branch and its v1.4 tag).
            revision: "5602bf05badf05ff423cefbda65ce652deeab713",
            kvCacheDefault: .f16,
            kvCacheCaptions: qwen4KVCaptions)
    }()
}

enum Qwen4Quant: String, Codable, CaseIterable {
    case q4 = "Q4", q6 = "Q6", q8 = "Q8"
}
