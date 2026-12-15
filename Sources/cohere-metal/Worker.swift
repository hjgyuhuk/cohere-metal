import CohereMetal
import Foundation

/// Runs a persistent NDJSON stdin/stdout transcription worker for desktop app integration (e.g., RikkaDesk).
///
/// Protocol (one JSON object per line):
/// - Startup emits:
///     `{"type":"ready","model":"...","compact":false,"folder":"...","loadMs":123.4}`
///   or on fatal init error:
///     `{"type":"error","code":"needs_macos_26|missing_model|...","message":"..."}` and exits 1.
/// - Stdin commands:
///     `{"id":"seg-1","pcmBase64":"...","language":"auto","verbatim":false}` (16 kHz mono signed 16-bit LE PCM)
///     `{"id":"seg-2","path":"/path/to/audio.wav","language":"zh","verbatim":false}`
///     `{"cmd":"keepWarm","enabled":true}`
///     `{"cmd":"unload"}`
///     `{"cmd":"ping"}`
///     `{"cmd":"shutdown"}`
/// - Stdout responses:
///     `{"type":"result","id":"seg-1","text":"...","ms":18.4}`
///     `{"type":"error","id":"seg-1","code":"...","message":"..."}`
///     `{"type":"ack","cmd":"keepWarm","enabled":true}`
///     `{"type":"ack","cmd":"unload"}`
///     `{"type":"ack","cmd":"shutdown"}`
///     `{"type":"pong"}`
/// - Closing stdin (EOF) cleanly tears down the timer and GPU buffers and exits 0.
func runWorker(
    args: [String],
    defaultMode: Engine.Mode,
    defaultLanguage: String,
    int4: Set<Engine.Role>,
    encoderBackend: Engine.EncoderBackend
) -> Never {
    // Ignore SIGPIPE so a parent closing the pipe turns into a catchable write error instead of killing the process.
    signal(SIGPIPE, SIG_IGN)

    let stdoutHandle = FileHandle.standardOutput

    /// Writes a single NDJSON line atomically. Returns false if the stdout pipe is broken.
    @discardableResult
    func emit(_ object: [String: Any]) -> Bool {
        guard var data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]) else {
            return true
        }
        data.append(0x0A)
        do {
            try stdoutHandle.write(contentsOf: data)
            return true
        } catch {
            return false
        }
    }

    func errorCode(for error: Error) -> String {
        if let engineError = error as? EngineError {
            switch engineError {
            case .needsMacOS26: return "needs_macos_26"
            case .noGPU: return "no_gpu"
            case .missingKernels: return "missing_kernels"
            case .missingModel: return "missing_model"
            case .badModel: return "bad_model"
            }
        }
        return "runtime_error"
    }

    let modelDirRaw = option("--model-dir", in: args)
    let hasExplicitModelDir = modelDirRaw != nil && !modelDirRaw!.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    let compactDirRaw = option("--compact", in: args) ?? (hasExplicitModelDir ? nil : ProcessInfo.processInfo.environment["COHERE_METAL_COMPACT"])
    let isCompact = compactDirRaw != nil && !compactDirRaw!.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty

    let targetFolder: URL = {
        if let raw = isCompact ? compactDirRaw : modelDirRaw,
           !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let expanded = (raw.trimmingCharacters(in: .whitespacesAndNewlines) as NSString).expandingTildeInPath
            return URL(fileURLWithPath: expanded, isDirectory: true)
        }
        return Model.defaultFolder
    }()

    let gpuQueue = DispatchQueue(label: "com.cohere-metal.worker.gpu")
    var standardEngine: Engine?
    var compactEngine: CompactEngine?
    var keepWarmTimer: DispatchSourceTimer?
    var lastInferNs: UInt64 = 0

    func stopKeepWarmTimerLocked() {
        keepWarmTimer?.cancel()
        keepWarmTimer = nil
    }

    func ensureLoadedLocked() throws -> (modelName: String, loadMs: Double) {
        if isCompact {
            if compactEngine != nil {
                return ("compact", 0)
            }
            let t0 = DispatchTime.now().uptimeNanoseconds
            compactEngine = try CompactEngine(folder: targetFolder)
            let loadMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
            return ("compact", loadMs)
        } else {
            if let eng = standardEngine {
                return (eng.model.config.model, 0)
            }
            let t0 = DispatchTime.now().uptimeNanoseconds
            let eng = try Engine(folder: targetFolder, int4: int4, encoder: encoderBackend)
            standardEngine = eng
            let loadMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
            return (eng.model.config.model, loadMs)
        }
    }

    func setKeepWarmLocked(_ enabled: Bool) throws {
        stopKeepWarmTimerLocked()
        guard enabled, !isCompact else { return }
        // Reload weights if previously unloaded so keepWarm actually raises GPU clocks before the first clip arrives.
        _ = try ensureLoadedLocked()
        let timer = DispatchSource.makeTimerSource(queue: gpuQueue)
        timer.schedule(deadline: .now() + .milliseconds(1500), repeating: .milliseconds(1500))
        timer.setEventHandler {
            autoreleasepool {
                guard let eng = standardEngine else { return }
                let now = DispatchTime.now().uptimeNanoseconds
                if lastInferNs > 0 && now >= lastInferNs && (now - lastInferNs) < 1_000_000_000 {
                    return
                }
                try? eng.keepWarm()
                lastInferNs = DispatchTime.now().uptimeNanoseconds
            }
        }
        timer.resume()
        keepWarmTimer = timer
    }

    func shutdownAndExit(_ code: Int32) -> Never {
        gpuQueue.sync {
            stopKeepWarmTimerLocked()
            standardEngine = nil
            compactEngine = nil
        }
        exit(code)
    }

    // Eagerly load model on startup so missing weights / unsupported macOS fail fast with a structured event.
    var initError: Error?
    var loadedModelName = ""
    var initialLoadMs = 0.0
    gpuQueue.sync {
        autoreleasepool {
            do {
                let info = try ensureLoadedLocked()
                loadedModelName = info.modelName
                initialLoadMs = info.loadMs
            } catch {
                initError = error
            }
        }
    }
    if let initError {
        emit([
            "type": "error",
            "code": errorCode(for: initError),
            "message": initError.localizedDescription,
        ])
        exit(1)
    }

    if !emit([
        "type": "ready",
        "model": loadedModelName,
        "compact": isCompact,
        "folder": targetFolder.path,
        "loadMs": (initialLoadMs * 10).rounded() / 10,
    ]) {
        shutdownAndExit(0)
    }

    // Read NDJSON commands until stdin closes (EOF) or shutdown is requested.
    var shouldExit = false
    while !shouldExit, let line = readLine(strippingNewline: true) {
        autoreleasepool {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { return }

            guard let rawData = trimmed.data(using: .utf8),
                  let parsed = try? JSONSerialization.jsonObject(with: rawData) as? [String: Any]
            else {
                if !emit([
                    "type": "error",
                    "code": "invalid_json",
                    "message": "Invalid JSON line received on stdin",
                ]) {
                    shouldExit = true
                }
                return
            }

            let reqId = parsed["id"] as? String

            if let cmd = (parsed["cmd"] as? String) ?? (parsed["type"] as? String) {
                switch cmd {
                case "ping":
                    var resp: [String: Any] = ["type": "pong"]
                    if let reqId { resp["id"] = reqId }
                    if !emit(resp) { shouldExit = true }
                    return

                case "keepWarm":
                    let enabled = (parsed["enabled"] as? Bool) ?? false
                    var keepWarmError: Error?
                    gpuQueue.sync {
                        do {
                            try setKeepWarmLocked(enabled)
                        } catch {
                            keepWarmError = error
                        }
                    }
                    if let keepWarmError {
                        var resp: [String: Any] = [
                            "type": "error",
                            "code": errorCode(for: keepWarmError),
                            "message": keepWarmError.localizedDescription,
                        ]
                        if let reqId { resp["id"] = reqId }
                        if !emit(resp) { shouldExit = true }
                    } else {
                        var resp: [String: Any] = ["type": "ack", "cmd": "keepWarm", "enabled": enabled && !isCompact]
                        if let reqId { resp["id"] = reqId }
                        if !emit(resp) { shouldExit = true }
                    }
                    return

                case "unload":
                    gpuQueue.sync {
                        stopKeepWarmTimerLocked()
                        standardEngine = nil
                        compactEngine = nil
                    }
                    var resp: [String: Any] = ["type": "ack", "cmd": "unload"]
                    if let reqId { resp["id"] = reqId }
                    if !emit(resp) { shouldExit = true }
                    return

                case "shutdown":
                    var resp: [String: Any] = ["type": "ack", "cmd": "shutdown"]
                    if let reqId { resp["id"] = reqId }
                    emit(resp)
                    shouldExit = true
                    return

                case "transcribe":
                    break

                default:
                    var resp: [String: Any] = [
                        "type": "error",
                        "code": "unknown_command",
                        "message": "Unknown command: \(cmd)",
                    ]
                    if let reqId { resp["id"] = reqId }
                    if !emit(resp) { shouldExit = true }
                    return
                }
            }

            let id = reqId ?? UUID().uuidString
            let reqLang = ((parsed["language"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
                .flatMap { $0.isEmpty ? nil : $0 } ?? defaultLanguage
            let reqMode: Engine.Mode = {
                if let verbatim = parsed["verbatim"] as? Bool {
                    return verbatim ? .verbatim : .clean
                }
                if let modeStr = (parsed["mode"] as? String)?.lowercased() {
                    return modeStr == "verbatim" ? .verbatim : .clean
                }
                return defaultMode
            }()

            // Decode audio outside the GPU queue so keepWarm / scheduling overhead stays minimal.
            let samples: [Float]
            if let pcmBase64 = parsed["pcmBase64"] as? String {
                guard let pcmData = Data(base64Encoded: pcmBase64) else {
                    if !emit([
                        "type": "error",
                        "id": id,
                        "code": "invalid_audio",
                        "message": "Invalid base64 in pcmBase64",
                    ]) {
                        shouldExit = true
                    }
                    return
                }
                samples = AudioLoader.fromPCM16(pcmData)
            } else if let path = parsed["path"] as? String, !path.isEmpty {
                do {
                    let expanded = (path as NSString).expandingTildeInPath
                    samples = try AudioLoader.load16kMono(path: expanded)
                } catch {
                    if !emit([
                        "type": "error",
                        "id": id,
                        "code": "invalid_audio",
                        "message": error.localizedDescription,
                    ]) {
                        shouldExit = true
                    }
                    return
                }
            } else {
                if !emit([
                    "type": "error",
                    "id": id,
                    "code": "missing_audio",
                    "message": "Request must include pcmBase64 or path",
                ]) {
                    shouldExit = true
                }
                return
            }

            if samples.isEmpty {
                if !emit([
                    "type": "result",
                    "id": id,
                    "text": "",
                    "ms": 0.0,
                ]) {
                    shouldExit = true
                }
                return
            }

            var resultText: String?
            var elapsedMs = 0.0
            var runError: Error?

            gpuQueue.sync {
                autoreleasepool {
                    do {
                        _ = try ensureLoadedLocked()
                        let t0 = DispatchTime.now().uptimeNanoseconds
                        if isCompact, let ce = compactEngine {
                            resultText = try ce.transcribe(samples, mode: reqMode, language: reqLang).text
                        } else if let eng = standardEngine {
                            resultText = try eng.transcribe(samples, mode: reqMode, language: reqLang).text
                        } else {
                            throw EngineError.badModel("Engine failed to initialize")
                        }
                        elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                        lastInferNs = DispatchTime.now().uptimeNanoseconds
                    } catch {
                        runError = error
                    }
                }
            }

            if let runError {
                if !emit([
                    "type": "error",
                    "id": id,
                    "code": errorCode(for: runError),
                    "message": runError.localizedDescription,
                ]) {
                    shouldExit = true
                }
            } else {
                if !emit([
                    "type": "result",
                    "id": id,
                    "text": resultText ?? "",
                    "ms": (elapsedMs * 10).rounded() / 10,
                ]) {
                    shouldExit = true
                }
            }
        }
    }

    shutdownAndExit(0)
}
