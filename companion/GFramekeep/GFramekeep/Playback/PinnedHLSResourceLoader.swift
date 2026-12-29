import Foundation
import Network

/// In-process `127.0.0.1` loopback streaming proxy that forwards `AVPlayer`'s HLS (`.m3u8`, `init.mp4`, `.m4s`, `.ts`)
/// and Direct Play (`/direct`) requests to the Windows PC over HTTPS using strict SHA-256 TLS pinning.
///
/// Key properties:
/// - Streams bytes directly from `URLSessionDataDelegate` to `NWConnection` (zero full-segment / multi-GB RAM buffering).
/// - Cancels upstream PC tasks immediately when `AVPlayer` drops a connection on seek or dismiss.
/// - Fully tears down listener, connections, tasks, and dedicated `URLSession` on `stop()` / `deinit`.
private final class OnceFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var claimed = false

    func claim() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if claimed { return false }
        claimed = true
        return true
    }
}

private final class ActiveProxyTransfer: @unchecked Sendable {
    let conn: NWConnection
    let cid: ObjectIdentifier
    let method: String
    private var _task: URLSessionDataTask?
    private let lock = NSLock()
    var headersSent = false
    var closed = false
    private var inFlightBytes: Int = 0
    private var isTaskSuspended: Bool = false
    private static let highWaterBytes: Int = 2 * 1024 * 1024
    private static let lowWaterBytes: Int = 1 * 1024 * 1024

    init(conn: NWConnection, cid: ObjectIdentifier, method: String) {
        self.conn = conn
        self.cid = cid
        self.method = method
    }

    func noteChunkQueued(_ byteCount: Int) {
        var toSuspend: URLSessionDataTask?
        lock.lock()
        inFlightBytes += byteCount
        if !closed && !isTaskSuspended && inFlightBytes >= Self.highWaterBytes {
            isTaskSuspended = true
            toSuspend = _task
        }
        lock.unlock()
        toSuspend?.suspend()
    }

    func noteChunkSent(_ byteCount: Int) {
        var toResume: URLSessionDataTask?
        lock.lock()
        inFlightBytes = max(0, inFlightBytes - byteCount)
        if !closed && isTaskSuspended && inFlightBytes <= Self.lowWaterBytes {
            isTaskSuspended = false
            toResume = _task
        }
        lock.unlock()
        toResume?.resume()
    }

    var task: URLSessionDataTask? {
        get {
            lock.lock()
            defer { lock.unlock() }
            return _task
        }
        set {
            lock.lock()
            _task = newValue
            lock.unlock()
        }
    }

    func markClosed() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if closed { return false }
        closed = true
        return true
    }

    func markHeadersSent() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if closed || headersSent { return false }
        headersSent = true
        return true
    }

    var isClosed: Bool {
        lock.lock()
        defer { lock.unlock() }
        return closed
    }
}

final class LocalPinnedHLSProxy: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let certPin: String
    private let spkiPin: String
    private var proxySession: URLSession!
    private var upstreamBaseURL: URL?
    private var listener: NWListener?
    private let queue = DispatchQueue(label: "com.gframekeep.hlsproxy", qos: .userInitiated)
    private let stateLock = NSLock()
    private var transfersByTaskId: [Int: ActiveProxyTransfer] = [:]
    private var activeConnections: [ObjectIdentifier: NWConnection] = [:]
    private var _listenerDead = false

    var isListenerDead: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _listenerDead || listener == nil
    }

    init(certSha256: String, spkiSha256: String) {
        self.certPin = certSha256
        self.spkiPin = spkiSha256
        super.init()
        let config = URLSessionConfiguration.ephemeral
        config.waitsForConnectivity = false
        config.timeoutIntervalForRequest = 120
        config.timeoutIntervalForResource = 3600
        config.httpMaximumConnectionsPerHost = 6
        self.proxySession = URLSession(configuration: config, delegate: self, delegateQueue: nil)
    }

    convenience init(client: GFramekeepAPIClient) {
        self.init(certSha256: client.tlsCertPin, spkiSha256: client.tlsSpkiPin)
    }

    func start(upstreamBaseHTTPS: URL) async throws -> Int {
        stopListenerOnly()
        self.upstreamBaseURL = upstreamBaseHTTPS

        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        params.requiredLocalEndpoint = NWEndpoint.hostPort(host: .ipv4(.loopback), port: .any)

        let listener = try NWListener(using: params)
        stateLock.lock()
        self._listenerDead = false
        stateLock.unlock()
        self.listener = listener

        try Task.checkCancellation()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { cont in
                let once = OnceFlag()
                listener.stateUpdateHandler = { [weak self] state in
                    switch state {
                    case .ready:
                        if let port = listener.port, once.claim() {
                            cont.resume(returning: Int(port.rawValue))
                        }
                    case .failed(let err):
                        self?.stateLock.lock()
                        self?._listenerDead = true
                        self?.stateLock.unlock()
                        if once.claim() {
                            cont.resume(throwing: err)
                        }
                    case .cancelled:
                        self?.stateLock.lock()
                        self?._listenerDead = true
                        self?.stateLock.unlock()
                        if once.claim() {
                            cont.resume(throwing: CancellationError())
                        }
                    default:
                        break
                    }
                }
                listener.newConnectionHandler = { [weak self] conn in
                    self?.handleConnection(conn)
                }
                listener.start(queue: queue)
                if Task.isCancelled {
                    listener.cancel()
                }
            }
        } onCancel: {
            listener.cancel()
        }
    }

    private func stopListenerOnly() {
        listener?.cancel()
        listener = nil
        stateLock.lock()
        let transfers = Array(transfersByTaskId.values)
        transfersByTaskId.removeAll()
        let conns = Array(activeConnections.values)
        activeConnections.removeAll()
        stateLock.unlock()

        for tr in transfers {
            _ = tr.markClosed()
            tr.task?.cancel()
            tr.conn.cancel()
        }
        for c in conns {
            c.cancel()
        }
    }

    func stop() {
        stopListenerOnly()
        proxySession?.invalidateAndCancel()
    }

    deinit {
        stop()
    }

    private func handleConnection(_ conn: NWConnection) {
        let cid = ObjectIdentifier(conn)
        stateLock.lock()
        activeConnections[cid] = conn
        stateLock.unlock()

        conn.start(queue: queue)
        receiveHTTPHeader(conn, cid: cid, buffer: Data())
    }

    private func receiveHTTPHeader(_ conn: NWConnection, cid: ObjectIdentifier, buffer: Data) {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 16384) { [weak self] data, _, isComplete, error in
            guard let self else { conn.cancel(); return }
            if error != nil {
                self.removeConnection(cid)
                conn.cancel()
                return
            }
            var acc = buffer
            if let data { acc.append(data) }
            if let sep = acc.range(of: Data("\r\n\r\n".utf8)) {
                let headerData = acc[..<sep.lowerBound]
                self.dispatchRequest(conn, cid: cid, headerText: String(data: headerData, encoding: .utf8) ?? "")
                return
            }
            if isComplete || acc.count > 65536 {
                self.removeConnection(cid)
                conn.cancel()
                return
            }
            self.receiveHTTPHeader(conn, cid: cid, buffer: acc)
        }
    }

    private func removeConnection(_ cid: ObjectIdentifier) {
        stateLock.lock()
        activeConnections.removeValue(forKey: cid)
        stateLock.unlock()
    }

    private func dispatchRequest(_ conn: NWConnection, cid: ObjectIdentifier, headerText: String) {
        let lines = headerText.components(separatedBy: "\r\n")
        guard let requestLine = lines.first else {
            sendError(conn, cid: cid, status: 400, message: "Bad Request")
            return
        }
        let parts = requestLine.split(separator: " ", omittingEmptySubsequences: true)
        guard parts.count >= 2 else {
            sendError(conn, cid: cid, status: 400, message: "Malformed HTTP request line")
            return
        }
        let method = String(parts[0]).uppercased()
        let rawTarget = String(parts[1])
        guard method == "GET" || method == "HEAD", let base = upstreamBaseURL else {
            sendError(conn, cid: cid, status: 403, message: "Unsupported method")
            return
        }
        let resolvedURL: URL?
        if let absURL = URL(string: rawTarget), absURL.scheme != nil {
            let encodedPath = absURL.path(percentEncoded: true)
            let encodedQuery = absURL.query(percentEncoded: true).map { "?\($0)" } ?? ""
            resolvedURL = URL(string: encodedPath + encodedQuery, relativeTo: base)?.standardized.absoluteURL
        } else {
            resolvedURL = URL(string: rawTarget, relativeTo: base)?.standardized.absoluteURL
        }
        guard let upstreamURL = resolvedURL, upstreamURL.path.hasPrefix("/api/stream/") else {
            sendError(conn, cid: cid, status: 403, message: "Forbidden proxy path")
            return
        }

        var upstreamReq = URLRequest(url: upstreamURL)
        upstreamReq.httpMethod = method
        upstreamReq.timeoutInterval = 120
        upstreamReq.cachePolicy = .reloadIgnoringLocalCacheData
        // Ask for identity bytes. URLSession would otherwise gunzip HLS playlists and
        // may keep the compressed Content-Length, which truncates the body AVPlayer sees.
        upstreamReq.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        for line in lines.dropFirst() {
            if let colon = line.firstIndex(of: ":") {
                let name = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
                let value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
                if name == "range" {
                    upstreamReq.setValue(value, forHTTPHeaderField: "Range")
                }
            }
        }

        let transfer = ActiveProxyTransfer(conn: conn, cid: cid, method: method)
        let task = proxySession.dataTask(with: upstreamReq)
        transfer.task = task

        stateLock.lock()
        transfersByTaskId[task.taskIdentifier] = transfer
        stateLock.unlock()

        // Cancel upstream PC task immediately if AVPlayer drops this socket (e.g. scrub/seek/dismiss)
        conn.stateUpdateHandler = { [weak self, weak transfer] state in
            switch state {
            case .failed, .cancelled:
                if let transfer, transfer.markClosed() {
                    transfer.task?.cancel()
                }
                self?.removeConnection(cid)
            default:
                break
            }
        }

        task.resume()
    }

    // MARK: - URLSessionDelegate (Pinned TLS)

    func urlSession(
        _ session: URLSession,
        didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        let pinner = PinnedTLSDelegate(pinnedCertSha256: certPin, pinnedSpkiSha256: spkiPin)
        pinner.urlSession(session, didReceive: challenge, completionHandler: completionHandler)
    }

    // MARK: - URLSessionDataDelegate (Zero-Buffer Chunked Streaming)

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        stateLock.lock()
        let transfer = transfersByTaskId[dataTask.taskIdentifier]
        stateLock.unlock()

        guard let transfer, !transfer.isClosed, let http = response as? HTTPURLResponse else {
            completionHandler(.cancel)
            return
        }
        guard transfer.markHeadersSent() else {
            completionHandler(.cancel)
            return
        }

        let statusText = HTTPURLResponse.localizedString(forStatusCode: http.statusCode).capitalized
        var headerBlock = "HTTP/1.1 \(http.statusCode) \(statusText)\r\n"
        if let ct = http.value(forHTTPHeaderField: "Content-Type") {
            headerBlock += "Content-Type: \(ct)\r\n"
        }
        if let cr = http.value(forHTTPHeaderField: "Content-Range") {
            headerBlock += "Content-Range: \(cr)\r\n"
        }
        let encoding = (http.value(forHTTPHeaderField: "Content-Encoding") ?? "").lowercased()
        let urlSessionDecodedBody = encoding.contains("gzip") || encoding.contains("deflate")
        // If URLSession already inflated the body, the original Content-Length is wrong
        // and Content-Encoding must not be forwarded. Connection: close lets AVPlayer
        // read until EOF. Uncompressed Direct Play / Range replies still send length.
        if !urlSessionDecodedBody, let cl = http.value(forHTTPHeaderField: "Content-Length") {
            headerBlock += "Content-Length: \(cl)\r\n"
        }
        headerBlock += "Accept-Ranges: bytes\r\n"
        headerBlock += "Connection: close\r\n\r\n"

        let headData = Data(headerBlock.utf8)
        queue.async {
            if !transfer.isClosed {
                transfer.conn.send(content: headData, isComplete: false, completion: .contentProcessed { _ in })
            }
        }
        completionHandler(transfer.method == "HEAD" ? .cancel : .allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        stateLock.lock()
        let transfer = transfersByTaskId[dataTask.taskIdentifier]
        stateLock.unlock()

        guard let transfer, !transfer.isClosed, transfer.method != "HEAD", !data.isEmpty else {
            return
        }
        let byteCount = data.count
        transfer.noteChunkQueued(byteCount)
        queue.async {
            if !transfer.isClosed {
                transfer.conn.send(content: data, isComplete: false, completion: .contentProcessed { err in
                    transfer.noteChunkSent(byteCount)
                    if err != nil, transfer.markClosed() {
                        transfer.task?.cancel()
                    }
                })
            } else {
                transfer.noteChunkSent(byteCount)
            }
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        stateLock.lock()
        let transfer = transfersByTaskId.removeValue(forKey: task.taskIdentifier)
        stateLock.unlock()

        guard let transfer else { return }
        // Enqueue finalization onto the serial socket queue so every previously queued header and
        // body chunk send runs BEFORE `markClosed()` and `.finalMessage`.
        queue.async { [weak self] in
            if let error, !transfer.isClosed {
                let nsErr = error as NSError
                if nsErr.code != NSURLErrorCancelled && transfer.markHeadersSent() {
                    let body = Data(error.localizedDescription.utf8)
                    let head = "HTTP/1.1 502 Bad Gateway\r\nContent-Type: text/plain\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n"
                    var packet = Data(head.utf8)
                    packet.append(body)
                    _ = transfer.markClosed()
                    transfer.conn.send(content: packet, contentContext: .finalMessage, isComplete: true, completion: .contentProcessed { _ in
                        self?.removeConnection(transfer.cid)
                    })
                    return
                }
            }
            if transfer.markClosed() {
                transfer.conn.send(content: nil, contentContext: .finalMessage, isComplete: true, completion: .contentProcessed { _ in
                    self?.removeConnection(transfer.cid)
                })
            }
        }
    }

    private func sendError(_ conn: NWConnection, cid: ObjectIdentifier, status: Int, message: String) {
        let body = Data(message.utf8)
        let head = "HTTP/1.1 \(status) Error\r\nContent-Type: text/plain\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n"
        var packet = Data(head.utf8)
        packet.append(body)
        queue.async { [weak self] in
            conn.send(content: packet, contentContext: .finalMessage, isComplete: true, completion: .contentProcessed { _ in
                self?.removeConnection(cid)
            })
        }
    }
}
