import CryptoKit
import Foundation

enum CompanionAPIError: LocalizedError {
    case notPaired
    case deviceRevoked
    case sessionExpired
    case invalidCredentials(String)
    case rateLimited(String)
    case staleProfileEpoch
    case serverError(Int, String)
    case invalidURL

    var errorDescription: String? {
        switch self {
        case .notPaired: return "This device is not paired with a GFramekeep PC."
        case .deviceRevoked: return "This device was revoked on the PC. Pair it again from Companion Devices on your PC."
        case .sessionExpired: return "Your live PC session ended. Sign in again to reconnect."
        case .invalidCredentials(let msg): return msg
        case .rateLimited(let msg): return msg
        case .staleProfileEpoch: return "Profile changed; stale request ignored."
        case .serverError(_, let msg): return msg
        case .invalidURL: return "Invalid PC server address."
        }
    }

    static func friendlyMessage(for error: Error) -> String {
        if let apiErr = error as? CompanionAPIError {
            return apiErr.localizedDescription
        }
        let nsErr = error as NSError
        if nsErr.domain == NSURLErrorDomain {
            switch nsErr.code {
            case NSURLErrorTimedOut:
                return "Could not reach your PC in time. Make sure GFramekeep is open with Remote Access enabled on the same Wi-Fi."
            case NSURLErrorCannotConnectToHost, NSURLErrorCannotFindHost:
                return "PC is unreachable at this address. Check Wi-Fi, Windows Firewall, or edit the PC address below."
            case NSURLErrorNotConnectedToInternet, NSURLErrorNetworkConnectionLost:
                return "No local network connection. Connect to the same Wi-Fi as your Windows PC and try again."
            case NSURLErrorServerCertificateUntrusted, NSURLErrorSecureConnectionFailed:
                return "TLS certificate verification failed. If the PC certificate changed, re-pair this device from Companion Devices."
            case NSURLErrorCancelled:
                return "Request was cancelled."
            default:
                break
            }
        }
        return error.localizedDescription
    }

    static func isTransportError(_ error: Error) -> Bool {
        let nsErr = error as NSError
        guard nsErr.domain == NSURLErrorDomain else { return false }
        return [
            NSURLErrorTimedOut,
            NSURLErrorCannotConnectToHost,
            NSURLErrorCannotFindHost,
            NSURLErrorNetworkConnectionLost,
        ].contains(nsErr.code)
    }
}

/// Profile-scoped, TLS-pinned HTTPS API client communicating with the Windows PC.
final class GFramekeepAPIClient: @unchecked Sendable {
    private let receipt: PairingReceipt
    private let session: URLSession

    init(receipt: PairingReceipt) {
        self.receipt = receipt
        let config = URLSessionConfiguration.ephemeral
        config.waitsForConnectivity = false
        config.timeoutIntervalForRequest = 90
        config.timeoutIntervalForResource = 600
        let delegate = PinnedTLSDelegate(pinnedCertSha256: receipt.certSha256, pinnedSpkiSha256: receipt.spkiSha256)
        self.session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
    }

    deinit {
        session.invalidateAndCancel()
    }

    var tlsCertPin: String { receipt.certSha256 }
    var tlsSpkiPin: String { receipt.spkiSha256 }

    var baseURL: String {
        let host = receipt.host
        let formattedHost = (host.contains(":") && !host.hasPrefix("[")) ? "[\(host)]" : host
        return "https://\(formattedHost):\(receipt.port)"
    }

    var serverCacheKey: String {
        let digest = SHA256.hash(data: Data("\(receipt.deviceId):\(receipt.certSha256)".utf8))
        return digest.prefix(8).map { String(format: "%02x", $0) }.joined()
    }

    var pinnedSession: URLSession { session }

    static func completePairing(offer: PairingOfferParsed, deviceName: String, deviceModel: String) async throws -> PairingReceipt {
        let config = URLSessionConfiguration.ephemeral
        let delegate = PinnedTLSDelegate(pinnedCertSha256: offer.certSha256, pinnedSpkiSha256: offer.spkiSha256)
        let sess = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
        defer { sess.finishTasksAndInvalidate() }
        let formattedHost = (offer.host.contains(":") && !offer.host.hasPrefix("[")) ? "[\(offer.host)]" : offer.host
        guard let url = URL(string: "https://\(formattedHost):\(offer.port)/api/companion/pair/complete") else {
            throw CompanionAPIError.invalidURL
        }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("companion", forHTTPHeaderField: "X-Framekeep-Client")
        let body: [String: String] = [
            "token": offer.token,
            "device_name": deviceName,
            "device_model": deviceModel,
            "platform": "iOS"
        ]
        req.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await sess.data(for: req)
        guard let http = response as? HTTPURLResponse else {
            throw CompanionAPIError.serverError(0, "No response from PC")
        }
        guard (200..<300).contains(http.statusCode) else {
            let detail = Self.extractDetail(data) ?? "Pairing failed (\(http.statusCode))"
            throw CompanionAPIError.serverError(http.statusCode, detail)
        }
        struct PairDone: Decodable, Sendable {
            let device_id: String
            let device_secret: String
            let cert_sha256: String
            let spki_sha256: String
            let bonjour_name: String?
            let configured_username: String?
            let credentials_configured: Bool?
        }
        let decoded = try JSONDecoder().decode(PairDone.self, from: data)
        return PairingReceipt(
            deviceId: decoded.device_id,
            deviceSecret: decoded.device_secret,
            host: offer.host,
            port: offer.port,
            bonjourName: decoded.bonjour_name ?? offer.bonjourName,
            certSha256: decoded.cert_sha256,
            spkiSha256: decoded.spki_sha256,
            username: decoded.configured_username
        )
    }

    func checkHealth() async -> Bool {
        guard let url = URL(string: "\(baseURL)/api/health") else { return false }
        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        req.timeoutInterval = 4.0
        req.setValue("companion", forHTTPHeaderField: "X-Framekeep-Client")
        do {
            let (_, resp) = try await session.data(for: req)
            if let http = resp as? HTTPURLResponse {
                return (200..<300).contains(http.statusCode)
            }
            return false
        } catch {
            return false
        }
    }

    func login(username: String, password: String) async throws -> LoginResponse {
        let payload: [String: String] = [
            "device_id": receipt.deviceId,
            "device_secret": receipt.deviceSecret,
            "username": username,
            "password": password
        ]
        return try await request(
            path: "/api/companion/login",
            method: "POST",
            body: try JSONSerialization.data(withJSONObject: payload),
            sessionToken: nil,
            profile: nil,
            epoch: nil
        )
    }

    func request<T: Decodable & Sendable>(
        path: String,
        method: String = "GET",
        body: Data? = nil,
        sessionToken: String?,
        profile: CompanionProfile?,
        epoch: Int?
    ) async throws -> T {
        guard let url = URL(string: "\(baseURL)\(path)") else {
            throw CompanionAPIError.invalidURL
        }
        var req = URLRequest(url: url)
        req.httpMethod = method
        req.setValue("companion", forHTTPHeaderField: "X-Framekeep-Client")
        if body != nil {
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = body
        }
        if let token = sessionToken {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        if let profile {
            req.setValue(profile.rawValue, forHTTPHeaderField: "X-Framekeep-Profile")
        }
        if let epoch {
            req.setValue(String(epoch), forHTTPHeaderField: "X-Framekeep-Epoch")
        }

        let (data, response) = try await session.data(for: req)
        guard let http = response as? HTTPURLResponse else {
            throw CompanionAPIError.serverError(0, "Network error")
        }
        if http.statusCode == 401 {
            let detail = Self.extractDetail(data) ?? ""
            if detail.contains("DEVICE_REVOKED") || detail.contains("DEVICE_UNKNOWN") || detail.contains("DEVICE_SECRET_INVALID") {
                throw CompanionAPIError.deviceRevoked
            }
            if path == "/api/companion/login" {
                throw CompanionAPIError.invalidCredentials(detail.isEmpty ? "Invalid companion username or password." : detail)
            }
            if path == "/api/profiles/switch" {
                let upper = detail.uppercased()
                let isRealSessionLoss = upper.contains("SESSION_EXPIRED")
                    || upper.contains("SESSION_NOT_FOUND")
                    || upper.contains("SESSION_INVALID")
                    || upper.contains("COMPANION_DISABLED")
                if !isRealSessionLoss {
                    throw CompanionAPIError.invalidCredentials(detail.isEmpty ? "Incorrect Super User password." : detail)
                }
            }
            throw CompanionAPIError.sessionExpired
        }
        if http.statusCode == 429 {
            let detail = Self.extractDetail(data) ?? "Too many attempts. Please wait a moment and try again."
            throw CompanionAPIError.rateLimited(detail)
        }
        if http.statusCode == 409 {
            let detail = Self.extractDetail(data) ?? ""
            if detail.contains("MISMATCH") {
                throw CompanionAPIError.staleProfileEpoch
            }
            throw CompanionAPIError.serverError(409, detail)
        }
        guard (200..<300).contains(http.statusCode) else {
            throw CompanionAPIError.serverError(http.statusCode, Self.extractDetail(data) ?? "HTTP \(http.statusCode)")
        }
        return try JSONDecoder().decode(T.self, from: data)
    }

    func fetchImageDataConditional(
        path: String,
        etag: String?,
        sessionToken: String,
        profile: CompanionProfile,
        epoch: Int
    ) async throws -> (data: Data?, etag: String?, notModified: Bool) {
        let sanitized = path.replacingOccurrences(of: "\\", with: "/")
        var comps = URLComponents(string: baseURL)
        if let qIdx = sanitized.firstIndex(of: "?") {
            let pathPart = String(sanitized[..<qIdx])
            let queryPart = String(sanitized[sanitized.index(after: qIdx)...])
            comps?.path = pathPart.hasPrefix("/") ? pathPart : "/\(pathPart)"
            comps?.query = queryPart
        } else {
            comps?.path = sanitized.hasPrefix("/") ? sanitized : "/\(sanitized)"
        }
        guard let url = comps?.url else {
            throw CompanionAPIError.invalidURL
        }
        var req = URLRequest(url: url)
        req.setValue("companion", forHTTPHeaderField: "X-Framekeep-Client")
        req.setValue("Bearer \(sessionToken)", forHTTPHeaderField: "Authorization")
        req.setValue(profile.rawValue, forHTTPHeaderField: "X-Framekeep-Profile")
        req.setValue(String(epoch), forHTTPHeaderField: "X-Framekeep-Epoch")
        if let etag, !etag.isEmpty {
            req.setValue(etag, forHTTPHeaderField: "If-None-Match")
        }
        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse else {
            throw CompanionAPIError.serverError(0, "Image fetch failed")
        }
        let respEtag = http.value(forHTTPHeaderField: "ETag")
        if http.statusCode == 304 {
            return (nil, respEtag ?? etag, true)
        }
        guard (200..<300).contains(http.statusCode) else {
            throw CompanionAPIError.serverError(http.statusCode, "Image fetch failed")
        }
        return (data, respEtag, false)
    }

    func fetchImageData(path: String, sessionToken: String, profile: CompanionProfile, epoch: Int) async throws -> Data {
        let res = try await fetchImageDataConditional(
            path: path,
            etag: nil,
            sessionToken: sessionToken,
            profile: profile,
            epoch: epoch
        )
        guard let data = res.data else {
            throw CompanionAPIError.serverError(0, "Image fetch failed")
        }
        return data
    }

    private static func extractDetail(_ data: Data) -> String? {
        if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let detail = obj["detail"] as? String {
            return detail
        }
        return String(data: data, encoding: .utf8)
    }
}
