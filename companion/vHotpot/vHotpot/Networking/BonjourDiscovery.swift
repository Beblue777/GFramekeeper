import Combine
import Foundation
import Network

struct DiscoveredPC: Identifiable, Hashable, Sendable {
    var id: String { "\(name):\(host):\(port)" }
    let name: String
    let host: String
    let port: Int
    let certSha256Prefix: String?
}

private final class BonjourOnceFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var finished = false

    func claim() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if finished { return false }
        finished = true
        return true
    }
}

/// Discovers vHotpot Windows PCs advertising `_vhotpot._tcp` (and legacy `_gframekeep._tcp` / `_framekeep._tcp`) via Bonjour/mDNS.
/// Prefers TXT record metadata (`host`, `cert_sha256`) so discovery never sprays raw unencrypted TCP handshakes
/// at the PC's TLS port, and removes offline entries cleanly when services disappear.
@MainActor
final class BonjourDiscovery: ObservableObject {
    @Published var discovered: [DiscoveredPC] = []
    private var browsers: [NWBrowser] = []
    private var resolvedByServiceKey: [String: DiscoveredPC] = [:]
    private var inFlightResolutions: Set<String> = []
    private var activeStartCount: Int = 0
    private var browseGeneration: Int = 0

    func start(retain: Bool = true) {
        if retain {
            activeStartCount += 1
        }
        if !browsers.isEmpty {
            return
        }
        browseGeneration &+= 1
        let myGen = browseGeneration
        resolvedByServiceKey.removeAll()
        inFlightResolutions.removeAll()
        discovered.removeAll()
        for serviceType in ["_vhotpot._tcp", "_gframekeep._tcp", "_framekeep._tcp"] {
            let params = NWParameters()
            params.includePeerToPeer = true
            let descriptor = NWBrowser.Descriptor.bonjourWithTXTRecord(type: serviceType, domain: "local.")
            let b = NWBrowser(for: descriptor, using: params)
            b.browseResultsChangedHandler = { [weak self] _, changes in
                Task { @MainActor [weak self] in
                    guard let self, self.browseGeneration == myGen else { return }
                    for change in changes {
                        switch change {
                        case .added(let result):
                            self.handleAdded(result, generation: myGen)
                        case .changed(_, let newResult, _):
                            self.handleAdded(newResult, generation: myGen)
                        case .removed(let result):
                            if case let .service(name, type, domain, _) = result.endpoint {
                                let key = "\(name)|\(type)|\(domain)"
                                self.resolvedByServiceKey.removeValue(forKey: key)
                                self.inFlightResolutions.remove(key)
                                self.rebuildPublishedList()
                            }
                        case .identical:
                            break
                        @unknown default:
                            break
                        }
                    }
                }
            }
            b.start(queue: .global(qos: .userInitiated))
            browsers.append(b)
        }
    }

    func stop(force: Bool = false) {
        if !force {
            activeStartCount = max(0, activeStartCount - 1)
            if activeStartCount > 0 {
                return
            }
        } else {
            activeStartCount = 0
        }
        browseGeneration &+= 1
        for b in browsers {
            b.cancel()
        }
        browsers.removeAll()
        inFlightResolutions.removeAll()
    }

    private func handleAdded(_ result: NWBrowser.Result, generation: Int) {
        guard case let .service(name, type, domain, _) = result.endpoint else { return }
        let key = "\(name)|\(type)|\(domain)"

        var txtHost: String?
        var txtPort: Int?
        var txtCertPrefix: String?
        if case let .bonjour(txt) = result.metadata {
            if let h = txt["host"]?.trimmingCharacters(in: .whitespacesAndNewlines), !h.isEmpty {
                txtHost = h
            }
            if let pStr = txt["port"]?.trimmingCharacters(in: .whitespacesAndNewlines),
               let p = Int(pStr), (1...65534).contains(p) {
                txtPort = p
            }
            if let c = txt["cert_sha256"]?.trimmingCharacters(in: .whitespacesAndNewlines), !c.isEmpty {
                txtCertPrefix = c.lowercased()
            }
        }

        // Fast path: when TXT carries both host and port, publish immediately without opening
        // a raw TCP socket to the PC's TLS listener (avoids TLS handshake noise in server logs).
        if let txtHost, let txtPort {
            let updated = DiscoveredPC(
                name: name,
                host: txtHost,
                port: txtPort,
                certSha256Prefix: txtCertPrefix ?? resolvedByServiceKey[key]?.certSha256Prefix
            )
            resolvedByServiceKey[key] = updated
            rebuildPublishedList()
            return
        }

        if let txtHost, let existing = resolvedByServiceKey[key] {
            let updated = DiscoveredPC(name: name, host: txtHost, port: existing.port, certSha256Prefix: txtCertPrefix ?? existing.certSha256Prefix)
            resolvedByServiceKey[key] = updated
            rebuildPublishedList()
            return
        }

        guard !inFlightResolutions.contains(key) else { return }
        inFlightResolutions.insert(key)
        resolveEndpoint(
            serviceKey: key,
            name: name,
            txtHost: txtHost,
            txtCertPrefix: txtCertPrefix,
            endpoint: .service(name: name, type: type, domain: domain, interface: nil),
            generation: generation
        )
    }

    private func rebuildPublishedList() {
        let next = Array(resolvedByServiceKey.values).sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
        if discovered != next {
            discovered = next
        }
    }

    nonisolated private func resolveEndpoint(
        serviceKey: String,
        name: String,
        txtHost: String?,
        txtCertPrefix: String?,
        endpoint: NWEndpoint,
        generation: Int
    ) {
        let tcpParams = NWParameters.tcp
        tcpParams.expiredDNSBehavior = .allow
        let conn = NWConnection(to: endpoint, using: tcpParams)
        let queue = DispatchQueue(label: "com.vhotpot.bonjour.resolve")
        let once = BonjourOnceFlag()

        @Sendable func finish(entry: DiscoveredPC?) {
            guard once.claim() else { return }
            conn.cancel()
            Task { @MainActor [weak self] in
                guard let self, self.browseGeneration == generation else { return }
                self.inFlightResolutions.remove(serviceKey)
                if let entry {
                    self.resolvedByServiceKey[serviceKey] = entry
                    self.rebuildPublishedList()
                }
            }
        }

        queue.asyncAfter(deadline: .now() + 4.0) {
            finish(entry: nil)
        }

        conn.stateUpdateHandler = { state in
            switch state {
            case .ready:
                guard let path = conn.currentPath,
                      let remote = path.remoteEndpoint,
                      case let .hostPort(host, port) = remote else {
                    finish(entry: nil)
                    return
                }
                let chosenHost: String
                if let txtHost, !txtHost.isEmpty {
                    chosenHost = txtHost
                } else {
                    let rawHost = "\(host)"
                    if rawHost.contains(":") {
                        // Skip unresolvable link-local fe80:: addresses when no IPv4 TXT host is advertised
                        if rawHost.lowercased().hasPrefix("fe80:") {
                            finish(entry: nil)
                            return
                        }
                        let stripped = rawHost.components(separatedBy: "%").first ?? rawHost
                        chosenHost = "[\(stripped)]"
                    } else {
                        chosenHost = rawHost
                    }
                }
                finish(entry: DiscoveredPC(name: name, host: chosenHost, port: Int(port.rawValue), certSha256Prefix: txtCertPrefix))
            case .failed, .cancelled:
                finish(entry: nil)
            default:
                break
            }
        }
        conn.start(queue: queue)
    }
}
