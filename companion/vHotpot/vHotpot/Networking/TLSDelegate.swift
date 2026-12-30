import CryptoKit
import Foundation
import Security

/// Enforces strict SHA-256 TLS certificate / SPKI pinning against the paired Windows PC's certificate.
final class PinnedTLSDelegate: NSObject, URLSessionDelegate, @unchecked Sendable {
    private let pinnedCertSha256: String
    private let pinnedSpkiSha256: String

    init(pinnedCertSha256: String, pinnedSpkiSha256: String = "") {
        self.pinnedCertSha256 = pinnedCertSha256.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        self.pinnedSpkiSha256 = pinnedSpkiSha256.trimmingCharacters(in: .whitespacesAndNewlines)
        super.init()
    }

    func urlSession(
        _ session: URLSession,
        didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
              let serverTrust = challenge.protectionSpace.serverTrust else {
            completionHandler(.cancelAuthenticationChallenge, nil)
            return
        }

        guard let certChain = SecTrustCopyCertificateChain(serverTrust) as? [SecCertificate],
              let leafCert = certChain.first else {
            completionHandler(.cancelAuthenticationChallenge, nil)
            return
        }

        let derData = SecCertificateCopyData(leafCert) as Data
        let digest = SHA256.hash(data: derData)
        let actualCertSha256 = digest.map { String(format: "%02x", $0) }.joined()

        var matched = !pinnedCertSha256.isEmpty && actualCertSha256 == pinnedCertSha256
        if !matched, !pinnedSpkiSha256.isEmpty,
           let spkiSha256 = Self.extractSpkiBase64Sha256(leafCert: leafCert) {
            matched = (spkiSha256 == pinnedSpkiSha256)
        }

        if matched {
            // Explicitly anchor the pinned leaf certificate on serverTrust for iOS 17/18 URLSession compatibility
            SecTrustSetAnchorCertificates(serverTrust, [leafCert] as CFArray)
            SecTrustSetAnchorCertificatesOnly(serverTrust, true)
            completionHandler(.useCredential, URLCredential(trust: serverTrust))
        } else {
            completionHandler(.cancelAuthenticationChallenge, nil)
        }
    }

    private static func extractSpkiBase64Sha256(leafCert: SecCertificate) -> String? {
        guard let pubKey = SecCertificateCopyKey(leafCert),
              let rawPub = SecKeyCopyExternalRepresentation(pubKey, nil) as Data? else {
            return nil
        }
        // P-256 uncompressed EC SPKI header (ASN.1 OIDs for ecPublicKey + prime256v1)
        let p256Header: [UInt8] = [
            0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02,
            0x01, 0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07, 0x03,
            0x42, 0x00
        ]
        var spki = Data(p256Header)
        spki.append(rawPub)
        let digest = SHA256.hash(data: spki)
        return Data(digest).base64EncodedString()
    }
}
