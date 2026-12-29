import CryptoKit
import Foundation
import LocalAuthentication
import Security

/// Device-only Keychain storage (`kSecAttrAccessibleWhenUnlockedThisDeviceOnly`).
/// Pairing receipts, live session tokens, biometric quick-login credentials, and optional app
/// passcode hashes NEVER sync via iCloud Keychain.
final class KeychainStore: @unchecked Sendable {
    static let shared = KeychainStore()
    private let service = "com.gframekeep.companion"
    private let legacyService = "com.framekeep.companion"
    private let pairingKey = "pairing_receipt_v1"
    private let passcodeKey = "app_lock_passcode_hash_v1"
    private let cacheKeyAccount = "superuser_local_cache_key_v1"
    private let sessionTokenKey = "live_session_token_v1"
    private let quickLoginPasswordKey = "companion_quick_login_pw_v1"
    private let superUserQuickPasswordKey = "superuser_quick_unlock_pw_v1"

    private let lock = NSRecursiveLock()

    private init() {}

    func savePairingReceipt(_ receipt: PairingReceipt) throws {
        let data = try JSONEncoder().encode(receipt)
        try writeItem(key: pairingKey, data: data)
    }

    func loadPairingReceipt() -> PairingReceipt? {
        guard let data = readItem(key: pairingKey) else { return nil }
        return try? JSONDecoder().decode(PairingReceipt.self, from: data)
    }

    func deletePairingReceipt() {
        deleteItem(key: pairingKey)
    }

    func saveAppPasscode(_ passcode: String) throws {
        let digest = SHA256.hash(data: Data("gframekeep-applock:\(passcode)".utf8))
        let hex = digest.map { String(format: "%02x", $0) }.joined()
        try writeItem(key: passcodeKey, data: Data(hex.utf8))
    }

    func verifyAppPasscode(_ candidate: String) -> Bool {
        guard let stored = readItem(key: passcodeKey),
              let storedHex = String(data: stored, encoding: .utf8) else {
            return false
        }
        let digest = SHA256.hash(data: Data("gframekeep-applock:\(candidate)".utf8))
        let hex = digest.map { String(format: "%02x", $0) }.joined()
        if hex == storedHex {
            return true
        }
        // Migrate legacy passcode hash transparently on first unlock
        let legacyDigest = SHA256.hash(data: Data("framekeep-applock:\(candidate)".utf8))
        let legacyHex = legacyDigest.map { String(format: "%02x", $0) }.joined()
        if legacyHex == storedHex {
            try? saveAppPasscode(candidate)
            return true
        }
        return false
    }

    func hasAppPasscode() -> Bool {
        readItem(key: passcodeKey) != nil
    }

    func clearAppPasscode() {
        deleteItem(key: passcodeKey)
    }

    /// Read-only lookup for the Super User cache encryption key (never generates a new key on read).
    func loadSuperUserCacheKey() -> Data? {
        lock.lock()
        defer { lock.unlock() }
        if let existing = readItem(key: cacheKeyAccount), existing.count == 32 {
            return existing
        }
        return nil
    }

    func loadOrCreateSuperUserCacheKey() -> Data? {
        lock.lock()
        defer { lock.unlock() }
        if let existing = readItem(key: cacheKeyAccount), existing.count == 32 {
            return existing
        }
        var bytes = [UInt8](repeating: 0, count: 32)
        let status = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
        guard status == errSecSuccess else { return nil }
        let keyData = Data(bytes)
        try? writeItem(key: cacheKeyAccount, data: keyData)
        return keyData
    }

    func deleteSuperUserCacheKey() {
        deleteItem(key: cacheKeyAccount)
    }

    // ---- Live Companion Session Token (resumes across iOS eviction while PC stays running) ----

    func saveSessionToken(_ token: String) {
        guard !token.isEmpty else { return }
        try? writeItem(key: sessionTokenKey, data: Data(token.utf8))
    }

    func loadSessionToken() -> String? {
        guard let data = readItemFromService(service, key: sessionTokenKey),
              let tok = String(data: data, encoding: .utf8),
              !tok.isEmpty else {
            return nil
        }
        return tok
    }

    func deleteSessionToken() {
        deleteItem(key: sessionTokenKey)
    }

    // ---- Opt-In Biometric Quick Sign-In (Companion Login Password) ----

    func saveQuickLoginPassword(_ password: String) throws {
        try writeItem(key: quickLoginPasswordKey, data: Data(password.utf8))
    }

    func hasQuickLoginPassword() -> Bool {
        readItemFromService(service, key: quickLoginPasswordKey) != nil
    }

    func loadQuickLoginPassword() -> String? {
        guard let data = readItemFromService(service, key: quickLoginPasswordKey) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    func deleteQuickLoginPassword() {
        deleteItem(key: quickLoginPasswordKey)
    }

    // ---- Opt-In Biometric Super User Quick-Unlock Password ----

    func saveSuperUserQuickPassword(_ password: String) throws {
        try writeItem(key: superUserQuickPasswordKey, data: Data(password.utf8))
    }

    func hasSuperUserQuickPassword() -> Bool {
        readItemFromService(service, key: superUserQuickPasswordKey) != nil
    }

    func loadSuperUserQuickPassword() -> String? {
        guard let data = readItemFromService(service, key: superUserQuickPasswordKey) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    func deleteSuperUserQuickPassword() {
        deleteItem(key: superUserQuickPasswordKey)
    }

    private func writeItem(key: String, data: Data) throws {
        lock.lock()
        defer { lock.unlock() }
        deleteItem(key: key)
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: key,
            kSecValueData as String: data,
            kSecAttrAccessible as String: kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        ]
        let status = SecItemAdd(query as CFDictionary, nil)
        guard status == errSecSuccess else {
            throw NSError(domain: NSOSStatusErrorDomain, code: Int(status))
        }
    }

    private func readItem(key: String) -> Data? {
        lock.lock()
        defer { lock.unlock() }
        if let current = readItemFromService(service, key: key) {
            return current
        }
        if let legacy = readItemFromService(legacyService, key: key) {
            try? writeItem(key: key, data: legacy)
            return legacy
        }
        return nil
    }

    private func readItemFromService(_ svc: String, key: String) -> Data? {
        lock.lock()
        defer { lock.unlock() }
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: svc,
            kSecAttrAccount as String: key,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne
        ]
        var result: AnyObject?
        let status = SecItemCopyMatching(query as CFDictionary, &result)
        guard status == errSecSuccess else { return nil }
        return result as? Data
    }

    private func deleteItem(key: String) {
        lock.lock()
        defer { lock.unlock() }
        for svc in [service, legacyService] {
            let query: [String: Any] = [
                kSecClass as String: kSecClassGenericPassword,
                kSecAttrService as String: svc,
                kSecAttrAccount as String: key
            ]
            SecItemDelete(query as CFDictionary)
        }
    }
}

/// Shared biometric / device-passcode authentication helper (Face ID, Touch ID, Optic ID, or passcode).
enum BiometricAuthHelper: Sendable {
    static var biometryDisplayName: String {
        let context = LAContext()
        _ = context.canEvaluatePolicy(.deviceOwnerAuthenticationWithBiometrics, error: nil)
        switch context.biometryType {
        case .faceID: return "Face ID"
        case .touchID: return "Touch ID"
        case .opticID: return "Optic ID"
        default: return "Passcode"
        }
    }

    static var biometrySystemImage: String {
        let context = LAContext()
        _ = context.canEvaluatePolicy(.deviceOwnerAuthenticationWithBiometrics, error: nil)
        switch context.biometryType {
        case .faceID: return "faceid"
        case .touchID: return "touchid"
        case .opticID: return "opticid"
        default: return "lock.fill"
        }
    }

    static var canUseBiometricsOrPasscode: Bool {
        let context = LAContext()
        var err: NSError?
        return context.canEvaluatePolicy(.deviceOwnerAuthentication, error: &err)
    }

    static func authenticate(reason: String) async throws -> Bool {
        let context = LAContext()
        var err: NSError?
        guard context.canEvaluatePolicy(.deviceOwnerAuthentication, error: &err) else {
            throw err ?? NSError(
                domain: "com.gframekeep.biometrics",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "Device authentication is not available on this device."]
            )
        }
        return try await context.evaluatePolicy(.deviceOwnerAuthentication, localizedReason: reason)
    }
}
