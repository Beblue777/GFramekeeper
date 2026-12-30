import Combine
import Foundation
import LocalAuthentication

/// Optional local App Lock using a custom passcode and/or system biometrics (Face ID, Touch ID, device passcode).
/// Strictly independent from Trusted Pairing, Live PC Login, and Super User Unlock.
@MainActor
final class AppLockManager: ObservableObject {
    @Published var isEnabled: Bool {
        didSet { UserDefaults.standard.set(isEnabled, forKey: "vhotpot_applock_enabled") }
    }
    @Published var useSystemBiometrics: Bool {
        didSet { UserDefaults.standard.set(useSystemBiometrics, forKey: "vhotpot_applock_biometrics") }
    }
    @Published var isLocked: Bool = false
    @Published var errorMessage: String?
    @Published private(set) var isAuthenticating: Bool = false

    init() {
        let ud = UserDefaults.standard
        let enabled: Bool
        if ud.object(forKey: "vhotpot_applock_enabled") != nil {
            enabled = ud.bool(forKey: "vhotpot_applock_enabled")
        } else {
            enabled = ud.bool(forKey: "gframekeep_applock_enabled") || ud.bool(forKey: "framekeep_applock_enabled")
            if enabled { ud.set(enabled, forKey: "vhotpot_applock_enabled") }
        }
        let bio: Bool
        if let v = ud.object(forKey: "vhotpot_applock_biometrics") as? Bool {
            bio = v
        } else {
            bio = (ud.object(forKey: "gframekeep_applock_biometrics") as? Bool)
                ?? (ud.object(forKey: "framekeep_applock_biometrics") as? Bool)
                ?? true
            ud.set(bio, forKey: "vhotpot_applock_biometrics")
        }
        self.isEnabled = enabled
        self.useSystemBiometrics = bio
        self.isLocked = enabled
    }

    func lockIfEnabled() {
        if isEnabled {
            isLocked = true
        }
    }

    func enable(passcode: String) throws {
        try KeychainStore.shared.saveAppPasscode(passcode)
        isEnabled = true
        isLocked = false
    }

    func disable() {
        KeychainStore.shared.clearAppPasscode()
        isEnabled = false
        isLocked = false
    }

    func unlockWithPasscode(_ candidate: String) -> Bool {
        if KeychainStore.shared.verifyAppPasscode(candidate) {
            isLocked = false
            errorMessage = nil
            return true
        }
        errorMessage = "Incorrect app passcode."
        return false
    }

    func unlockWithSystemAuth() async {
        guard !isAuthenticating, isLocked else { return }
        isAuthenticating = true
        defer { isAuthenticating = false }
        let context = LAContext()
        var err: NSError?
        // deviceOwnerAuthentication supports Face ID, Touch ID, AND iOS device passcode fallback
        guard context.canEvaluatePolicy(.deviceOwnerAuthentication, error: &err) else {
            errorMessage = err?.localizedDescription ?? "System authentication unavailable."
            return
        }
        do {
            let ok = try await context.evaluatePolicy(
                .deviceOwnerAuthentication,
                localizedReason: "Unlock vHotpot"
            )
            if ok {
                isLocked = false
                errorMessage = nil
            }
        } catch {
            let nsErr = error as NSError
            let isCancel = nsErr.domain == LAError.errorDomain && (
                nsErr.code == LAError.userCancel.rawValue
                || nsErr.code == LAError.systemCancel.rawValue
                || nsErr.code == LAError.appCancel.rawValue
                || nsErr.code == LAError.userFallback.rawValue
            )
            if !isCancel {
                errorMessage = error.localizedDescription
            }
        }
    }
}
