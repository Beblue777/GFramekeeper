import Combine
import Foundation
import SwiftUI
import UIKit
import VideoToolbox

enum PCReachabilityState: Equatable {
    case checking
    case online
    case unreachable
}

/// Central companion state separating the 4 security boundaries:
/// 1. Trusted Pairing (Keychain device-only receipt + pinned TLS cert)
/// 2. Live PC Login (device-only Keychain token validated against PC on launch; cleared on PC restart/sign-out/remote disable)
/// 3. Optional App Lock (AppLockManager)
/// 4. Super User Profile Unlock (independent per companion session; resumes after switching iOS apps)
@MainActor
final class AppState: ObservableObject {
    @Published var pairingReceipt: PairingReceipt?
    @Published var sessionToken: String?
    @Published var activeProfile: CompanionProfile = .default
    @Published var sessionEpoch: Int = 1
    @Published var superuserInitialized: Bool = false
    @Published var superuserUnlocked: Bool = false
    @Published var allowInsecureHTTPStreamCompat: Bool = UserDefaults.standard.bool(
        forKey: "vhotpot_allow_insecure_http_stream"
    ) {
        didSet { UserDefaults.standard.set(allowInsecureHTTPStreamCompat, forKey: "vhotpot_allow_insecure_http_stream") }
    }
    @Published var selectedQuality: StreamQuality = .auto
    @Published var selectedCodec: StreamCodecPreference = StreamCodecPreference(
        rawValue: UserDefaults.standard.string(forKey: "vhotpot_stream_codec") ?? "auto"
    ) ?? .auto {
        didSet { UserDefaults.standard.set(selectedCodec.rawValue, forKey: "vhotpot_stream_codec") }
    }

    let supportsHardwareAV1: Bool = VTIsHardwareDecodeSupported(kCMVideoCodecType_AV1)
    let supportsHardwareHEVC: Bool = VTIsHardwareDecodeSupported(kCMVideoCodecType_HEVC)

    var supportedStreamCodecs: [String] {
        var list: [String] = []
        if supportsHardwareAV1 { list.append("av1") }
        if supportsHardwareHEVC { list.append("hevc") }
        list.append("h264")
        return list
    }

    @Published var selectedNav: CompanionNavDestination = .videos
    @Published var videoFilters = CompanionVideoFilters()
    @Published var bannerError: String?
    @Published var loginInfoNotice: String?
    @Published var statusMessage: String?

    @Published var isShowingSuperUserPrompt: Bool = false
    @Published var isRestoringSession: Bool = false
    @Published var isSwitchingProfile: Bool = false
    @Published var pcReachability: PCReachabilityState = .checking
    @Published var hasQuickLoginSaved: Bool = false
    @Published var hasSuperUserQuickUnlockSaved: Bool = false
    @Published var activeJobCount: Int = 0
    @Published var hideMaleCostarGroups: Bool = false

    let lockManager = AppLockManager()
    let bonjour = BonjourDiscovery()
    let syncStore = CompanionSyncStore()

    private(set) var apiClient: vHotpotAPIClient?
    private var didAttemptLaunchRestore: Bool = false
    private var postAuthSyncTask: Task<Void, Never>?
    private var childChangeCancellables = Set<AnyCancellable>()

    init() {
        // Clean up any leftover temporary original-video share files from previous runs
        ShareTempCleaner.cleanupAllTemporaryShareFiles()

        // Forward nested ObservableObject changes synchronously so App Lock, Bonjour, and sync updates redraw root views immediately
        lockManager.objectWillChange
            .sink { [weak self] _ in
                self?.objectWillChange.send()
            }
            .store(in: &childChangeCancellables)
        bonjour.objectWillChange
            .sink { [weak self] _ in
                self?.objectWillChange.send()
            }
            .store(in: &childChangeCancellables)
        syncStore.objectWillChange
            .sink { [weak self] _ in
                self?.objectWillChange.send()
            }
            .store(in: &childChangeCancellables)

        if let receipt = KeychainStore.shared.loadPairingReceipt() {
            self.pairingReceipt = receipt
            self.apiClient = vHotpotAPIClient(receipt: receipt)
            self.hasQuickLoginSaved = KeychainStore.shared.hasQuickLoginPassword()
            self.hasSuperUserQuickUnlockSaved = KeychainStore.shared.hasSuperUserQuickPassword()
            if let savedTok = KeychainStore.shared.loadSessionToken() {
                self.sessionToken = savedTok
                self.isRestoringSession = true
            }
        }
    }

    var isPaired: Bool { pairingReceipt != nil && apiClient != nil }
    var isSignedIn: Bool { isPaired && sessionToken != nil }

    func pairWithOffer(_ offer: PairingOfferParsed) async throws {
        let receipt = try await vHotpotAPIClient.completePairing(
            offer: offer,
            deviceName: UIDevice.current.name,
            deviceModel: UIDevice.current.model
        )
        // Purge prior PC's cached data and Super User key before saving new pairing receipt
        if let prevSk = apiClient?.serverCacheKey {
            await syncStore.clearCacheOnDiskAsync(serverKey: prevSk, profile: .default)
            await syncStore.clearCacheOnDiskAsync(serverKey: prevSk, profile: .superuser)
        }
        CompanionImageCache.shared.purgeAllMemory()
        KeychainStore.shared.deleteSuperUserCacheKey()
        try KeychainStore.shared.savePairingReceipt(receipt)
        KeychainStore.shared.deleteSessionToken()
        KeychainStore.shared.deleteQuickLoginPassword()
        KeychainStore.shared.deleteSuperUserQuickPassword()
        self.pairingReceipt = receipt
        self.apiClient = vHotpotAPIClient(receipt: receipt)
        self.sessionToken = nil
        self.isRestoringSession = false
        self.hasQuickLoginSaved = false
        self.hasSuperUserQuickUnlockSaved = false
        self.activeProfile = .default
        self.sessionEpoch = 1
        self.activeJobCount = 0
        self.hideMaleCostarGroups = false
        self.isShowingSuperUserPrompt = false
        self.bannerError = nil
        self.loginInfoNotice = receipt.username.map { "Paired cleanly. Enter password for \($0) to sign in." }
            ?? "Paired cleanly. Enter your companion username and password to sign in."
    }

    func updateDiscoveredHost(_ pc: DiscoveredPC) {
        guard var r = pairingReceipt else { return }
        guard r.host != pc.host || r.port != pc.port || r.bonjourName != pc.name else { return }
        r.host = pc.host
        r.port = pc.port
        r.bonjourName = pc.name
        try? KeychainStore.shared.savePairingReceipt(r)
        self.pairingReceipt = r
        self.apiClient = vHotpotAPIClient(receipt: r)
    }

    func updateManualHost(host: String, port: Int) {
        guard var r = pairingReceipt else { return }
        let cleanHost = host.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanHost.isEmpty, (1...65534).contains(port) else { return }
        r.host = cleanHost
        r.port = port
        try? KeychainStore.shared.savePairingReceipt(r)
        self.pairingReceipt = r
        self.apiClient = vHotpotAPIClient(receipt: r)
        Task { await probePCReachability() }
    }

    @discardableResult
    func autoHealRouteFromBonjourIfMatched(candidates: [DiscoveredPC]? = nil) -> Bool {
        guard let receipt = pairingReceipt else { return false }
        let pool = candidates ?? bonjour.discovered
        let match = pool.first { pc in
            guard pc.host != receipt.host || pc.port != receipt.port else { return false }
            if let prefix = pc.certSha256Prefix, !prefix.isEmpty {
                return receipt.certSha256.lowercased().hasPrefix(prefix.lowercased())
            }
            return pc.name.caseInsensitiveCompare(receipt.bonjourName) == .orderedSame
        }
        guard let updatedPC = match else { return false }
        updateDiscoveredHost(updatedPC)
        return true
    }

    func probePCReachability() async {
        guard let client = apiClient else {
            pcReachability = .unreachable
            return
        }
        pcReachability = .checking
        let ok = await client.checkHealth()
        if ok {
            pcReachability = .online
            return
        }
        if autoHealRouteFromBonjourIfMatched(), let newClient = apiClient {
            pcReachability = await newClient.checkHealth() ? .online : .unreachable
        } else {
            pcReachability = .unreachable
        }
    }

    private func discoverAndHealViaBonjour(timeoutMs: Int = 2200) async -> Bool {
        bonjour.start()
        try? await Task.sleep(for: .milliseconds(timeoutMs))
        let healed = autoHealRouteFromBonjourIfMatched()
        bonjour.stop()
        return healed
    }

    /// Loads before the library sync so the actress list does not first appear with the wrong filter.
    private func loadCostarPreference(client: vHotpotAPIClient, token: String, profile: CompanionProfile, epoch: Int) async {
        guard let aiRes: AISettingsFullResponse = try? await client.request(
            path: "/api/ai/settings", sessionToken: token, profile: profile, epoch: epoch
        ) else { return }
        guard !Task.isCancelled, sessionToken == token, activeProfile == profile, sessionEpoch == epoch else { return }
        hideMaleCostarGroups = aiRes.settings.hide_male_costar_groups ?? false
    }

    func restorePersistedSessionOnLaunch() async {
        guard !didAttemptLaunchRestore else { return }
        didAttemptLaunchRestore = true
        guard isRestoringSession, let client = apiClient, let tok = sessionToken else {
            isRestoringSession = false
            return
        }
        defer { isRestoringSession = false }

        func applyStatus(_ status: SessionStatusResponse, activeClient: vHotpotAPIClient) async {
            self.activeProfile = CompanionProfile(rawValue: status.profile) ?? .default
            self.sessionEpoch = status.epoch
            self.superuserUnlocked = status.superuser_unlocked
            self.superuserInitialized = status.superuser_initialized
            self.bannerError = nil
            self.loginInfoNotice = nil
            self.pcReachability = .online
            let targetProfile = self.activeProfile
            let targetEpoch = self.sessionEpoch
            await self.loadCostarPreference(client: activeClient, token: tok, profile: targetProfile, epoch: targetEpoch)
            await self.syncStore.hydrateFromDisk(serverKey: activeClient.serverCacheKey, profile: targetProfile)
            if let authErr = await self.syncStore.syncDelta(client: activeClient, token: tok, profile: targetProfile, epoch: targetEpoch) {
                self.handleAPIError(authErr)
                return
            }
        }

        do {
            let status: SessionStatusResponse = try await client.request(
                path: "/api/companion/session",
                method: "GET",
                sessionToken: tok,
                profile: nil,
                epoch: nil
            )
            await applyStatus(status, activeClient: client)
        } catch CompanionAPIError.deviceRevoked {
            handleAPIError(CompanionAPIError.deviceRevoked)
        } catch CompanionAPIError.sessionExpired {
            // Calm notice on cold launch after PC restart or remote disable
            KeychainStore.shared.deleteSessionToken()
            self.sessionToken = nil
            self.activeProfile = .default
            self.superuserUnlocked = false
            self.bannerError = nil
            self.loginInfoNotice = "PC session ended since last visit. Sign in again to continue."
        } catch {
            // Try Bonjour DHCP heal once on launch before falling back to LoginView
            if await discoverAndHealViaBonjour(), let newClient = apiClient {
                do {
                    let status: SessionStatusResponse = try await newClient.request(
                        path: "/api/companion/session",
                        method: "GET",
                        sessionToken: tok,
                        profile: nil,
                        epoch: nil
                    )
                    await applyStatus(status, activeClient: newClient)
                    return
                } catch CompanionAPIError.deviceRevoked {
                    handleAPIError(CompanionAPIError.deviceRevoked)
                    return
                } catch CompanionAPIError.sessionExpired {
                    KeychainStore.shared.deleteSessionToken()
                    self.sessionToken = nil
                    self.activeProfile = .default
                    self.superuserUnlocked = false
                    self.bannerError = nil
                    self.loginInfoNotice = "PC session ended since last visit. Sign in again to continue."
                    return
                } catch {
                    // Fall through to LoginView keeping pairing intact
                }
            }
            self.sessionToken = nil
            self.activeProfile = .default
            self.superuserUnlocked = false
            self.pcReachability = .unreachable
            self.loginInfoNotice = "Could not reach your PC to resume the previous session."
        }
    }

    func login(username: String, password: String, rememberForBiometrics: Bool = false) async throws {
        guard let initialClient = apiClient else { throw CompanionAPIError.notPaired }
        let cleanUser = username.trimmingCharacters(in: .whitespacesAndNewlines)

        let res: LoginResponse
        let activeClient: vHotpotAPIClient
        do {
            res = try await initialClient.login(username: cleanUser, password: password)
            activeClient = initialClient
        } catch {
            // Automatically retry once via Bonjour if the PC's DHCP IP changed on the LAN
            if CompanionAPIError.isTransportError(error),
               await discoverAndHealViaBonjour(),
               let healedClient = apiClient {
                res = try await healedClient.login(username: cleanUser, password: password)
                activeClient = healedClient
            } else {
                throw error
            }
        }

        if var r = pairingReceipt {
            r.username = cleanUser
            try? KeychainStore.shared.savePairingReceipt(r)
            self.pairingReceipt = r
        }
        KeychainStore.shared.saveSessionToken(res.token)
        if rememberForBiometrics {
            try? KeychainStore.shared.saveQuickLoginPassword(password)
            self.hasQuickLoginSaved = true
        }
        self.sessionToken = res.token
        self.activeProfile = CompanionProfile(rawValue: res.profile) ?? .default
        self.sessionEpoch = res.epoch
        self.superuserInitialized = res.superuser_initialized
        self.superuserUnlocked = res.superuser_unlocked
        self.bannerError = nil
        self.loginInfoNotice = nil
        self.pcReachability = .online
        self.videoFilters = CompanionVideoFilters()

        let targetProfile = self.activeProfile
        let targetEpoch = self.sessionEpoch
        let tok = res.token
        postAuthSyncTask?.cancel()
        postAuthSyncTask = Task { [weak self] in
            guard let self else { return }
            await self.loadCostarPreference(client: activeClient, token: tok, profile: targetProfile, epoch: targetEpoch)
            await self.syncStore.hydrateFromDisk(serverKey: activeClient.serverCacheKey, profile: targetProfile)
            guard !Task.isCancelled, self.sessionToken == tok, self.activeProfile == targetProfile, self.sessionEpoch == targetEpoch else { return }
            if let authErr = await self.syncStore.syncDelta(client: activeClient, token: tok, profile: targetProfile, epoch: targetEpoch) {
                guard !Task.isCancelled, self.sessionToken == tok else { return }
                self.handleAPIError(authErr)
                return
            }
        }
    }

    func loginWithBiometrics() async throws {
        guard let user = pairingReceipt?.username, !user.isEmpty,
              KeychainStore.shared.hasQuickLoginPassword() else {
            throw CompanionAPIError.invalidCredentials("No saved \(BiometricAuthHelper.biometryDisplayName) sign-in found.")
        }
        let ok = try await BiometricAuthHelper.authenticate(reason: "Sign in to your vHotpot PC")
        guard ok, let savedPw = KeychainStore.shared.loadQuickLoginPassword() else { return }
        try await login(username: user, password: savedPw, rememberForBiometrics: true)
    }

    func clearQuickLoginPassword() {
        KeychainStore.shared.deleteQuickLoginPassword()
        self.hasQuickLoginSaved = false
    }

    func clearSuperUserQuickUnlock() {
        KeychainStore.shared.deleteSuperUserQuickPassword()
        self.hasSuperUserQuickUnlockSaved = false
    }

    func signOut() async {
        if let client = apiClient, let tok = sessionToken {
            let _: [String: Bool]? = try? await client.request(
                path: "/api/companion/logout",
                method: "POST",
                sessionToken: tok,
                profile: activeProfile,
                epoch: sessionEpoch
            )
        }
        // Retain trusted pairing receipt in Keychain while clearing live session!
        postAuthSyncTask?.cancel()
        postAuthSyncTask = nil
        KeychainStore.shared.deleteSessionToken()
        syncStore.clearInMemorySuperUserState()
        self.sessionToken = nil
        self.isRestoringSession = false
        self.activeProfile = .default
        self.superuserUnlocked = false
        self.sessionEpoch = 1
        self.activeJobCount = 0
        self.hideMaleCostarGroups = false
        self.isShowingSuperUserPrompt = false
        self.bannerError = nil
        self.videoFilters = CompanionVideoFilters()
    }

    func unpairDevice() {
        postAuthSyncTask?.cancel()
        postAuthSyncTask = nil
        let sk = apiClient?.serverCacheKey
        syncStore.clearInMemorySuperUserState()
        if let sk {
            Task {
                await syncStore.clearCacheOnDiskAsync(serverKey: sk, profile: .default)
                await syncStore.clearCacheOnDiskAsync(serverKey: sk, profile: .superuser)
            }
        }
        CompanionImageCache.shared.purgeAllMemory()
        KeychainStore.shared.deleteSessionToken()
        KeychainStore.shared.deleteQuickLoginPassword()
        KeychainStore.shared.deleteSuperUserQuickPassword()
        KeychainStore.shared.deleteSuperUserCacheKey()
        KeychainStore.shared.deletePairingReceipt()
        self.pairingReceipt = nil
        self.apiClient = nil
        self.sessionToken = nil
        self.isRestoringSession = false
        self.hasQuickLoginSaved = false
        self.hasSuperUserQuickUnlockSaved = false
        self.activeProfile = .default
        self.superuserUnlocked = false
        self.sessionEpoch = 1
        self.activeJobCount = 0
        self.hideMaleCostarGroups = false
        self.isShowingSuperUserPrompt = false
        self.bannerError = nil
        self.videoFilters = CompanionVideoFilters()
    }

    /// Called when returning from another iOS app: verifies and seamlessly resumes valid PC session
    /// and its active profile (including Super User)! Auto-discovers updated PC IP via Bonjour on DHCP change.
    func resumeSessionOnForeground() async {
        guard !isRestoringSession, let client = apiClient, let tok = sessionToken else { return }
        do {
            let status: SessionStatusResponse = try await client.request(
                path: "/api/companion/session",
                method: "GET",
                sessionToken: tok,
                profile: nil,
                epoch: nil
            )
            guard self.sessionToken == tok else { return }
            let prevProfile = self.activeProfile
            self.activeProfile = CompanionProfile(rawValue: status.profile) ?? .default
            self.sessionEpoch = status.epoch
            self.superuserUnlocked = status.superuser_unlocked
            self.superuserInitialized = status.superuser_initialized
            if prevProfile == .superuser && self.activeProfile == .default {
                syncStore.clearInMemorySuperUserState()
            }
            self.bannerError = nil
            self.pcReachability = .online
            if let authErr = await self.syncStore.syncDelta(client: client, token: tok, profile: self.activeProfile, epoch: self.sessionEpoch) {
                guard self.sessionToken == tok else { return }
                handleAPIError(authErr)
            }
        } catch CompanionAPIError.deviceRevoked {
            guard self.sessionToken == tok else { return }
            handleAPIError(CompanionAPIError.deviceRevoked)
        } catch CompanionAPIError.sessionExpired {
            guard self.sessionToken == tok else { return }
            handleAPIError(CompanionAPIError.sessionExpired)
        } catch {
            guard self.sessionToken == tok else { return }
            // Attempt automatic Bonjour rediscovery in case the PC's DHCP IP changed on the LAN
            guard await discoverAndHealViaBonjour(timeoutMs: 2500),
                  self.sessionToken == tok,
                  let newClient = apiClient else { return }
            do {
                let status: SessionStatusResponse = try await newClient.request(
                    path: "/api/companion/session",
                    method: "GET",
                    sessionToken: tok,
                    profile: nil,
                    epoch: nil
                )
                guard self.sessionToken == tok else { return }
                let prevProfile = self.activeProfile
                self.activeProfile = CompanionProfile(rawValue: status.profile) ?? .default
                self.sessionEpoch = status.epoch
                self.superuserUnlocked = status.superuser_unlocked
                self.superuserInitialized = status.superuser_initialized
                if prevProfile == .superuser && self.activeProfile == .default {
                    syncStore.clearInMemorySuperUserState()
                }
                self.bannerError = nil
                self.pcReachability = .online
                if let authErr = await self.syncStore.syncDelta(client: newClient, token: tok, profile: self.activeProfile, epoch: self.sessionEpoch) {
                    guard self.sessionToken == tok else { return }
                    handleAPIError(authErr)
                }
            } catch CompanionAPIError.deviceRevoked {
                guard self.sessionToken == tok else { return }
                handleAPIError(CompanionAPIError.deviceRevoked)
            } catch CompanionAPIError.sessionExpired {
                guard self.sessionToken == tok else { return }
                handleAPIError(CompanionAPIError.sessionExpired)
            } catch {
                // Keep existing session state until Wi-Fi route returns
            }
        }
    }

    func switchProfile(to target: CompanionProfile, password: String? = nil, saveForBiometrics: Bool = false) async throws {
        guard let client = apiClient, let tok = sessionToken else { throw CompanionAPIError.sessionExpired }
        isSwitchingProfile = true
        defer { isSwitchingProfile = false }

        var body: [String: Any] = ["profile": target.rawValue]
        if let password { body["password"] = password }
        let data = try JSONSerialization.data(withJSONObject: body)
        struct SwitchResp: Decodable, Sendable {
            let profile: String
            let epoch: Int
            let superuser_initialized: Bool
            let superuser_unlocked: Bool
            let cancelled_jobs: Int?
        }
        let res: SwitchResp = try await client.request(
            path: "/api/profiles/switch",
            method: "POST",
            body: data,
            sessionToken: tok,
            profile: nil,
            epoch: nil
        )
        let prevProfile = self.activeProfile
        let targetProfile = CompanionProfile(rawValue: res.profile) ?? .default
        let targetEpoch = res.epoch
        if prevProfile == .superuser && targetProfile == .default {
            syncStore.clearInMemorySuperUserState()
        }
        // Hydrate target profile BEFORE publishing activeProfile so Default videos never flash under Super User.
        await self.syncStore.hydrateFromDisk(serverKey: client.serverCacheKey, profile: targetProfile)
        guard self.sessionToken == tok else { return }
        self.activeProfile = targetProfile
        self.sessionEpoch = targetEpoch
        self.superuserInitialized = res.superuser_initialized
        self.superuserUnlocked = res.superuser_unlocked
        self.bannerError = nil
        self.videoFilters = CompanionVideoFilters()
        if target == .superuser, saveForBiometrics, let password, !password.isEmpty {
            try? KeychainStore.shared.saveSuperUserQuickPassword(password)
            self.hasSuperUserQuickUnlockSaved = true
        }
        postAuthSyncTask?.cancel()
        postAuthSyncTask = Task { [weak self] in
            guard let self, !Task.isCancelled, self.sessionToken == tok, self.activeProfile == targetProfile, self.sessionEpoch == targetEpoch else { return }
            await self.loadCostarPreference(client: client, token: tok, profile: targetProfile, epoch: targetEpoch)
            if let authErr = await self.syncStore.syncDelta(client: client, token: tok, profile: targetProfile, epoch: targetEpoch) {
                guard !Task.isCancelled, self.sessionToken == tok else { return }
                self.handleAPIError(authErr)
                return
            }
        }
    }

    func unlockSuperUserWithBiometrics() async throws {
        guard KeychainStore.shared.hasSuperUserQuickPassword() else {
            throw CompanionAPIError.invalidCredentials("No saved \(BiometricAuthHelper.biometryDisplayName) Super User unlock found.")
        }
        let ok = try await BiometricAuthHelper.authenticate(reason: "Unlock Super User vault")
        guard ok, let savedPw = KeychainStore.shared.loadSuperUserQuickPassword() else { return }
        try await switchProfile(to: .superuser, password: savedPw, saveForBiometrics: true)
    }

    func applyCollection(_ collection: CollectionDTO) {
        self.videoFilters = CompanionVideoFilters.from(raw: collection.filters)
        self.selectedNav = .videos
    }

    func handleAPIError(_ error: Error) {
        if error is CancellationError { return }
        let nsErr = error as NSError
        if nsErr.domain == NSURLErrorDomain && nsErr.code == NSURLErrorCancelled { return }
        if let apiErr = error as? CompanionAPIError {
            switch apiErr {
            case .deviceRevoked:
                unpairDevice()
                bannerError = apiErr.localizedDescription
            case .sessionExpired:
                postAuthSyncTask?.cancel()
                postAuthSyncTask = nil
                KeychainStore.shared.deleteSessionToken()
                syncStore.clearInMemorySuperUserState()
                sessionToken = nil
                isRestoringSession = false
                activeProfile = .default
                superuserUnlocked = false
                sessionEpoch = 1
                activeJobCount = 0
                hideMaleCostarGroups = false
                isShowingSuperUserPrompt = false
                videoFilters = CompanionVideoFilters()
                bannerError = apiErr.localizedDescription
            case .staleProfileEpoch:
                return
            default:
                bannerError = apiErr.localizedDescription
            }
        } else {
            bannerError = CompanionAPIError.friendlyMessage(for: error)
        }
    }
}
