import SwiftUI
import UIKit

@main
struct GFramekeepApp: App {
    @StateObject private var appState = AppState()
    @AppStorage("fk_ios_appearance") private var appearanceMode: String = "system"
    @Environment(\.scenePhase) private var scenePhase
    @State private var showPrivacyCurtain: Bool = false

    private var preferredScheme: ColorScheme? {
        switch appearanceMode {
        case "light": return .light
        case "dark": return .dark
        default: return nil
        }
    }

    var body: some Scene {
        WindowGroup {
            ZStack {
                Group {
                    if !appState.isPaired {
                        PairingView()
                    } else if appState.isRestoringSession {
                        ZStack {
                            LiquidGlassAmbientBackground()
                            VStack(spacing: 14) {
                                GFramekeepBrandEmblem(size: 56)
                                Text("GFramekeep")
                                    .font(.title2.weight(.semibold))
                                    .foregroundStyle(GFramekeepTheme.primaryText)
                                ProgressView("Reconnecting to PC…")
                                    .font(.footnote)
                                    .foregroundStyle(GFramekeepTheme.mutedSage)
                            }
                        }
                        .task { await appState.restorePersistedSessionOnLaunch() }
                    } else if !appState.isSignedIn {
                        LoginView()
                    } else {
                        AdaptiveRootView()
                    }
                }
                .environmentObject(appState)

                // Fallback in-window overlays ONLY when no UIWindowScene is attached yet (prevents dual mounts)
                if !TopWindowOverlayController.shared.hasAttachedWindowScene {
                    if appState.lockManager.isLocked {
                        AppLockOverlayView(lockManager: appState.lockManager)
                            .transition(.opacity)
                            .zIndex(50)
                    }

                    if showPrivacyCurtain {
                        PrivacyOverlayView()
                            .transition(.opacity)
                            .zIndex(100)
                    }
                }
            }
            .tint(GFramekeepTheme.accent)
            .preferredColorScheme(preferredScheme)
            .onOpenURL { url in
                // Block deep-link pairing mutations while App Lock is active
                guard !appState.lockManager.isLocked else { return }
                // Support tapping gframekeep://pair?... (and legacy framekeep://pair?...) links directly on iOS/iPadOS
                if let offer = PairingOfferParsed.parse(from: url.absoluteString) {
                    Task {
                        do {
                            try await appState.pairWithOffer(offer)
                        } catch {
                            appState.bannerError = "Pairing failed: \(error.localizedDescription)"
                        }
                    }
                } else {
                    appState.bannerError = "Invalid pairing link. Scan or copy a fresh offer from your PC."
                }
            }
            .onChange(of: scenePhase) { _, phase in
                switch phase {
                case .active:
                    showPrivacyCurtain = false
                    TopWindowOverlayController.shared.setPrivacyVisible(false, preferredScheme: preferredScheme)
                    if !appState.lockManager.isLocked {
                        Task { await appState.resumeSessionOnForeground() }
                    }
                case .inactive:
                    showPrivacyCurtain = true
                    TopWindowOverlayController.shared.setPrivacyVisible(true, preferredScheme: preferredScheme)
                case .background:
                    showPrivacyCurtain = true
                    TopWindowOverlayController.shared.setPrivacyVisible(true, preferredScheme: preferredScheme)
                    appState.lockManager.lockIfEnabled()
                @unknown default:
                    showPrivacyCurtain = true
                    TopWindowOverlayController.shared.setPrivacyVisible(true, preferredScheme: preferredScheme)
                }
            }
            .onChange(of: appState.lockManager.isLocked) { wasLocked, isNowLocked in
                TopWindowOverlayController.shared.setAppLockVisible(isNowLocked, lockManager: appState.lockManager, preferredScheme: preferredScheme)
                if wasLocked && !isNowLocked && scenePhase == .active {
                    Task { await appState.resumeSessionOnForeground() }
                }
            }
            .onChange(of: appearanceMode) { _, _ in
                TopWindowOverlayController.shared.setAppLockVisible(appState.lockManager.isLocked, lockManager: appState.lockManager, preferredScheme: preferredScheme)
                TopWindowOverlayController.shared.setPrivacyVisible(showPrivacyCurtain, preferredScheme: preferredScheme)
            }
            .onAppear {
                TopWindowOverlayController.shared.setAppLockVisible(appState.lockManager.isLocked, lockManager: appState.lockManager, preferredScheme: preferredScheme)
            }
            .onReceive(NotificationCenter.default.publisher(for: UIApplication.willResignActiveNotification)) { _ in
                showPrivacyCurtain = true
                TopWindowOverlayController.shared.setPrivacyVisible(true, preferredScheme: preferredScheme)
            }
            .onReceive(NotificationCenter.default.publisher(for: UIApplication.didBecomeActiveNotification)) { _ in
                showPrivacyCurtain = false
                TopWindowOverlayController.shared.setPrivacyVisible(false, preferredScheme: preferredScheme)
            }
        }
    }
}
