import SwiftUI
import UIKit

/// Hosts PrivacyOverlayView / AppLockOverlayView in a dedicated top-level UIWindow above
/// EVERY `.fullScreenCover` and `.sheet` (video player, image lightbox, share sheet).
@MainActor
final class TopWindowOverlayController {
    static let shared = TopWindowOverlayController()
    private var privacyWindows: [ObjectIdentifier: UIWindow] = [:]
    private var lockWindows: [ObjectIdentifier: UIWindow] = [:]

    private func connectedWindowScenes() -> [UIWindowScene] {
        let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
        let foreground = scenes.filter { $0.activationState == .foregroundActive || $0.activationState == .foregroundInactive }
        return foreground.isEmpty ? scenes : foreground
    }

    var hasAttachedWindowScene: Bool {
        !connectedWindowScenes().isEmpty
    }

    private func styleFor(_ scheme: ColorScheme?) -> UIUserInterfaceStyle {
        switch scheme {
        case .light: return .light
        case .dark: return .dark
        default: return .unspecified
        }
    }

    @discardableResult
    func setPrivacyVisible(_ visible: Bool, preferredScheme: ColorScheme?) -> Bool {
        guard visible else {
            for win in privacyWindows.values {
                win.isHidden = true
            }
            privacyWindows.removeAll()
            return hasAttachedWindowScene
        }
        let scenes = connectedWindowScenes()
        guard !scenes.isEmpty else { return false }
        let liveIds = Set(scenes.map(ObjectIdentifier.init))
        for (id, win) in privacyWindows where !liveIds.contains(id) {
            win.isHidden = true
            privacyWindows.removeValue(forKey: id)
        }
        for scene in scenes {
            let id = ObjectIdentifier(scene)
            if let existing = privacyWindows[id] {
                existing.overrideUserInterfaceStyle = styleFor(preferredScheme)
                existing.isHidden = false
                continue
            }
            let win = UIWindow(windowScene: scene)
            win.windowLevel = .alert + 2
            win.overrideUserInterfaceStyle = styleFor(preferredScheme)
            let hc = UIHostingController(rootView: PrivacyOverlayView())
            hc.view.backgroundColor = .clear
            win.rootViewController = hc
            win.isHidden = false
            privacyWindows[id] = win
        }
        return true
    }

    @discardableResult
    func setAppLockVisible(_ visible: Bool, lockManager: AppLockManager, preferredScheme: ColorScheme?) -> Bool {
        guard visible else {
            for win in lockWindows.values {
                let scene = win.windowScene
                win.isHidden = true
                if let scene, let mainWin = scene.windows.first(where: { $0 !== win && !$0.isHidden && $0.windowLevel == .normal }) {
                    mainWin.makeKey()
                }
            }
            lockWindows.removeAll()
            return hasAttachedWindowScene
        }
        let scenes = connectedWindowScenes()
        guard !scenes.isEmpty else { return false }
        let liveIds = Set(scenes.map(ObjectIdentifier.init))
        for (id, win) in lockWindows where !liveIds.contains(id) {
            win.isHidden = true
            lockWindows.removeValue(forKey: id)
        }
        let rootView = AnyView(
            AppLockOverlayView(lockManager: lockManager)
                .tint(VHotpotTheme.accent)
                .preferredColorScheme(preferredScheme)
        )
        for scene in scenes {
            let id = ObjectIdentifier(scene)
            if let existing = lockWindows[id] {
                existing.overrideUserInterfaceStyle = styleFor(preferredScheme)
                if let hc = existing.rootViewController as? UIHostingController<AnyView> {
                    hc.rootView = rootView
                }
                existing.isHidden = false
                continue
            }
            let win = UIWindow(windowScene: scene)
            win.windowLevel = .alert + 1
            win.overrideUserInterfaceStyle = styleFor(preferredScheme)
            let hc = UIHostingController(rootView: rootView)
            hc.view.backgroundColor = .clear
            win.rootViewController = hc
            win.makeKeyAndVisible()
            lockWindows[id] = win
        }
        return true
    }
}

/// Unconditional privacy curtain shown in the iOS/iPadOS App Switcher and whenever the scene
/// becomes inactive/backgrounded — obscures BOTH the interface AND active video player EVEN
/// when App Lock is disabled!
struct PrivacyOverlayView: View {
    var body: some View {
        ZStack {
            // Calm opaque Apple obsidian backdrop obscures UI & video in App Switcher
            LinearGradient(
                colors: [
                    Color(red: 0.06, green: 0.06, blue: 0.07),
                    Color(red: 0.09, green: 0.09, blue: 0.11),
                    Color(red: 0.05, green: 0.05, blue: 0.06)
                ],
                startPoint: .top,
                endPoint: .bottom
            )
            .ignoresSafeArea()

            VStack(spacing: 14) {
                vHotpotBrandEmblem(size: 68, iconName: "lock.shield.fill", useVaultGradient: true)
                Text("vHotpot")
                    .font(VHotpotTheme.displayTitleFont)
                    .foregroundStyle(.white)
                Text("Private Media Library")
                    .font(.footnote.weight(.medium))
                    .foregroundStyle(.white.opacity(0.60))
            }
            .padding(.horizontal, 36)
            .padding(.vertical, 30)
            .background(
                RoundedRectangle(cornerRadius: 28, style: .continuous)
                    .fill(Color.white.opacity(0.08))
                    .overlay(
                        RoundedRectangle(cornerRadius: 28, style: .continuous)
                            .strokeBorder(Color.white.opacity(0.20), lineWidth: 1)
                    )
            )
            .padding(24)
        }
        .accessibilityLabel("vHotpot privacy screen")
    }
}

struct AppLockOverlayView: View {
    @ObservedObject var lockManager: AppLockManager
    @Environment(\.scenePhase) private var scenePhase
    @State private var passcode = ""
    @State private var didAutoPromptThisActive = false

    var body: some View {
        ZStack {
            LiquidGlassAmbientBackground()
            ScrollView {
                VStack(spacing: 18) {
                    vHotpotBrandEmblem(size: 60, iconName: "lock.shield.fill", useVaultGradient: true)
                    Text("vHotpot Locked")
                        .font(VHotpotTheme.detailTitleFont)
                        .foregroundStyle(VHotpotTheme.primaryText)
                    Text("Enter your app passcode or use \(BiometricAuthHelper.biometryDisplayName) to continue.")
                        .font(.footnote)
                        .foregroundStyle(VHotpotTheme.mutedSage)
                        .multilineTextAlignment(.center)

                    SecureField("App passcode", text: $passcode)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 11)
                        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .strokeBorder(VHotpotTheme.specularRim, lineWidth: 0.9)
                        )
                        .frame(maxWidth: 280)
                        .onSubmit { attemptPasscode() }

                    if let msg = lockManager.errorMessage {
                        Text(msg)
                            .font(.footnote.weight(.medium))
                            .foregroundStyle(VHotpotTheme.danger)
                    }

                    VStack(spacing: 10) {
                        Button {
                            attemptPasscode()
                        } label: {
                            Text("Unlock")
                                .fontWeight(.semibold)
                                .lineLimit(1)
                                .minimumScaleFactor(0.85)
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(VHotpotTheme.accent)
                        .controlSize(.large)

                        if lockManager.useSystemBiometrics {
                            Button {
                                Task { await lockManager.unlockWithSystemAuth() }
                            } label: {
                                Label(BiometricAuthHelper.biometryDisplayName, systemImage: BiometricAuthHelper.biometrySystemImage)
                                    .lineLimit(1)
                                    .minimumScaleFactor(0.85)
                                    .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.bordered)
                            .tint(VHotpotTheme.accent)
                            .controlSize(.large)
                        }
                    }
                    .frame(maxWidth: 280)
                }
                .padding(.horizontal, 20)
                .padding(.vertical, 26)
                .frame(maxWidth: 360)
                .liquidGlassCard(cornerRadius: 26)
                .padding(24)
                .frame(maxWidth: .infinity, minHeight: 360)
            }
            .scrollDismissesKeyboard(.interactively)
        }
        .task {
            if scenePhase == .active && lockManager.isLocked && lockManager.useSystemBiometrics && !didAutoPromptThisActive {
                didAutoPromptThisActive = true
                await lockManager.unlockWithSystemAuth()
            }
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active {
                if lockManager.isLocked && lockManager.useSystemBiometrics && !didAutoPromptThisActive {
                    didAutoPromptThisActive = true
                    Task { await lockManager.unlockWithSystemAuth() }
                }
            } else {
                didAutoPromptThisActive = false
            }
        }
    }

    private func attemptPasscode() {
        if lockManager.unlockWithPasscode(passcode) {
            passcode = ""
        }
    }
}
