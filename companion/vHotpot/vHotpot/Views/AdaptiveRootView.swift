import SwiftUI

/// Adaptive universal navigation for recent iPhones, folded/unfolded iPhone Duo multitasking widths,
/// wide landscape phones, and iPad Split View / Stage Manager size classes.
///
/// - Folded / Compact width (<640pt or compact horizontalSizeClass): Dedicated **Menu** button
///   opening a full, scrollable navigation drawer.
/// - Unfolded iPhone Duo (640..960pt) & iPad Split View: Persistent frosted sidebar with
///   `NavigationSplitView` tuned for generous catalogue grid columns.
struct AdaptiveRootView: View {
    @EnvironmentObject private var appState: AppState
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Environment(\.scenePhase) private var scenePhase
    @State private var showCompactMenu = false
    @State private var pendingSuperUserAfterMenu = false

    var body: some View {
        GeometryReader { geo in
            let useCompactLayout = (horizontalSizeClass == .compact) || (geo.size.width < 640)
            Group {
                if useCompactLayout {
                    compactLayout
                } else {
                    wideSplitLayout(availableWidth: geo.size.width)
                }
            }
            .sheet(isPresented: $appState.isShowingSuperUserPrompt) {
                SuperUserUnlockSheet()
            }
            .safeAreaInset(edge: .top, spacing: 0) {
                if let err = appState.bannerError, !err.isEmpty {
                    HStack(spacing: 10) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(VHotpotTheme.danger)
                        Text(err)
                            .font(.caption.weight(.medium))
                            .foregroundStyle(VHotpotTheme.primaryText)
                            .lineLimit(3)
                        Spacer(minLength: 4)
                        Button {
                            appState.bannerError = nil
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(VHotpotTheme.mutedSage)
                        }
                        .accessibilityLabel("Dismiss error")
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(.ultraThinMaterial)
                    .overlay(alignment: .bottom) {
                        Divider()
                    }
                }
            }
            .task(id: "\(appState.activeProfile.rawValue):\(appState.sessionEpoch):\(appState.isSignedIn):\(scenePhase == .active):\(appState.lockManager.isLocked)") {
                await pollActiveJobs()
            }
        }
    }

    private var compactLayout: some View {
        NavigationStack {
            destinationContent(appState.selectedNav)
                .id("\(appState.activeProfile.rawValue):\(appState.sessionEpoch):\(appState.selectedNav.rawValue)")
                .toolbar {
                    ToolbarItem(placement: .topBarLeading) {
                        Button {
                            showCompactMenu = true
                        } label: {
                            Label("Menu", systemImage: "line.3.horizontal")
                                .fontWeight(.medium)
                        }
                        .accessibilityIdentifier("compact_menu_button")
                    }
                    ToolbarItem(placement: .topBarTrailing) {
                        profileChipButton
                    }
                }
                .sheet(
                    isPresented: $showCompactMenu,
                    onDismiss: {
                        // Present SuperUserUnlockSheet ONLY after Menu finishes dismissing —
                        // SwiftUI suppresses stacked sheets presented from the same hierarchy.
                        if pendingSuperUserAfterMenu {
                            pendingSuperUserAfterMenu = false
                            appState.isShowingSuperUserPrompt = true
                        }
                    }
                ) {
                    NavigationStack {
                        ScrollView {
                            VStack(alignment: .leading, spacing: 10) {
                                HStack(spacing: 10) {
                                    vHotpotBrandEmblem(size: 36)
                                    Text("vHotpot")
                                        .font(VHotpotTheme.sectionTitleFont)
                                        .foregroundStyle(VHotpotTheme.primaryText)
                                    Spacer()
                                }
                                .padding(.bottom, 4)
                                profileSectionCard(fromCompactMenu: true)
                                VStack(spacing: 0) {
                                    ForEach(Array(CompanionNavDestination.allCases.enumerated()), id: \.element.id) { idx, item in
                                        Button {
                                            appState.selectedNav = item
                                            showCompactMenu = false
                                        } label: {
                                            HStack(spacing: 12) {
                                                Image(systemName: item.systemImage)
                                                    .frame(width: 24)
                                                    .foregroundStyle(appState.selectedNav == item ? VHotpotTheme.accent : VHotpotTheme.mutedSage)
                                                Text(item.rawValue)
                                                    .fontWeight(appState.selectedNav == item ? .semibold : .regular)
                                                    .foregroundStyle(VHotpotTheme.primaryText)
                                                Spacer()
                                                if item == .jobs && appState.activeJobCount > 0 {
                                                    Text("\(appState.activeJobCount)")
                                                        .font(.caption2.weight(.semibold).monospacedDigit())
                                                        .padding(.horizontal, 8)
                                                        .padding(.vertical, 2)
                                                        .background(VHotpotTheme.accent)
                                                        .foregroundStyle(.white)
                                                        .clipShape(Capsule())
                                                }
                                                if appState.selectedNav == item {
                                                    Image(systemName: "checkmark")
                                                        .font(.footnote.weight(.semibold))
                                                        .foregroundStyle(VHotpotTheme.accent)
                                                }
                                            }
                                            .padding(.horizontal, 14)
                                            .padding(.vertical, 13)
                                            .contentShape(Rectangle())
                                        }
                                        .buttonStyle(.plain)
                                        if idx < CompanionNavDestination.allCases.count - 1 {
                                            Divider().padding(.leading, 50)
                                        }
                                    }
                                }
                                .background(VHotpotTheme.cardSurface, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                                        .strokeBorder(VHotpotTheme.outerStroke, lineWidth: 0.5)
                                )
                            }
                            .padding(16)
                        }
                        .background(LiquidGlassAmbientBackground())
                        .navigationTitle("Menu")
                        .navigationBarTitleDisplayMode(.inline)
                        .toolbar {
                            ToolbarItem(placement: .cancellationAction) {
                                Button("Done") { showCompactMenu = false }
                            }
                        }
                    }
                }
        }
    }

    private func wideSplitLayout(availableWidth: CGFloat) -> some View {
        NavigationSplitView {
            List {
                Section {
                    profileSectionCard(fromCompactMenu: false)
                        .listRowInsets(EdgeInsets())
                        .listRowBackground(Color.clear)
                }
                Section("Library") {
                    ForEach(CompanionNavDestination.allCases) { item in
                        Button {
                            appState.selectedNav = item
                        } label: {
                            Label(item.rawValue, systemImage: item.systemImage)
                                .foregroundStyle(appState.selectedNav == item ? VHotpotTheme.accent : VHotpotTheme.primaryText)
                                .fontWeight(appState.selectedNav == item ? .semibold : .regular)
                                .badge(item == .jobs && appState.activeJobCount > 0 ? appState.activeJobCount : 0)
                        }
                        .listRowBackground(
                            appState.selectedNav == item
                                ? RoundedRectangle(cornerRadius: 10, style: .continuous).fill(VHotpotTheme.accent.opacity(0.12))
                                : RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Color.clear)
                        )
                    }
                }
            }
            .scrollContentBackground(.hidden)
            .background(LiquidGlassAmbientBackground())
            .navigationTitle("vHotpot")
            .navigationSplitViewColumnWidth(min: 215, ideal: availableWidth >= 960 ? 265 : 230, max: 290)
        } detail: {
            NavigationStack {
                destinationContent(appState.selectedNav)
                    .id("\(appState.activeProfile.rawValue):\(appState.sessionEpoch):\(appState.selectedNav.rawValue)")
            }
        }
        .navigationSplitViewStyle(.balanced)
    }

    private func pollActiveJobs() async {
        guard appState.isSignedIn else {
            if appState.activeJobCount != 0 {
                appState.activeJobCount = 0
            }
            return
        }
        guard scenePhase == .active && !appState.lockManager.isLocked else {
            return
        }
        while !Task.isCancelled {
            if let client = appState.apiClient, let tok = appState.sessionToken {
                do {
                    let res: JobsResponse = try await client.request(
                        path: "/api/jobs",
                        sessionToken: tok,
                        profile: appState.activeProfile,
                        epoch: appState.sessionEpoch
                    )
                    let newCount = res.jobs.filter { $0.status == "running" || $0.status == "queued" }.count
                    if appState.activeJobCount != newCount {
                        appState.activeJobCount = newCount
                    }
                    try? await Task.sleep(for: .seconds(newCount > 0 ? 3 : 10))
                    continue
                } catch CompanionAPIError.deviceRevoked {
                    appState.handleAPIError(CompanionAPIError.deviceRevoked)
                    return
                } catch CompanionAPIError.sessionExpired {
                    appState.handleAPIError(CompanionAPIError.sessionExpired)
                    return
                } catch {
                    // Transient LAN hiccup; retry on next poll tick
                }
            }
            try? await Task.sleep(for: .seconds(appState.activeJobCount > 0 ? 3 : 10))
        }
    }

    private func switchToDefaultSafely(closeMenu: Bool) {
        if closeMenu {
            showCompactMenu = false
        }
        Task {
            do {
                try await appState.switchProfile(to: .default)
            } catch {
                appState.handleAPIError(error)
            }
        }
    }

    private var profileChipButton: some View {
        let isVault = (appState.activeProfile == .superuser)
        return Button {
            if isVault {
                switchToDefaultSafely(closeMenu: false)
            } else {
                appState.isShowingSuperUserPrompt = true
            }
        } label: {
            HStack(spacing: 5) {
                if appState.isSwitchingProfile {
                    ProgressView()
                        .controlSize(.mini)
                        .tint(isVault ? .white : VHotpotTheme.accent)
                } else {
                    Image(systemName: isVault ? "shield.fill" : "person.crop.circle")
                }
                Text(isVault ? "Vault" : appState.activeProfile.displayName)
                    .lineLimit(1)
                    .minimumScaleFactor(0.85)
            }
            .font(.caption.weight(.semibold))
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .foregroundStyle(isVault ? .white : VHotpotTheme.primaryText)
            .background {
                if isVault {
                    Capsule().fill(VHotpotTheme.vaultGradient)
                } else {
                    Capsule().fill(.ultraThinMaterial)
                }
            }
            .overlay(Capsule().strokeBorder(VHotpotTheme.outerStroke, lineWidth: 0.6))
        }
        .accessibilityLabel(isVault ? "Super User Vault" : "Default Profile")
        .disabled(appState.isSwitchingProfile)
    }

    private func profileSectionCard(fromCompactMenu: Bool) -> some View {
        let isVault = (appState.activeProfile == .superuser)
        return HStack(spacing: 12) {
            ZStack {
                Circle()
                    .fill(isVault ? Color.white.opacity(0.16) : VHotpotTheme.accent.opacity(0.12))
                    .frame(width: 38, height: 38)
                Image(systemName: isVault ? "shield.fill" : "person.2.fill")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(isVault ? .white : VHotpotTheme.accent)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(appState.activeProfile.displayName)
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(isVault ? .white : VHotpotTheme.primaryText)
                Text(isVault ? "Encrypted Vault" : "Local Library")
                    .font(.caption)
                    .foregroundStyle(isVault ? .white.opacity(0.72) : VHotpotTheme.mutedSage)
            }
            Spacer()
            if appState.isSwitchingProfile {
                ProgressView()
                    .tint(isVault ? .white : VHotpotTheme.accent)
            } else if isVault {
                Button("Lock") {
                    switchToDefaultSafely(closeMenu: fromCompactMenu)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
                .tint(.white)
                .font(.caption.weight(.semibold))
                .buttonBorderShape(.capsule)
            } else {
                Button("Switch") {
                    if fromCompactMenu {
                        pendingSuperUserAfterMenu = true
                        showCompactMenu = false
                    } else {
                        appState.isShowingSuperUserPrompt = true
                    }
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
                .tint(VHotpotTheme.accent)
                .font(.caption.weight(.semibold))
                .buttonBorderShape(.capsule)
            }
        }
        .padding(14)
        .background {
            if isVault {
                RoundedRectangle(cornerRadius: 16, style: .continuous).fill(VHotpotTheme.vaultGradient)
            } else {
                RoundedRectangle(cornerRadius: 16, style: .continuous).fill(VHotpotTheme.cardSurface)
            }
        }
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(isVault ? Color.white.opacity(0.14) : VHotpotTheme.outerStroke, lineWidth: 0.6)
        )
    }

    @ViewBuilder
    private func destinationContent(_ nav: CompanionNavDestination) -> some View {
        switch nav {
        case .videos:
            CompanionVideosView()
        case .actresses:
            CompanionActressesView()
        case .folders:
            CompanionFoldersView()
        case .collections:
            CompanionCollectionsView()
        case .duplicates:
            CompanionDuplicatesView()
        case .aiSettings:
            CompanionAISettingsView()
        case .jobs:
            CompanionJobsView()
        case .security:
            CompanionSecuritySettingsView()
        }
    }
}
