import AVFoundation
import AVKit
import Combine
import SwiftUI
import UIKit

/// Built-in HLS (AV1 / HEVC / H.264 fMP4 & TS) + Direct Play streaming player with external handoff.
///
/// Guarantees:
/// - Uses `LocalPinnedHLSProxy` (streaming chunked 127.0.0.1 -> HTTPS pinned URLSession) so `AVPlayer`
///   plays pinned self-signed PC streams and native Direct Play MP4s without disabling TLS validation.
/// - Negotiates AV1 automatically on A17 Pro / A18+ / M3+ via `VTIsHardwareDecodeSupported`, with seamless
///   HEVC / H.264 fallback on older iPhones/iPads.
/// - Loads exactly once on open (no dual `.onChange` race) and preserves playback position across
///   quality and codec switches.
/// - Revokes superseded / closed stream tokens automatically (skipped on external player handoff).
/// - Obscures player output immediately when app enters background/app switcher.
struct VideoPlayerSheetView: View {
    @EnvironmentObject private var appState: AppState
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.verticalSizeClass) private var verticalSizeClass

    let video: VideoDTO
    @State private var showStreamControls = true
    @State private var quality: StreamQuality = .auto
    @State private var codecPref: StreamCodecPreference = .auto
    @State private var initializedPrefs = false
    @State private var streamInfo: StreamURLResponse?
    @State private var usingDirectPlay = false
    @State private var didHandoffExternally = false
    @State private var activeStreamToken: String?
    @State private var player: AVPlayer?
    @State private var hlsProxy: LocalPinnedHLSProxy?
    @State private var itemStatusCancellable: AnyCancellable?
    @State private var failPlaybackCancellable: AnyCancellable?
    @State private var loading = true
    @State private var errorMessage: String?
    @State private var copiedFeedback = false
    @State private var loadTask: Task<Void, Never>?
    @State private var savedResumeSec: Double = 0
    // The library this video was opened from. Video IDs repeat across profiles.
    @State private var playbackProfile: CompanionProfile?
    @State private var playbackEpoch = 0
    @State private var resumeApplied = false
    @State private var didSeekResume = false
    @State private var playbackGeneration = 0
    @State private var progressTask: Task<Void, Never>?

    private var availableCodecChoices: [StreamCodecPreference] {
        StreamCodecPreference.allCases.filter { pref in
            switch pref {
            case .av1: return appState.supportsHardwareAV1
            case .hevc: return appState.supportsHardwareHEVC
            case .auto, .h264: return true
            }
        }
    }

    private var streamBadgeLabel: String {
        guard let info = streamInfo else { return "Preparing…" }
        let mode: String
        if usingDirectPlay {
            mode = "Direct Play"
        } else {
            let c = (info.codec ?? "h264").uppercased()
            let cont = (info.container ?? "ts").uppercased()
            mode = "\(c) \(cont)"
        }
        let sec = info.encrypted ? "HTTPS" : "HTTP Compat"
        return "\(mode) · \(sec)"
    }

    var body: some View {
        NavigationStack {
            ZStack {
                Color.black.ignoresSafeArea()
                VStack(spacing: 0) {
                    if let player {
                        VideoPlayer(player: player)
                            .ignoresSafeArea(edges: .horizontal)
                    } else if loading {
                        ProgressView("Preparing stream…")
                            .tint(.white)
                            .foregroundStyle(.white)
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                    } else if let err = errorMessage {
                        VStack(spacing: 12) {
                            Image(systemName: "exclamationmark.triangle")
                                .font(.largeTitle)
                                .foregroundStyle(.yellow)
                            Text(err)
                                .foregroundStyle(.white)
                                .multilineTextAlignment(.center)
                            HStack(spacing: 8) {
                                Button("Retry") { scheduleLoad(preservePosition: false) }
                                    .buttonStyle(.borderedProminent)
                                    .buttonBorderShape(.capsule)
                                    .controlSize(.small)
                                    .lineLimit(1)
                                if let info = streamInfo {
                                    Button("VLC") { openExternal(info.handoff.vlc_url) }
                                        .buttonStyle(.bordered)
                                        .buttonBorderShape(.capsule)
                                        .controlSize(.small)
                                        .lineLimit(1)
                                        .tint(.white)
                                    Button("Infuse") { openExternal(info.handoff.infuse_url) }
                                        .buttonStyle(.bordered)
                                        .buttonBorderShape(.capsule)
                                        .controlSize(.small)
                                        .lineLimit(1)
                                        .tint(.white)
                                }
                            }
                        }
                        .padding()
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    }

                    // Quality, Codec & External Player Handoff Bar (collapsible in landscape)
                    if showStreamControls {
                        VStack(spacing: 10) {
                            HStack(spacing: 8) {
                                Text("Quality")
                                    .foregroundStyle(.white.opacity(0.8))
                                    .font(.footnote)
                                Picker("Quality", selection: $quality) {
                                    ForEach(StreamQuality.allCases) { q in
                                        Text(q.label).tag(q)
                                    }
                                }
                                .pickerStyle(.segmented)
                                .onChange(of: quality) { _, newQ in
                                    guard initializedPrefs else { return }
                                    appState.selectedQuality = newQ
                                    scheduleLoad(preservePosition: true)
                                }
                            }

                            if availableCodecChoices.count > 1 {
                                HStack(spacing: 8) {
                                    Text("Codec")
                                        .foregroundStyle(.white.opacity(0.8))
                                        .font(.footnote)
                                    Picker("Codec", selection: $codecPref) {
                                        ForEach(availableCodecChoices) { c in
                                            Text(c.label).tag(c)
                                        }
                                    }
                                    .pickerStyle(.segmented)
                                    .onChange(of: codecPref) { _, newC in
                                        guard initializedPrefs else { return }
                                        appState.selectedCodec = newC
                                        scheduleLoad(preservePosition: true)
                                    }
                                }
                            }

                            if let info = streamInfo {
                                VStack(spacing: 6) {
                                    ScrollView(.horizontal, showsIndicators: false) {
                                        HStack(spacing: 8) {
                                            Text(streamBadgeLabel)
                                                .font(VHotpotTheme.badgeFont)
                                                .lineLimit(1)
                                                .minimumScaleFactor(0.85)
                                                .padding(.horizontal, 8)
                                                .padding(.vertical, 4)
                                                .background(.white.opacity(0.15))
                                                .clipShape(Capsule())
                                                .foregroundStyle(.white)

                                            Button("VLC") {
                                                openExternal(info.handoff.vlc_url)
                                            }
                                            .buttonStyle(.bordered)
                                            .buttonBorderShape(.capsule)
                                            .controlSize(.small)
                                            .lineLimit(1)
                                            .tint(.white)
                                            .font(.caption)

                                            Button("Infuse") {
                                                openExternal(info.handoff.infuse_url)
                                            }
                                            .buttonStyle(.bordered)
                                            .buttonBorderShape(.capsule)
                                            .controlSize(.small)
                                            .lineLimit(1)
                                            .tint(.white)
                                            .font(.caption)

                                            Button(copiedFeedback ? "Copied ✓" : "Copy URL") {
                                                UIPasteboard.general.string = info.handoff.external_url
                                                copiedFeedback = true
                                                Task { @MainActor in
                                                    try? await Task.sleep(for: .seconds(2))
                                                    copiedFeedback = false
                                                }
                                            }
                                            .buttonStyle(.bordered)
                                            .buttonBorderShape(.capsule)
                                            .controlSize(.small)
                                            .lineLimit(1)
                                            .tint(.white)
                                            .font(.caption)
                                        }
                                    }
                                    if info.encrypted {
                                        Text("Tip: VLC / Infuse cannot use vHotpot's pinned TLS cert. If they refuse self-signed HTTPS, enable HTTP stream compatibility in PC Companion settings.")
                                            .font(.caption2)
                                            .foregroundStyle(.white.opacity(0.55))
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                    }
                                }
                            }
                        }
                        .padding(14)
                        .background(.ultraThinMaterial)
                        .overlay(alignment: .top) {
                            Rectangle()
                                .fill(
                                    LinearGradient(
                                        colors: [.white.opacity(0.28), .white.opacity(0.08)],
                                        startPoint: .leading,
                                        endPoint: .trailing
                                    )
                                )
                                .frame(height: 0.75)
                        }
                        .environment(\.colorScheme, .dark)
                    }
                }

                // Obscure video player immediately in app switcher even if App Lock is disabled
                if scenePhase != .active {
                    PrivacyOverlayView()
                }
            }
            .navigationTitle(video.title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbarBackground(.ultraThinMaterial, for: .navigationBar)
            .toolbarColorScheme(.dark, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Done") {
                        player?.pause()
                        let snapshot = player?.currentTime().seconds
                        Task { await savePlaybackProgress(position: snapshot) }
                        dismiss()
                    }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        withAnimation(.easeInOut(duration: 0.2)) {
                            showStreamControls.toggle()
                        }
                    } label: {
                        Label(showStreamControls ? "Hide Controls" : "Stream Controls", systemImage: "slider.horizontal.3")
                    }
                }
            }
        }
        .onAppear {
            if verticalSizeClass == .compact {
                showStreamControls = false
            }
        }
        .onChange(of: verticalSizeClass) { _, next in
            if next == .compact {
                showStreamControls = false
            }
        }
        .task {
            if !initializedPrefs {
                quality = appState.selectedQuality
                codecPref = availableCodecChoices.contains(appState.selectedCodec) ? appState.selectedCodec : .auto
                // Flip guard on next main-actor runloop turn after initial @State updates settle
                await Task.yield()
                initializedPrefs = true
            }
            await loadSavedPlaybackPosition()
            scheduleLoad(preservePosition: false)
            startProgressSaver()
        }
        .onChange(of: scenePhase) { _, phase in
            if phase != .active {
                player?.pause()
                let snapshot = player?.currentTime().seconds
                Task { await savePlaybackProgress(position: snapshot) }
            } else if !appState.lockManager.isLocked, let proxy = hlsProxy, proxy.isListenerDead, activeStreamToken != nil {
                scheduleLoad(preservePosition: true)
            }
        }
        .onChange(of: appState.lockManager.isLocked) { wasLocked, isNowLocked in
            if isNowLocked {
                player?.pause()
            } else if wasLocked && scenePhase == .active, let proxy = hlsProxy, proxy.isListenerDead, activeStreamToken != nil {
                scheduleLoad(preservePosition: true)
            }
        }
        .onDisappear {
            loadTask?.cancel()
            loadTask = nil
            progressTask?.cancel()
            progressTask = nil
            let snapshot = player?.currentTime().seconds
            Task { await savePlaybackProgress(position: snapshot) }
            teardownPlayer()
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
            if !didHandoffExternally, let oldTok = activeStreamToken {
                activeStreamToken = nil
                revokeTokenAsync(oldTok)
            }
        }
    }

    private func scheduleLoad(preservePosition: Bool, forceHLSFallback: Bool = false) {
        loadTask?.cancel()
        loadTask = Task {
            await loadStream(preservePosition: preservePosition, forceHLSFallback: forceHLSFallback)
        }
    }

    private func teardownPlayer() {
        itemStatusCancellable?.cancel()
        itemStatusCancellable = nil
        failPlaybackCancellable?.cancel()
        failPlaybackCancellable = nil
        player?.pause()
        player = nil
        hlsProxy?.stop()
        hlsProxy = nil
    }

    private func revokeTokenAsync(_ token: String) {
        guard let client = appState.apiClient, let sessTok = appState.sessionToken else { return }
        let prof = appState.activeProfile
        let ep = appState.sessionEpoch
        Task.detached(priority: .utility) {
            let _: IgnoredJSONResponse? = try? await client.request(
                path: "/api/stream/\(token)/revoke",
                method: "POST",
                sessionToken: sessTok,
                profile: prof,
                epoch: ep
            )
        }
    }

    private func loadStream(preservePosition: Bool, forceHLSFallback: Bool = false) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }

        let resumeSec: Double
        if preservePosition, let cur = player?.currentTime().seconds, cur.isFinite, cur > 1.0 {
            resumeSec = cur
        } else if savedResumeSec >= 5.0 {
            resumeSec = savedResumeSec
        } else {
            resumeSec = 0
        }

        if let prevTok = activeStreamToken {
            activeStreamToken = nil
            revokeTokenAsync(prevTok)
        }

        resumeApplied = (resumeSec < 5.0)
        loading = true
        errorMessage = nil
        teardownPlayer()
        playbackGeneration += 1
        let generation = playbackGeneration
        didHandoffExternally = false

        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .moviePlayback)
        try? AVAudioSession.sharedInstance().setActive(true)

        do {
            let payload: [String: Any] = [
                "quality": quality.rawValue,
                "use_insecure_http": appState.allowInsecureHTTPStreamCompat,
                "codec": codecPref.rawValue,
                "supported_codecs": appState.supportedStreamCodecs,
                "container": "fmp4",
                "for_share": false,
                "force_hls": forceHLSFallback
            ]
            let body = try JSONSerialization.data(withJSONObject: payload)
            let resp: StreamURLResponse = try await client.request(
                path: "/api/videos/\(video.id)/stream-url",
                method: "POST",
                body: body,
                sessionToken: tok,
                profile: appState.activeProfile,
                epoch: appState.sessionEpoch
            )
            guard generation == playbackGeneration else {
                revokeTokenAsync(resp.stream_token)
                return
            }
            self.streamInfo = resp
            self.activeStreamToken = resp.stream_token

            // Auto is the default quality. Direct-play compatible MP4/M4V/MOV should
            // start immediately; 720p/1080p stay on HLS so the PC can transcode.
            let tryDirect = (quality == .auto || quality == .native) && !forceHLSFallback && resp.direct_play_url != nil
            self.usingDirectPlay = tryDirect
            let targetURLString = (tryDirect ? resp.direct_play_url : nil) ?? resp.master_m3u8_url

            guard let upstreamURL = URL(string: targetURLString),
                  let comps = URLComponents(url: upstreamURL, resolvingAgainstBaseURL: false) else {
                throw CompanionAPIError.invalidURL
            }

            let proxy: LocalPinnedHLSProxy?
            let playURL: URL
            if resp.encrypted {
                var baseComps = URLComponents()
                baseComps.scheme = comps.scheme
                baseComps.host = comps.host
                baseComps.port = comps.port
                guard let upstreamBase = URL(string: client.baseURL) ?? baseComps.url else {
                    throw CompanionAPIError.invalidURL
                }

                let newProxy = LocalPinnedHLSProxy(client: client)
                do {
                    let localPort = try await newProxy.start(upstreamBaseHTTPS: upstreamBase)
                    if Task.isCancelled || generation != playbackGeneration {
                        newProxy.stop()
                        return
                    }
                    self.hlsProxy = newProxy
                    proxy = newProxy
                    let localPath = comps.path.isEmpty ? "/api/stream/\(resp.stream_token)/master.m3u8" : comps.path
                    var local = "http://127.0.0.1:\(localPort)\(localPath)"
                    if let query = comps.query, !query.isEmpty {
                        local += "?\(query)"
                    }
                    guard let rewritten = URL(string: local) else {
                        throw CompanionAPIError.invalidURL
                    }
                    playURL = rewritten
                } catch {
                    newProxy.stop()
                    throw error
                }
            } else {
                proxy = nil
                playURL = upstreamURL
            }
            _ = proxy

            guard generation == playbackGeneration, !Task.isCancelled else { return }

            let asset = AVURLAsset(url: playURL, options: [AVURLAssetPreferPreciseDurationAndTimingKey: false])
            let item = AVPlayerItem(asset: asset)
            let avPlayer = AVPlayer(playerItem: item)
            avPlayer.automaticallyWaitsToMinimizeStalling = true

            didSeekResume = false
            itemStatusCancellable = item.publisher(for: \.status)
                .receive(on: DispatchQueue.main)
                .sink { st in
                    Task { @MainActor in
                        guard generation == self.playbackGeneration else { return }
                        if st == .readyToPlay && resumeSec > 1.0 && !self.didSeekResume {
                            self.didSeekResume = true
                            let target = CMTime(seconds: resumeSec, preferredTimescale: 600)
                            avPlayer.seek(to: target, toleranceBefore: .zero, toleranceAfter: CMTime(seconds: 2, preferredTimescale: 600)) { _ in
                                Task { @MainActor in
                                    guard generation == self.playbackGeneration else { return }
                                    self.resumeApplied = true
                                }
                            }
                        } else if st == .readyToPlay {
                            self.resumeApplied = true
                        } else if st == .failed {
                            if tryDirect && !forceHLSFallback {
                                // Automatic fallback from Direct Play to HLS if container/codec fails on device
                                self.scheduleLoad(preservePosition: true, forceHLSFallback: true)
                                return
                            }
                            let msg = Self.playbackFailureMessage(
                                item: item,
                                directPlay: tryDirect
                            )
                            self.teardownPlayer()
                            self.errorMessage = msg
                        }
                    }
                }
            failPlaybackCancellable = NotificationCenter.default.publisher(for: .AVPlayerItemFailedToPlayToEndTime, object: item)
                .receive(on: DispatchQueue.main)
                .sink { note in
                    let errMsg = (note.userInfo?[AVPlayerItemFailedToPlayToEndTimeErrorKey] as? NSError)?.localizedDescription
                    Task { @MainActor in
                        guard generation == self.playbackGeneration else { return }
                        let msg = Self.playbackFailureMessage(
                            detail: errMsg,
                            directPlay: self.usingDirectPlay
                        )
                        self.teardownPlayer()
                        self.errorMessage = msg
                    }
                }

            self.player = avPlayer
            // Loading can finish after the app was locked or left; stay paused in that case.
            if UIApplication.shared.applicationState == .active && !appState.lockManager.isLocked {
                avPlayer.play()
            }
        } catch is CancellationError {
            return
        } catch {
            guard generation == playbackGeneration else { return }
            if !Task.isCancelled {
                errorMessage = Self.playbackFailureMessage(
                    detail: CompanionAPIError.friendlyMessage(for: error),
                    directPlay: false
                )
                appState.handleAPIError(error)
            }
        }
        if generation == playbackGeneration {
            loading = false
        }
    }

    private static func playbackFailureMessage(item: AVPlayerItem, directPlay: Bool) -> String {
        let baseErr = item.error?.localizedDescription
        let logComment = item.errorLog()?.events.last?.errorComment
        let detail: String?
        if let baseErr, let logComment, !logComment.isEmpty {
            detail = "\(baseErr) (\(logComment))"
        } else {
            detail = baseErr ?? logComment
        }
        return playbackFailureMessage(detail: detail, directPlay: directPlay)
    }

    private static func playbackFailureMessage(detail: String?, directPlay: Bool) -> String {
        let mode = directPlay ? "Direct Play" : "HLS"
        let trimmed = (detail ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            return "vHotpot could not play this video with the in-app \(mode) player. Retry, or open it in VLC or Infuse."
        }
        return "vHotpot could not play this video with the in-app \(mode) player. \(trimmed) Retry, or open it in VLC or Infuse."
    }

    private func openExternal(_ urlString: String) {
        didHandoffExternally = true
        player?.pause()
        let snapshot = player?.currentTime().seconds
        Task { await savePlaybackProgress(position: snapshot) }
        guard let url = URL(string: urlString) else { return }
        UIApplication.shared.open(url)
    }

    private func loadSavedPlaybackPosition() async {
        savedResumeSec = video.playback_position_sec ?? 0
        playbackProfile = appState.activeProfile
        playbackEpoch = appState.sessionEpoch
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        do {
            struct DetailWrap: Decodable, Sendable { let video: VideoDTO }
            let det: DetailWrap = try await client.request(
                path: "/api/videos/\(video.id)",
                sessionToken: tok,
                profile: appState.activeProfile,
                epoch: appState.sessionEpoch
            )
            savedResumeSec = det.video.playback_position_sec ?? savedResumeSec
        } catch {
            // Keep the catalogue value if the detail refresh fails.
        }
    }

    private func startProgressSaver() {
        progressTask?.cancel()
        progressTask = Task {
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 5_000_000_000)
                if Task.isCancelled { break }
                if appState.lockManager.isLocked { continue }
                await savePlaybackProgress(position: nil)
            }
        }
    }

    private func savePlaybackProgress(position: Double?) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        // Closing the player after a Super User lock must not write to the other library.
        guard let profile = playbackProfile, appState.activeProfile == profile, appState.sessionEpoch == playbackEpoch else { return }
        let epoch = playbackEpoch
        if position == nil && player?.currentItem?.status != .readyToPlay {
            return
        }
        let current = position ?? player?.currentTime().seconds ?? -1
        guard current.isFinite, current >= 0 else { return }
        if savedResumeSec >= 5.0 && current < 5.0 && !resumeApplied {
            return
        }
        let duration = video.duration
        do {
            var payload: [String: Any] = ["position_sec": current]
            if let duration, duration > 0 {
                payload["duration_sec"] = duration
            }
            let body = try JSONSerialization.data(withJSONObject: payload)
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/videos/\(video.id)/playback",
                method: "PUT",
                body: body,
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            savedResumeSec = current < 5.0 ? 0 : current
        } catch {
            // Playback should continue even if a progress write fails.
        }
    }
}
