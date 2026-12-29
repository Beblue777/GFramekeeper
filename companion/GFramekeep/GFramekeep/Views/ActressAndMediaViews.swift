import SwiftUI
import UIKit

private final class FitLayoutScrollView: UIScrollView {
    var onLayout: (() -> Void)?

    override func layoutSubviews() {
        super.layoutSubviews()
        onLayout?()
    }
}

/// Smooth native UIScrollView image zoomer with pinch-to-zoom and double-tap Fit <-> 100% native pixels.
struct ZoomableImageScrollView: UIViewRepresentable {
    let image: UIImage
    @Binding var isNativeZoom: Bool

    func makeCoordinator() -> Coordinator {
        Coordinator(isNativeZoom: $isNativeZoom)
    }

    func makeUIView(context: Context) -> UIScrollView {
        let scroll = FitLayoutScrollView()
        scroll.delegate = context.coordinator
        scroll.backgroundColor = UIColor(white: 0.08, alpha: 1)
        scroll.minimumZoomScale = 0.2
        scroll.maximumZoomScale = 6.0
        scroll.showsVerticalScrollIndicator = true
        scroll.showsHorizontalScrollIndicator = true
        scroll.bouncesZoom = true

        let imageView = UIImageView(image: image)
        imageView.contentMode = .scaleAspectFit
        imageView.frame = CGRect(origin: .zero, size: image.size)
        scroll.addSubview(imageView)
        scroll.contentSize = image.size

        context.coordinator.scrollView = scroll
        context.coordinator.imageView = imageView
        scroll.onLayout = { [weak coordinator = context.coordinator] in
            coordinator?.handleLayoutSubviews()
        }

        let doubleTap = UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handleDoubleTap))
        doubleTap.numberOfTapsRequired = 2
        scroll.addGestureRecognizer(doubleTap)
        return scroll
    }

    func updateUIView(_ uiView: UIScrollView, context: Context) {
        guard let iv = context.coordinator.imageView else { return }
        if iv.image !== image {
            iv.image = image
            iv.frame = CGRect(origin: .zero, size: image.size)
            uiView.contentSize = image.size
            context.coordinator.resetAndFit()
        } else if context.coordinator.lastAppliedNative != isNativeZoom {
            context.coordinator.lastAppliedNative = isNativeZoom
            if isNativeZoom {
                context.coordinator.applyNativeScale(animated: true)
            } else {
                context.coordinator.applyFitScale(animated: true)
            }
        }
    }

    final class Coordinator: NSObject, UIScrollViewDelegate {
        @Binding var isNativeZoom: Bool
        weak var scrollView: UIScrollView?
        weak var imageView: UIImageView?
        var lastAppliedNative = false
        private var initializedFit = false
        private var lastBoundsSize: CGSize = .zero

        init(isNativeZoom: Binding<Bool>) {
            _isNativeZoom = isNativeZoom
        }

        func viewForZooming(in scrollView: UIScrollView) -> UIView? {
            imageView
        }

        func scrollViewDidZoom(_ scrollView: UIScrollView) {
            centerContent()
        }

        func handleLayoutSubviews() {
            guard let sv = scrollView, sv.bounds.width > 0, sv.bounds.height > 0 else { return }
            let sizeChanged = sv.bounds.size != lastBoundsSize
            if !initializedFit || (sizeChanged && !isNativeZoom) {
                lastBoundsSize = sv.bounds.size
                initializedFit = true
                applyFitScale(animated: false)
            } else if sizeChanged {
                lastBoundsSize = sv.bounds.size
                centerContent()
            }
        }

        func resetAndFit() {
            initializedFit = false
            handleLayoutSubviews()
        }

        func centerContent() {
            guard let sv = scrollView, let iv = imageView else { return }
            let boundsSize = sv.bounds.size
            var frameToCenter = iv.frame
            if frameToCenter.size.width < boundsSize.width {
                frameToCenter.origin.x = (boundsSize.width - frameToCenter.size.width) * 0.5
            } else {
                frameToCenter.origin.x = 0
            }
            if frameToCenter.size.height < boundsSize.height {
                frameToCenter.origin.y = (boundsSize.height - frameToCenter.size.height) * 0.5
            } else {
                frameToCenter.origin.y = 0
            }
            iv.frame = frameToCenter
        }

        func applyFitScale(animated: Bool) {
            guard let sv = scrollView, let iv = imageView, let img = iv.image, sv.bounds.width > 0, sv.bounds.height > 0 else { return }
            let wScale = sv.bounds.width / max(1, img.size.width)
            let hScale = sv.bounds.height / max(1, img.size.height)
            // Tall contact sheets fit full width so users scroll chronologically top-to-bottom; stills/landscape fit wholly inside view.
            let isTallSheet = img.size.height > img.size.width * 1.4
            let fitScale = isTallSheet ? min(1.0, wScale) : min(1.0, min(wScale, hScale))
            sv.minimumZoomScale = min(fitScale, 0.25)
            sv.setZoomScale(fitScale, animated: animated)
            lastAppliedNative = false
            if !animated {
                centerContent()
            }
        }

        func applyNativeScale(animated: Bool) {
            guard let sv = scrollView, let iv = imageView else { return }
            let screenScale = sv.window?.windowScene?.screen.scale ?? 2.0
            let imgScale = max(1.0, iv.image?.scale ?? 1.0)
            let scale = imgScale / max(1.0, screenScale)
            sv.setZoomScale(max(sv.minimumZoomScale, scale), animated: animated)
            lastAppliedNative = true
            if !animated {
                centerContent()
            }
        }

        @objc func handleDoubleTap() {
            let next = !isNativeZoom
            isNativeZoom = next
        }
    }
}

/// Full-screen authenticated sheet or still viewer with Fit <-> 100% toggle.
struct CompanionAuthenticatedImageViewerSheet: View {
    @EnvironmentObject private var appState: AppState
    @Environment(\.dismiss) private var dismiss

    let title: String
    let imagePath: String
    var cacheVersion: Double? = nil
    @State private var uiImage: UIImage?
    @State private var errorMessage: String?
    @State private var isNativeZoom = false

    var body: some View {
        NavigationStack {
            ZStack {
                Color(white: 0.08).ignoresSafeArea()
                if let uiImage {
                    ZoomableImageScrollView(image: uiImage, isNativeZoom: $isNativeZoom)
                        .ignoresSafeArea(edges: .bottom)
                } else if let err = errorMessage {
                    VStack(spacing: 12) {
                        Image(systemName: "exclamationmark.triangle").font(.largeTitle).foregroundStyle(GFramekeepTheme.warning)
                        Text(err).foregroundStyle(.white).multilineTextAlignment(.center)
                    }
                    .padding(24)
                    .liquidGlassCard(cornerRadius: 20)
                    .padding()
                } else {
                    VStack(spacing: 12) {
                        ProgressView("Loading full resolution…")
                            .tint(.white)
                            .foregroundStyle(.white)
                    }
                    .padding(24)
                    .liquidGlassCard(cornerRadius: 20)
                }
            }
            .navigationTitle(title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbarBackground(.ultraThinMaterial, for: .navigationBar)
            .toolbarColorScheme(.dark, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Close") { dismiss() }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    if uiImage != nil {
                        Button(isNativeZoom ? "Fit" : "100%") {
                            isNativeZoom.toggle()
                        }
                    }
                }
            }
        }
        .task(id: "\(appState.activeProfile.rawValue):\(appState.sessionEpoch):\(imagePath):\(cacheVersion ?? 0)") {
            guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
            self.uiImage = nil
            self.errorMessage = nil
            if let img = await CompanionImageCache.shared.loadImage(
                client: client,
                path: imagePath,
                sessionToken: tok,
                profile: appState.activeProfile,
                epoch: appState.sessionEpoch,
                maxPixelSize: nil,
                cacheVersion: cacheVersion
            ) {
                self.uiImage = img
            } else {
                self.errorMessage = "Could not load image data."
            }
        }
    }
}

/// Actress drill-down on iPhone/iPad: rename, manage aliases, choose portrait, toggle favorite, and browse primary videos.
struct CompanionActressDetailView: View {
    @EnvironmentObject private var appState: AppState
    @AppStorage("fk_ios_videos_view") private var videoViewMode: String = "medium"
    let actressId: Int
    let onMutated: () -> Void

    @State private var detail: ActressDetailResponse?
    @State private var showRenameAlert = false
    @State private var renameDraft = ""
    @State private var newAlias = ""
    @State private var statusMessage: String?
    @State private var selectedSheetVideo: VideoDTO?
    @State private var selectedStillVideo: VideoDTO?
    @State private var selectedPlayVideo: VideoDTO?

    var body: some View {
        GeometryReader { geo in
        ScrollView {
            if let detail {
                let act = detail.actress
                VStack(alignment: .leading, spacing: 16) {
                    HStack(spacing: 14) {
                        AuthenticatedRemoteImage(
                            path: act.cover_asset_rel.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" }
                        )
                        .frame(width: 96, height: 96)
                        .background(GFramekeepTheme.cinemaWell)
                        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 16, style: .continuous)
                                .strokeBorder(GFramekeepTheme.specularRim, lineWidth: 1)
                        )

                        VStack(alignment: .leading, spacing: 6) {
                            Text(act.display_name)
                                .font(.system(size: 24, weight: .semibold))
                                .foregroundStyle(GFramekeepTheme.primaryText)
                            Text("\(act.video_count) primary \(act.video_count == 1 ? "video" : "videos")")
                                .font(.caption)
                                .foregroundStyle(GFramekeepTheme.mutedSage)
                            HStack(spacing: 8) {
                                Button {
                                    renameDraft = act.name ?? ""
                                    showRenameAlert = true
                                } label: {
                                    Label("Rename", systemImage: "pencil")
                                }
                                .buttonStyle(.bordered)
                                .tint(GFramekeepTheme.accent)
                                .font(.caption)

                                Button {
                                    Task { await refreshThumbnails() }
                                } label: {
                                    Label("Refresh Thumbnails", systemImage: "arrow.triangle.2.circlepath")
                                }
                                .buttonStyle(.bordered)
                                .tint(GFramekeepTheme.accent)
                                .font(.caption)

                                Button {
                                    Task { await patchActress(["is_favorite": !act.is_favorite]) }
                                } label: {
                                    Label(
                                        act.is_favorite ? "Favorited" : "Favorite",
                                        systemImage: act.is_favorite ? "heart.fill" : "heart"
                                    )
                                }
                                .buttonStyle(.bordered)
                                .tint(act.is_favorite ? GFramekeepTheme.favoriteRose : GFramekeepTheme.accent)
                                .font(.caption)
                            }
                        }
                    }
                    .padding(14)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .liquidGlassCard(cornerRadius: 20)

                    // Aliases
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Aliases").font(.headline).foregroundStyle(GFramekeepTheme.primaryText)
                        if !act.aliases.isEmpty {
                            ScrollView(.horizontal, showsIndicators: false) {
                                HStack(spacing: 6) {
                                    ForEach(act.aliases, id: \.self) { al in
                                        Button {
                                            Task { await patchActress(["remove_alias": al]) }
                                        } label: {
                                            HStack(spacing: 4) {
                                                Text(al)
                                                Image(systemName: "xmark.circle.fill").font(.caption2)
                                            }
                                            .font(.caption)
                                            .padding(.horizontal, 10)
                                            .padding(.vertical, 5)
                                            .background(GFramekeepTheme.accent.opacity(0.12))
                                            .foregroundStyle(GFramekeepTheme.primaryText)
                                            .clipShape(Capsule())
                                        }
                                    }
                                }
                            }
                        }
                        HStack {
                            TextField("Add alias…", text: $newAlias)
                                .textFieldStyle(.roundedBorder)
                            Button("Add") {
                                let trimmed = newAlias.trimmingCharacters(in: .whitespacesAndNewlines)
                                guard !trimmed.isEmpty else { return }
                                Task {
                                    await patchActress(["add_alias": trimmed])
                                    newAlias = ""
                                }
                            }
                            .buttonStyle(.bordered)
                            .tint(GFramekeepTheme.accent)
                            .disabled(newAlias.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        }
                    }
                    .padding(14)
                    .liquidGlassCard(cornerRadius: 18)

                    // Portrait Chooser
                    if !detail.portrait_candidates.isEmpty {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text("Portrait Chooser").font(.headline).foregroundStyle(GFramekeepTheme.primaryText)
                                Spacer()
                                if act.cover_locked == true {
                                    Button("Reset Auto") {
                                        Task { await patchActress(["reset_cover": true]) }
                                    }
                                    .font(.caption)
                                    .tint(GFramekeepTheme.accent)
                                }
                            }
                            ScrollView(.horizontal, showsIndicators: false) {
                                HStack(spacing: 8) {
                                    ForEach(detail.portrait_candidates) { pc in
                                        Button {
                                            Task {
                                                await patchActress([
                                                    "cover_asset_rel": pc.asset_rel,
                                                    "cover_source": pc.source
                                                ])
                                            }
                                        } label: {
                                            VStack(spacing: 4) {
                                                AuthenticatedRemoteImage(
                                                    path: "/api/assets/\(appState.activeProfile.rawValue)/\(pc.asset_rel)"
                                                )
                                                .frame(width: 72, height: 72)
                                                .background(GFramekeepTheme.cinemaWell)
                                                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                                                .overlay(
                                                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                                                        .stroke(
                                                            act.cover_asset_rel == pc.asset_rel ? GFramekeepTheme.accent : GFramekeepTheme.outerStroke,
                                                            lineWidth: act.cover_asset_rel == pc.asset_rel ? 2.5 : 0.75
                                                        )
                                                )
                                                Text(pc.source == "thumbnail" ? "Thumb" : "Crop")
                                                    .font(.caption2)
                                                    .foregroundStyle(GFramekeepTheme.mutedSage)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        .padding(14)
                        .liquidGlassCard(cornerRadius: 18)
                    }

                    if let msg = statusMessage {
                        Text(msg)
                            .font(.footnote)
                            .foregroundStyle(GFramekeepTheme.accent)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 8)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .liquidGlassCard(cornerRadius: 12)
                    }

                    // Primary videos in PC-matching multi-size grid or list view
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text("Primary Videos (\(detail.videos.count))")
                                .font(.headline)
                                .foregroundStyle(GFramekeepTheme.primaryText)
                            Spacer()
                            Picker("Videos Layout", selection: $videoViewMode) {
                                Text("Small").tag("small")
                                Text("Medium").tag("medium")
                                Text("Large").tag("large")
                                Text("List").tag("list")
                            }
                            .pickerStyle(.segmented)
                            .frame(maxWidth: 250)
                            .tint(GFramekeepTheme.accent)
                            .onAppear {
                                if videoViewMode == "grid" { videoViewMode = "medium" }
                            }
                        }

                        if videoViewMode == "list" {
                            VStack(spacing: 8) {
                                ForEach(detail.videos) { v in
                                    NavigationLink(destination: CompanionVideoDetailView(video: v, onMutated: {
                                        onMutated()
                                        Task { await loadDetail() }
                                    })) {
                                        HStack(spacing: 10) {
                                            ZStack {
                                                GFramekeepTheme.cinemaWell
                                                AuthenticatedRemoteImage(
                                                    path: v.thumbnail_rel.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" },
                                                    contentMode: .fit,
                                                    cacheVersion: v.updated_at
                                                )
                                            }
                                            .frame(width: 96, height: 56)
                                            .overlay(alignment: .bottom) {
                                                if let fraction = resumableWatchFraction(position: v.playback_position_sec, duration: v.duration) {
                                                    WatchProgressBar(fraction: fraction)
                                                }
                                            }
                                            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))

                                            VStack(alignment: .leading, spacing: 3) {
                                                Text(v.title)
                                                    .font(.subheadline.weight(.medium))
                                                    .foregroundStyle(GFramekeepTheme.primaryText)
                                                    .lineLimit(2)
                                                Text(v.filename)
                                                    .font(.caption2)
                                                    .foregroundStyle(.secondary)
                                                    .lineLimit(1)
                                            }
                                            Spacer()
                                        }
                                        .padding(10)
                                        .liquidGlassCard(cornerRadius: 14)
                                    }
                                    .buttonStyle(.plain)
                                }
                            }
                        } else {
                            let effectiveSize = videoViewMode == "small" ? "small" : (videoViewMode == "large" ? "large" : "medium")
                            let availW = max(280, geo.size.width - 32)
                            let cols = companionVideoGridColumns(width: availW, sizeMode: effectiveSize)
                            LazyVGrid(
                                columns: cols,
                                spacing: effectiveSize == "small" ? 10 : (effectiveSize == "large" ? 14 : 12)
                            ) {
                                ForEach(detail.videos) { v in
                                    CompanionVideoGridCard(
                                        video: v,
                                        sizeMode: effectiveSize,
                                        onMutated: {
                                            onMutated()
                                            Task { await loadDetail() }
                                        },
                                        onOpenSheetOrStill: { vid in
                                            if vid.has_sheet {
                                                selectedSheetVideo = vid
                                            } else if vid.has_still {
                                                selectedStillVideo = vid
                                            }
                                        },
                                        onPlay: { vid in
                                            selectedPlayVideo = vid
                                        },
                                        onToggleWatched: { vid in
                                            Task { await toggleWatched(vid) }
                                        }
                                    )
                                }
                            }
                        }
                    }
                }
                .padding(16)
            } else {
                ProgressView("Loading actress…")
                    .frame(maxWidth: .infinity, minHeight: 240)
            }
        }
        .background(LiquidGlassAmbientBackground())
        .navigationTitle(detail?.actress.display_name ?? "Actress")
        .navigationBarTitleDisplayMode(.inline)
        }
        .task(id: "\(actressId):\(appState.activeProfile.rawValue):\(appState.sessionEpoch)") {
            await loadDetail()
        }
        .fullScreenCover(item: $selectedPlayVideo) { vid in
            VideoPlayerSheetView(video: vid)
        }
        .fullScreenCover(item: $selectedSheetVideo) { vid in
            CompanionAuthenticatedImageViewerSheet(
                title: "\(vid.title) — Sheet",
                imagePath: "/api/videos/\(vid.id)/sheet-image",
                cacheVersion: vid.updated_at
            )
        }
        .fullScreenCover(item: $selectedStillVideo) { vid in
            CompanionAuthenticatedImageViewerSheet(
                title: "\(vid.title) — Still",
                imagePath: "/api/videos/\(vid.id)/still-image",
                cacheVersion: vid.updated_at
            )
        }
        .alert("Rename Actress", isPresented: $showRenameAlert) {
            TextField("Canonical name", text: $renameDraft)
            Button("Save") {
                Task { await patchActress(["name": renameDraft]) }
            }
            Button("Cancel", role: .cancel) {}
        }
    }

    private func loadDetail() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        do {
            let res: ActressDetailResponse = try await client.request(
                path: "/api/actresses/\(actressId)",
                sessionToken: tok,
                profile: appState.activeProfile,
                epoch: appState.sessionEpoch
            )
            self.detail = res
        } catch {
            appState.handleAPIError(error)
        }
    }

    private func refreshThumbnails() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        do {
            let body = try JSONSerialization.data(withJSONObject: ["actress_id": actressId, "blocking": false])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/thumbnails/refresh",
                method: "POST",
                body: body,
                sessionToken: tok,
                profile: appState.activeProfile,
                epoch: appState.sessionEpoch
            )
            statusMessage = "Refreshing thumbnails. Locked thumbnails stay in place. Job Status shows refreshed, locked, and failed."
        } catch {
            statusMessage = error.localizedDescription
            appState.handleAPIError(error)
        }
    }

    private func patchActress(_ dict: [String: Any]) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        do {
            let body = try JSONSerialization.data(withJSONObject: dict)
            let res: ActressDetailResponse = try await client.request(
                path: "/api/actresses/\(actressId)",
                method: "PATCH",
                body: body,
                sessionToken: tok,
                profile: appState.activeProfile,
                epoch: appState.sessionEpoch
            )
            self.detail = res
            onMutated()
        } catch {
            statusMessage = error.localizedDescription
            appState.handleAPIError(error)
        }
    }

    private func toggleWatched(_ video: VideoDTO) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        do {
            let body = try JSONSerialization.data(withJSONObject: ["watched": !video.watched])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/videos/\(video.id)",
                method: "PATCH",
                body: body,
                sessionToken: tok,
                profile: appState.activeProfile,
                epoch: appState.sessionEpoch
            )
            await loadDetail()
            onMutated()
        } catch {
            appState.handleAPIError(error)
        }
    }
}
