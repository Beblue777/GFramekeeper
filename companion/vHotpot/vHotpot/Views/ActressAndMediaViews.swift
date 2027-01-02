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
                        Image(systemName: "exclamationmark.triangle").font(.largeTitle).foregroundStyle(VHotpotTheme.warning)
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
    @AppStorage("vh_ios_videos_view") private var videoViewMode: String = "medium"
    let actressId: Int
    let onMutated: () -> Void

    @State private var detail: ActressDetailResponse?
    @State private var showRenameAlert = false
    @State private var renameDraft = ""
    @State private var newAlias = ""
    @State private var statusMessage: String?
    @State private var learningMessage: String?
    @State private var outliersOnly = false
    @State private var outlierFirst = false
    @State private var alsoLikelyWrong: [LikelyWrongVideoDTO] = []
    @State private var moveTargets: [MoveTargetDTO] = []
    @State private var pendingMoveVideoIds: [Int] = []
    @State private var showMovePicker = false
    @State private var isSelectingVideos = false
    @State private var selectedVideoIds: Set<Int> = []
    @State private var batchRemoveBusy = false
    @State private var detailSeq = 0
    @State private var selectedSheetVideo: VideoDTO?
    @State private var selectedStillVideo: VideoDTO?
    @State private var selectedPlayVideo: VideoDTO?

    var body: some View {
        GeometryReader { geo in
        ScrollView {
            if let detail {
                let act = detail.actress
                VStack(alignment: .leading, spacing: 16) {
                    VStack(alignment: .leading, spacing: 12) {
                        HStack(spacing: 14) {
                            AuthenticatedRemoteImage(
                                path: act.cover_asset_rel.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" }
                            )
                            .frame(width: 88, height: 88)
                            .background(VHotpotTheme.cinemaWell)
                            .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 16, style: .continuous)
                                    .strokeBorder(VHotpotTheme.specularRim, lineWidth: 1)
                            )

                            VStack(alignment: .leading, spacing: 4) {
                                Text(act.display_name)
                                    .font(VHotpotTheme.detailTitleFont)
                                    .foregroundStyle(VHotpotTheme.primaryText)
                                    .lineLimit(2)
                                    .minimumScaleFactor(0.85)
                                Text("\(act.video_count) primary \(act.video_count == 1 ? "video" : "videos")")
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(VHotpotTheme.mutedSage)
                            }
                            Spacer(minLength: 0)
                        }

                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 8) {
                                Button {
                                    renameDraft = act.name ?? ""
                                    showRenameAlert = true
                                } label: {
                                    Label("Rename", systemImage: "pencil")
                                        .lineLimit(1)
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                                .fixedSize(horizontal: true, vertical: false)
                                .tint(VHotpotTheme.accent)
                                .font(.caption)

                                Button {
                                    Task { await refreshThumbnails() }
                                } label: {
                                    Label("Refresh Thumbnails", systemImage: "arrow.triangle.2.circlepath")
                                        .lineLimit(1)
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                                .fixedSize(horizontal: true, vertical: false)
                                .tint(VHotpotTheme.accent)
                                .font(.caption)

                                Button {
                                    Task { await patchActress(["is_favorite": !act.is_favorite]) }
                                } label: {
                                    Label(
                                        act.is_favorite ? "Favorited" : "Favorite",
                                        systemImage: act.is_favorite ? "heart.fill" : "heart"
                                    )
                                    .lineLimit(1)
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                                .fixedSize(horizontal: true, vertical: false)
                                .tint(act.is_favorite ? VHotpotTheme.favoriteRose : VHotpotTheme.accent)
                                .font(.caption)
                            }
                        }
                    }
                    .padding(14)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .liquidGlassCard(cornerRadius: 20)

                    // Aliases
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Aliases").font(.headline).foregroundStyle(VHotpotTheme.primaryText)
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
                                            .background(VHotpotTheme.accent.opacity(0.12))
                                            .foregroundStyle(VHotpotTheme.primaryText)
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
                            .tint(VHotpotTheme.accent)
                            .disabled(newAlias.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        }
                    }
                    .padding(14)
                    .liquidGlassCard(cornerRadius: 18)

                    // Portrait Chooser
                    if !detail.portrait_candidates.isEmpty {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text("Portrait Chooser").font(.headline).foregroundStyle(VHotpotTheme.primaryText)
                                Spacer()
                                if act.cover_locked == true {
                                    Button("Reset Auto") {
                                        Task { await patchActress(["reset_cover": true]) }
                                    }
                                    .font(.caption)
                                    .tint(VHotpotTheme.accent)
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
                                                .background(VHotpotTheme.cinemaWell)
                                                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                                                .overlay(
                                                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                                                        .stroke(
                                                            act.cover_asset_rel == pc.asset_rel ? VHotpotTheme.accent : VHotpotTheme.outerStroke,
                                                            lineWidth: act.cover_asset_rel == pc.asset_rel ? 2.5 : 0.75
                                                        )
                                                )
                                                Text(pc.source == "thumbnail" ? "Thumb" : "Crop")
                                                    .font(.caption2)
                                                    .foregroundStyle(VHotpotTheme.mutedSage)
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
                            .foregroundStyle(VHotpotTheme.accent)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 8)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .liquidGlassCard(cornerRadius: 12)
                    }

                    if let learnMsg = learningMessage {
                        VStack(alignment: .leading, spacing: 8) {
                            Text(learnMsg)
                                .font(.footnote.weight(.medium))
                                .foregroundStyle(VHotpotTheme.primaryText)
                            HStack(spacing: 8) {
                                Button {
                                    Task { await runAutoGrouping() }
                                } label: {
                                    Label("Run Auto Grouping", systemImage: "sparkles")
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(VHotpotTheme.accent)
                                .font(.caption)
                                Button("Dismiss") {
                                    learningMessage = nil
                                }
                                .font(.caption)
                                .foregroundStyle(VHotpotTheme.mutedSage)
                            }
                        }
                        .padding(12)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .liquidGlassCard(cornerRadius: 14)
                    }

                    // Primary videos in PC-matching multi-size grid or list view
                    let outlierCount = detail.videos.filter { $0.is_outlier == true }.count
                    let filteredVideos = (outliersOnly && outlierCount > 0) ? detail.videos.filter { $0.is_outlier == true } : detail.videos
                    let visibleVideos = outlierFirst
                        ? filteredVideos.sorted { ($0.centroid_sim ?? 1) < ($1.centroid_sim ?? 1) }
                        : filteredVideos
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text("Primary Videos (\(visibleVideos.count))")
                                .font(.headline)
                                .foregroundStyle(VHotpotTheme.primaryText)
                            Spacer()
                            Button(isSelectingVideos ? "Done" : "Select") {
                                isSelectingVideos.toggle()
                                if !isSelectingVideos { selectedVideoIds.removeAll() }
                            }
                            .buttonStyle(.bordered)
                            .tint(VHotpotTheme.accent)
                            .font(.caption)
                        }

                        Picker("Videos Layout", selection: $videoViewMode) {
                            Text("Small").tag("small")
                            Text("Medium").tag("medium")
                            Text("Large").tag("large")
                            Text("List").tag("list")
                        }
                        .pickerStyle(.segmented)
                        .tint(VHotpotTheme.accent)
                        .onAppear {
                            if videoViewMode == "grid" { videoViewMode = "medium" }
                        }

                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 8) {
                                if outlierCount > 0 {
                                    Button {
                                        outliersOnly.toggle()
                                        pruneHiddenSelections()
                                    } label: {
                                        Label("Outliers only (\(outlierCount))", systemImage: "exclamationmark.triangle")
                                            .lineLimit(1)
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                    .fixedSize(horizontal: true, vertical: false)
                                    .tint(outliersOnly ? VHotpotTheme.accent : VHotpotTheme.mutedSage)
                                    .font(.caption)
                                }
                                Button(outlierFirst ? "Least similar first" : "Sort least similar first") {
                                    outlierFirst.toggle()
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                                .lineLimit(1)
                                .fixedSize(horizontal: true, vertical: false)
                                .font(.caption)
                                if isSelectingVideos {
                                    if outlierCount > 0 {
                                        Button("Select Outliers") {
                                            selectedVideoIds = Set(detail.videos.filter { $0.is_outlier == true }.map(\.id))
                                        }
                                        .buttonStyle(.bordered)
                                        .controlSize(.small)
                                        .lineLimit(1)
                                        .fixedSize(horizontal: true, vertical: false)
                                        .font(.caption)
                                        .tint(VHotpotTheme.accent)
                                    }
                                    Button("Clear") {
                                        selectedVideoIds.removeAll()
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                    .lineLimit(1)
                                    .fixedSize(horizontal: true, vertical: false)
                                    .font(.caption)
                                    .foregroundStyle(VHotpotTheme.mutedSage)
                                }
                            }
                        }

                        if !alsoLikelyWrong.isEmpty {
                            VStack(alignment: .leading, spacing: 6) {
                                Text("Also likely wrong")
                                    .font(.headline)
                                    .foregroundStyle(VHotpotTheme.primaryText)
                                ForEach(alsoLikelyWrong, id: \.video_id) { item in
                                    Button {
                                        isSelectingVideos = true
                                        if let detail {
                                            let outlierCount = detail.videos.filter { $0.is_outlier == true }.count
                                            if outliersOnly && outlierCount > 0 {
                                                let isOutlier = detail.videos.contains(where: { $0.id == item.video_id && $0.is_outlier == true })
                                                if !isOutlier { outliersOnly = false }
                                            }
                                        }
                                        selectedVideoIds.insert(item.video_id)
                                    } label: {
                                        HStack {
                                            Text(item.title)
                                                .lineLimit(1)
                                            Spacer()
                                            Text(String(format: "%.2f", item.score))
                                                .monospacedDigit()
                                                .foregroundStyle(VHotpotTheme.danger)
                                        }
                                        .font(.caption)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                    }
                                    .buttonStyle(.plain)
                                }
                            }
                            .padding(12)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .liquidGlassCard(cornerRadius: 14)
                        }

                        if videoViewMode == "list" {
                            VStack(spacing: 8) {
                                ForEach(visibleVideos) { v in
                                    let isSelected = selectedVideoIds.contains(v.id)
                                    HStack(alignment: .top, spacing: 10) {
                                        if isSelectingVideos {
                                            Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                                                .foregroundStyle(isSelected ? VHotpotTheme.accent : VHotpotTheme.mutedSage)
                                                .font(.title3)
                                                .padding(.top, 16)
                                        }
                                        VStack(alignment: .leading, spacing: 4) {
                                            if isSelectingVideos {
                                                actressListRowHeader(v)
                                            } else {
                                                NavigationLink(destination: CompanionVideoDetailView(video: v, onMutated: {
                                                    onMutated()
                                                    Task { await loadDetail() }
                                                })) {
                                                    actressListRowHeader(v)
                                                }
                                                .buttonStyle(.plain)
                                            }
                                            if let faces = v.faces, faces.count > 1 {
                                                ScrollView(.horizontal, showsIndicators: false) {
                                                    HStack(spacing: 6) {
                                                        ForEach(faces, id: \.observation_id) { face in
                                                            let ownedByThis = face.actress_id == actressId
                                                            Button {
                                                                Task { await flagFace(face.observation_id, action: "not_this_person") }
                                                            } label: {
                                                                AuthenticatedRemoteImage(
                                                                    path: "/api/assets/\(appState.activeProfile.rawValue)/\(face.crop_asset_rel)",
                                                                    contentMode: .fill,
                                                                    alignment: .top
                                                                )
                                                                .frame(width: 28, height: 28)
                                                                .clipShape(RoundedRectangle(cornerRadius: 6))
                                                                .opacity(ownedByThis ? 1.0 : 0.45)
                                                            }
                                                            .buttonStyle(.plain)
                                                            .disabled(!ownedByThis)
                                                            .accessibilityLabel(ownedByThis ? "Flag face as not this person" : "Face assigned to another actress")
                                                        }
                                                    }
                                                }
                                                .padding(.leading, 106)
                                            }
                                        }
                                    }
                                    .allowsHitTesting(!isSelectingVideos)
                                    .padding(10)
                                    .liquidGlassCard(cornerRadius: 14, isSelected: isSelected)
                                    .contentShape(Rectangle())
                                    .overlay {
                                        if isSelectingVideos {
                                            Color.clear
                                                .contentShape(Rectangle())
                                                .onTapGesture {
                                                    if isSelected { selectedVideoIds.remove(v.id) }
                                                    else { selectedVideoIds.insert(v.id) }
                                                }
                                        }
                                    }
                                    .contextMenu {
                                        Button(role: .destructive) {
                                            Task { await flagVideos([v.id], action: "not_this_person") }
                                        } label: {
                                            Label("Not this person", systemImage: "person.fill.xmark")
                                        }
                                        Button {
                                            pendingMoveVideoIds = [v.id]
                                            Task { await loadMoveTargets(v.id) }
                                        } label: {
                                            Label("Move to…", systemImage: "arrow.right.circle")
                                        }
                                        Button {
                                            Task { await flagVideos([v.id], action: "new_actress") }
                                        } label: {
                                            Label("Make new actress", systemImage: "person.badge.plus")
                                        }
                                    }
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
                                ForEach(visibleVideos) { v in
                                    let isSelected = selectedVideoIds.contains(v.id)
                                    ZStack(alignment: .topLeading) {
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
                                        .allowsHitTesting(!isSelectingVideos)
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 16, style: .continuous)
                                                .stroke(isSelected ? VHotpotTheme.accent : Color.clear, lineWidth: 2.5)
                                        )
                                        if isSelectingVideos {
                                            Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                                                .font(.title3)
                                                .foregroundStyle(isSelected ? VHotpotTheme.accent : Color.white)
                                                .background(Circle().fill(Color.black.opacity(0.35)))
                                                .padding(8)
                                        }
                                    }
                                    .contentShape(Rectangle())
                                    .overlay {
                                        if isSelectingVideos {
                                            Color.clear
                                                .contentShape(Rectangle())
                                                .onTapGesture {
                                                    if isSelected { selectedVideoIds.remove(v.id) }
                                                    else { selectedVideoIds.insert(v.id) }
                                                }
                                        }
                                    }
                                    .contextMenu {
                                        Button(role: .destructive) {
                                            Task { await flagVideos([v.id], action: "not_this_person") }
                                        } label: {
                                            Label("Not this person", systemImage: "person.fill.xmark")
                                        }
                                        Button {
                                            pendingMoveVideoIds = [v.id]
                                            Task { await loadMoveTargets(v.id) }
                                        } label: {
                                            Label("Move to…", systemImage: "arrow.right.circle")
                                        }
                                        Button {
                                            Task { await flagVideos([v.id], action: "new_actress") }
                                        } label: {
                                            Label("Make new actress", systemImage: "person.badge.plus")
                                        }
                                    }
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
        .scrollDismissesKeyboard(.interactively)
        .background(LiquidGlassAmbientBackground())
        .safeAreaInset(edge: .bottom, spacing: 0) {
            if !selectedVideoIds.isEmpty {
                VStack(spacing: 8) {
                    HStack {
                        Text("\(selectedVideoIds.count) selected")
                            .font(.subheadline.weight(.semibold).monospacedDigit())
                            .foregroundStyle(VHotpotTheme.primaryText)
                        Spacer()
                        Button("Clear") {
                            selectedVideoIds.removeAll()
                        }
                        .font(.caption.weight(.medium))
                        .foregroundStyle(VHotpotTheme.mutedSage)
                        .disabled(batchRemoveBusy)
                    }
                    HStack(spacing: 8) {
                        Button(role: .destructive) {
                            Task { await flagVideos(visibleSelectedIds(), action: "not_this_person") }
                        } label: {
                            Text(batchRemoveBusy ? "Removing…" : "Not this person")
                                .font(.caption.weight(.semibold))
                                .lineLimit(1)
                                .minimumScaleFactor(0.82)
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                        .tint(VHotpotTheme.danger)
                        .disabled(batchRemoveBusy)

                        Button {
                            let visibleIds = visibleSelectedIds()
                            if let first = visibleIds.first {
                                pendingMoveVideoIds = visibleIds
                                Task { await loadMoveTargets(first) }
                            }
                        } label: {
                            Text("Move to…")
                                .font(.caption.weight(.semibold))
                                .lineLimit(1)
                                .minimumScaleFactor(0.82)
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(batchRemoveBusy)

                        Button {
                            Task { await flagVideos(visibleSelectedIds(), action: "new_actress") }
                        } label: {
                            Text("New actress")
                                .font(.caption.weight(.semibold))
                                .lineLimit(1)
                                .minimumScaleFactor(0.82)
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(batchRemoveBusy)
                    }
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(.ultraThinMaterial)
                .overlay(alignment: .top) {
                    Divider()
                }
            }
        }
        .navigationTitle(detail?.actress.display_name ?? "Actress")
        .navigationBarTitleDisplayMode(.inline)
        .confirmationDialog("Move to actress", isPresented: $showMovePicker, titleVisibility: .visible) {
            ForEach(moveTargets, id: \.actress_id) { target in
                Button("\(target.name) · \(String(format: "%.2f", target.score))") {
                    let ids = pendingMoveVideoIds.isEmpty ? Array(selectedVideoIds) : pendingMoveVideoIds
                    pendingMoveVideoIds = []
                    Task { await flagVideos(ids, action: "move", targetActressId: target.actress_id) }
                }
            }
            Button("Cancel", role: .cancel) {
                pendingMoveVideoIds = []
            }
        }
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

    @ViewBuilder
    private func actressListRowHeader(_ v: VideoDTO) -> some View {
        HStack(spacing: 10) {
            ZStack {
                VHotpotTheme.cinemaWell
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
                    .foregroundStyle(VHotpotTheme.primaryText)
                    .lineLimit(2)
                Text(v.filename)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                if let sim = v.centroid_sim {
                    Text("\(v.is_outlier == true ? "Outlier" : "Match") \(String(format: "%.2f", sim))")
                        .font(.caption2.weight(.medium).monospacedDigit())
                        .foregroundStyle(v.is_outlier == true ? VHotpotTheme.danger : VHotpotTheme.mutedSage)
                }
                if let why = v.group_rule_label {
                    Text(why)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
            Spacer(minLength: 0)
        }
        .contentShape(Rectangle())
    }

    private func loadDetail() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        detailSeq += 1
        let seq = detailSeq
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let res: ActressDetailResponse = try await client.request(
                path: "/api/actresses/\(actressId)",
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            guard !Task.isCancelled, seq == detailSeq, appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            self.detail = res
            pruneHiddenSelections()
        } catch {
            guard !Task.isCancelled, seq == detailSeq, appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func refreshThumbnails() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let body = try JSONSerialization.data(withJSONObject: ["actress_id": actressId, "blocking": false])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/thumbnails/refresh",
                method: "POST",
                body: body,
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusMessage = "Refreshing thumbnails. Locked thumbnails stay in place. Job Status shows refreshed, locked, and failed."
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusMessage = error.localizedDescription
            appState.handleAPIError(error)
        }
    }

    private func patchActress(_ dict: [String: Any]) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let body = try JSONSerialization.data(withJSONObject: dict)
            let res: ActressDetailResponse = try await client.request(
                path: "/api/actresses/\(actressId)",
                method: "PATCH",
                body: body,
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            detailSeq += 1 // Drop any older read still on its way.
            self.detail = res
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusMessage = error.localizedDescription
            appState.handleAPIError(error)
        }
    }

    private func toggleWatched(_ video: VideoDTO) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let body = try JSONSerialization.data(withJSONObject: ["watched": !video.watched])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/videos/\(video.id)",
                method: "PATCH",
                body: body,
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            await loadDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func separateSingleVideo(_ videoId: Int) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/actresses/\(actressId)/videos/\(videoId)/separate",
                method: "POST",
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            selectedVideoIds.remove(videoId)
            learningMessage = "Removed 1 video from this actress. The separation is saved. Run Auto Grouping to check for a better match."
            await loadDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusMessage = error.localizedDescription
            appState.handleAPIError(error)
        }
    }

    private func loadMoveTargets(_ videoId: Int) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let res: MoveTargetsResponse = try await client.request(
                path: "/api/actresses/\(actressId)/videos/\(videoId)/move-targets",
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            if res.items.isEmpty {
                pendingMoveVideoIds = []
                statusMessage = "No similar actress cards found to move to."
                return
            }
            moveTargets = res.items
            showMovePicker = true
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            pendingMoveVideoIds = []
            appState.handleAPIError(error)
        }
    }

    private func visibleSelectedIds() -> [Int] {
        guard let detail else { return Array(selectedVideoIds) }
        let outlierCount = detail.videos.filter { $0.is_outlier == true }.count
        let visible = (outliersOnly && outlierCount > 0) ? detail.videos.filter { $0.is_outlier == true } : detail.videos
        let visibleSet = Set(visible.map(\.id))
        return selectedVideoIds.filter { visibleSet.contains($0) }
    }

    private func pruneHiddenSelections() {
        selectedVideoIds = Set(visibleSelectedIds())
    }

    private func flagVideos(_ videoIds: [Int], action: String, targetActressId: Int? = nil) async {
        let ids = videoIds.filter { id in
            guard let detail else { return true }
            let outlierCount = detail.videos.filter { $0.is_outlier == true }.count
            if outliersOnly && outlierCount > 0 {
                return detail.videos.contains(where: { $0.id == id && $0.is_outlier == true })
            }
            return detail.videos.contains(where: { $0.id == id })
        }
        guard !ids.isEmpty, let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        batchRemoveBusy = true
        defer { batchRemoveBusy = false }
        do {
            var payload: [String: Any] = ["video_ids": ids, "action": action]
            if let targetActressId { payload["target_actress_id"] = targetActressId }
            let body = try JSONSerialization.data(withJSONObject: payload)
            let res: FlagVideosResponse = try await client.request(
                path: "/api/actresses/\(actressId)/videos/flag",
                method: "POST",
                body: body,
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            selectedVideoIds.removeAll()
            alsoLikelyWrong = res.also_likely_wrong ?? []
            learningMessage = res.label_counter_text ?? "Saved the correction. Run Auto Grouping to apply learning."
            await loadDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusMessage = error.localizedDescription
            appState.handleAPIError(error)
        }
    }

    private func flagFace(_ observationId: Int, action: String) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let body = try JSONSerialization.data(withJSONObject: ["action": action])
            let res: FlagVideosResponse = try await client.request(
                path: "/api/actresses/\(actressId)/faces/\(observationId)/flag",
                method: "POST",
                body: body,
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            alsoLikelyWrong = res.also_likely_wrong ?? []
            learningMessage = res.label_counter_text ?? "Moved the selected face."
            await loadDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func separateSelectedVideos() async {
        guard !selectedVideoIds.isEmpty, let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        batchRemoveBusy = true
        defer { batchRemoveBusy = false }
        let ids = visibleSelectedIds()
        do {
            let body = try JSONSerialization.data(withJSONObject: ["video_ids": ids])
            let res: BatchSeparateResponse = try await client.request(
                path: "/api/actresses/\(actressId)/videos/separate-batch",
                method: "POST",
                body: body,
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            selectedVideoIds.removeAll()
            isSelectingVideos = false
            let n = res.removed_count
            learningMessage = "Removed \(n) \(n == 1 ? "video" : "videos") from this actress. The separations are saved. Run Auto Grouping to check for better matches."
            await loadDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusMessage = error.localizedDescription
            appState.handleAPIError(error)
        }
    }

    private func runAutoGrouping() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let body = try JSONSerialization.data(withJSONObject: ["blocking": false])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/faces/auto-group",
                method: "POST",
                body: body,
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusMessage = "Auto Grouping started — monitor progress in Job Status."
            learningMessage = nil
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusMessage = error.localizedDescription
            appState.handleAPIError(error)
        }
    }
}
