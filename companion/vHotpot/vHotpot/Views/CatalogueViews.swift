import SwiftUI
import UIKit

/// Authenticated remote image loader using the pinned TLS session and profile/epoch headers.
/// Supports `.fit` (100% uncropped) and `.fill` (GeometryReader-bounded so grid cells never clip/overflow).
struct AuthenticatedRemoteImage: View {
    @EnvironmentObject private var appState: AppState
    let path: String?
    var contentMode: ContentMode = .fill
    var alignment: Alignment = .center
    var maxPixelSize: CGFloat? = 420
    var cacheVersion: Double? = nil
    @State private var uiImage: UIImage?

    private var activeImage: UIImage? {
        if let uiImage { return uiImage }
        guard let path, !path.isEmpty, let client = appState.apiClient else { return nil }
        return CompanionImageCache.shared.cachedMemoryImage(
            serverKey: client.serverCacheKey,
            profile: appState.activeProfile,
            path: path,
            maxPixelSize: maxPixelSize,
            cacheVersion: cacheVersion
        )
    }

    var body: some View {
        Group {
            if let img = activeImage {
                if contentMode == .fit {
                    Image(uiImage: img)
                        .resizable()
                        .scaledToFit()
                } else {
                    GeometryReader { geo in
                        Image(uiImage: img)
                            .resizable()
                            .scaledToFill()
                            .frame(width: geo.size.width, height: geo.size.height, alignment: alignment)
                            .clipped()
                    }
                }
            } else {
                ZStack {
                    Color(white: 0.13)
                    Image(systemName: "photo")
                        .foregroundStyle(.white.opacity(0.35))
                }
            }
        }
        .clipped()
        .task(id: "\(appState.activeProfile.rawValue):\(appState.sessionEpoch):\(path ?? ""):\(Int(maxPixelSize ?? 0)):\(cacheVersion ?? 0)") {
            guard let path, !path.isEmpty,
                  let client = appState.apiClient,
                  let tok = appState.sessionToken else {
                self.uiImage = nil
                return
            }
            if let cached = CompanionImageCache.shared.cachedMemoryImage(
                serverKey: client.serverCacheKey,
                profile: appState.activeProfile,
                path: path,
                maxPixelSize: maxPixelSize,
                cacheVersion: cacheVersion
            ) {
                self.uiImage = cached
                return
            }
            self.uiImage = nil
            if let img = await CompanionImageCache.shared.loadImage(
                client: client,
                path: path,
                sessionToken: tok,
                profile: appState.activeProfile,
                epoch: appState.sessionEpoch,
                maxPixelSize: maxPixelSize,
                cacheVersion: cacheVersion
            ), !Task.isCancelled {
                // A reused cell may already be showing another path or profile.
                self.uiImage = img
            }
        }
    }
}

private func formatDurationShort(_ sec: Double?) -> String {
    guard let sec, !sec.isNaN else { return "—" }
    let total = max(0, Int(sec.rounded()))
    let h = total / 3600
    let m = (total % 3600) / 60
    let s = total % 60
    if h > 0 { return String(format: "%d:%02d:%02d", h, m, s) }
    return String(format: "%d:%02d", m, s)
}

/// Width-aware grid column calculator matching PC React responsive grids on folded/unfolded Duo & iPad.
func companionVideoGridColumns(width: CGFloat, sizeMode: String) -> [GridItem] {
    let safeW = max(280, width)
    let count: Int
    let spacing: CGFloat
    switch sizeMode {
    case "small":
        spacing = 10
        count = max(2, Int((safeW - 20) / 182))
    case "large":
        spacing = 14
        count = (safeW < 640) ? 1 : max(2, Int((safeW - 28) / 400))
    default: // "medium"
        spacing = 12
        count = (safeW < 500) ? 1 : max(2, Int((safeW - 24) / 285))
    }
    return Array(repeating: GridItem(.flexible(), spacing: spacing), count: count)
}

func companionActressGridColumns(width: CGFloat, sizeMode: String) -> [GridItem] {
    let safeW = max(280, width)
    let count: Int
    let spacing: CGFloat
    switch sizeMode {
    case "small":
        spacing = 10
        count = (safeW < 390) ? 2 : max(3, Int((safeW - 20) / 120))
    case "large":
        spacing = 16
        count = (safeW < 500) ? 1 : max(2, Int((safeW - 28) / 245))
    default: // "medium"
        spacing = 14
        count = max(2, Int((safeW - 24) / 168))
    }
    return Array(repeating: GridItem(.flexible(), spacing: spacing), count: count)
}

struct WatchProgressBar: View {
    let fraction: Double

    var body: some View {
        GeometryReader { proxy in
            ZStack(alignment: .leading) {
                Rectangle().fill(Color.white.opacity(0.32))
                Rectangle()
                    .fill(VHotpotTheme.accent)
                    .frame(width: max(2, proxy.size.width * CGFloat(min(1, max(0, fraction)))))
            }
        }
        .frame(height: 3)
        .accessibilityHidden(true)
    }
}

/// Editorial Video Grid Card combining auto-fitted face thumbnail (left 58%) and
/// top-cropped screenshot sheet / still preview (right 42%) inside one grid square.
struct CompanionVideoGridCard: View {
    @EnvironmentObject private var appState: AppState
    let video: VideoDTO
    var sizeMode: String = "medium"
    let onMutated: () -> Void
    let onOpenSheetOrStill: (VideoDTO) -> Void
    let onPlay: (VideoDTO) -> Void
    let onToggleWatched: (VideoDTO) -> Void

    private var isSmall: Bool { sizeMode == "small" }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Side-by-side visual stage: Auto-fitted face thumbnail (left) + Top-cropped Screenshot Sheet (right)
            GeometryReader { geo in
                let leftW = max(0, geo.size.width * 0.58 - 1)
                let rightW = max(0, geo.size.width - leftW - 2)
                HStack(spacing: 2) {
                    NavigationLink(destination: CompanionVideoDetailView(video: video, onMutated: onMutated)) {
                        ZStack {
                            VHotpotTheme.cinemaWell
                            AuthenticatedRemoteImage(
                                path: video.thumbnail_rel.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" },
                                contentMode: .fit,
                                alignment: .center,
                                cacheVersion: video.updated_at
                            )
                            VStack {
                                HStack {
                                    if video.watched {
                                        Text("Watched")
                                            .font(VHotpotTheme.badgeFont)
                                            .lineLimit(1)
                                            .minimumScaleFactor(0.85)
                                            .padding(.horizontal, isSmall ? 5 : 7)
                                            .padding(.vertical, 2.5)
                                            .background(VHotpotTheme.accent.opacity(0.86))
                                            .foregroundStyle(.white)
                                            .clipShape(Capsule())
                                    }
                                    Spacer()
                                }
                                Spacer()
                                HStack {
                                    Spacer()
                                    Text(formatDurationShort(video.duration))
                                        .font(VHotpotTheme.numericBadgeFont)
                                        .lineLimit(1)
                                        .padding(.horizontal, isSmall ? 5 : 7)
                                        .padding(.vertical, 2.5)
                                        .background(.ultraThinMaterial, in: Capsule())
                                        .environment(\.colorScheme, .dark)
                                        .foregroundStyle(.white)
                                }
                            }
                            .padding(isSmall ? 5 : 7)
                        }
                        .frame(width: leftW, height: geo.size.height)
                        .overlay(alignment: .bottom) {
                            if let fraction = resumableWatchFraction(position: video.playback_position_sec, duration: video.duration) {
                                WatchProgressBar(fraction: fraction)
                            }
                        }
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)

                    if video.has_sheet || video.has_still {
                        Button {
                            onOpenSheetOrStill(video)
                        } label: {
                            rightVisualCell
                                .frame(width: rightW, height: geo.size.height)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    } else {
                        NavigationLink(destination: CompanionVideoDetailView(video: video, onMutated: onMutated)) {
                            rightVisualCell
                                .frame(width: rightW, height: geo.size.height)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
            .aspectRatio(sizeMode == "large" ? (16.0 / 7.0) : (sizeMode == "small" ? (16.0 / 7.2) : (16.0 / 6.4)), contentMode: .fit)
            .background(VHotpotTheme.cinemaWell)

            VStack(alignment: .leading, spacing: isSmall ? 3 : 5) {
                NavigationLink(destination: CompanionVideoDetailView(video: video, onMutated: onMutated)) {
                    VStack(alignment: .leading, spacing: isSmall ? 2 : 3) {
                        Text(video.title)
                            .font(isSmall ? .caption.weight(.semibold) : .subheadline.weight(.semibold))
                            .foregroundStyle(VHotpotTheme.primaryText)
                            .lineLimit(2)
                            .multilineTextAlignment(.leading)

                        Text(video.filename)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)

                HStack(spacing: isSmall ? 4 : 6) {
                    Text(video.res_bucket.uppercased())
                        .font(.caption2.weight(.medium))
                        .lineLimit(1)
                        .fixedSize(horizontal: true, vertical: false)
                        .padding(.horizontal, isSmall ? 5 : 7)
                        .padding(.vertical, 2)
                        .background(VHotpotTheme.chipFill)
                        .foregroundStyle(VHotpotTheme.mutedSage)
                        .clipShape(Capsule())

                    if !(isSmall && video.rating != nil) {
                        Text(video.ext.uppercased())
                            .font(.caption2.weight(.medium))
                            .lineLimit(1)
                            .fixedSize(horizontal: true, vertical: false)
                            .padding(.horizontal, isSmall ? 5 : 7)
                            .padding(.vertical, 2)
                            .background(VHotpotTheme.chipFill)
                            .foregroundStyle(VHotpotTheme.mutedSage)
                            .clipShape(Capsule())
                    }

                    if let r = video.rating {
                        Text(r)
                            .font(VHotpotTheme.badgeFont)
                            .lineLimit(1)
                            .fixedSize(horizontal: true, vertical: false)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(VHotpotTheme.accent.opacity(0.16))
                            .foregroundStyle(VHotpotTheme.accent)
                            .clipShape(Capsule())
                    }

                    if !isSmall, let act = video.primary_actress_name {
                        if let actId = video.primary_actress_id {
                            NavigationLink(destination: CompanionActressDetailView(actressId: actId, onMutated: onMutated)) {
                                Text(act)
                                    .font(.caption2.weight(.medium))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(VHotpotTheme.accentIris.opacity(0.14))
                                    .foregroundStyle(VHotpotTheme.primaryText)
                                    .clipShape(Capsule())
                                    .lineLimit(1)
                            }
                            .buttonStyle(.plain)
                            .layoutPriority(0)
                        } else {
                            Text(act)
                                .font(.caption2)
                                .foregroundStyle(VHotpotTheme.primaryText)
                                .lineLimit(1)
                                .layoutPriority(0)
                        }
                    }
                    Spacer(minLength: 0)

                    Button {
                        onPlay(video)
                    } label: {
                        Image(systemName: "play.fill")
                            .font(.caption)
                            .foregroundStyle(VHotpotTheme.accent)
                            .padding(isSmall ? 2 : 4)
                    }
                    .buttonStyle(.borderless)
                    .accessibilityLabel((video.playback_position_sec ?? 0) >= 5 ? "Resume video" : "Play video")

                    Button {
                        onToggleWatched(video)
                    } label: {
                        Image(systemName: video.watched ? "eye.fill" : "eye.slash")
                            .font(.caption)
                            .foregroundStyle(video.watched ? VHotpotTheme.accent : VHotpotTheme.mutedSage)
                            .padding(isSmall ? 2 : 4)
                    }
                    .buttonStyle(.borderless)
                    .accessibilityLabel(video.watched ? "Mark unwatched" : "Mark watched")
                }
            }
            .padding(isSmall ? 8 : 10)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
        .liquidGlassCard(cornerRadius: 18)
    }

    @ViewBuilder
    private var rightVisualCell: some View {
        ZStack {
            if video.has_sheet {
                let sheetThumbPath = video.sheet_preview_rel.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" }
                    ?? "/api/videos/\(video.id)/sheet-image?preview=1"
                AuthenticatedRemoteImage(
                    path: sheetThumbPath,
                    contentMode: .fill,
                    alignment: .top,
                    cacheVersion: video.updated_at
                )
            } else if video.has_still {
                AuthenticatedRemoteImage(
                    path: "/api/videos/\(video.id)/still-image",
                    contentMode: .fill,
                    alignment: .center,
                    cacheVersion: video.updated_at
                )
            } else {
                ZStack {
                    Color(white: 0.14)
                    VStack(spacing: 4) {
                        Image(systemName: "square.grid.2x2")
                            .font(.callout)
                        Text("No Sheet")
                            .font(.caption2)
                    }
                    .foregroundStyle(.white.opacity(0.45))
                }
            }
            VStack {
                Spacer()
                HStack {
                    Spacer()
                    Text(video.has_sheet ? "Sheet" : (video.has_still ? "Still" : "None"))
                        .font(VHotpotTheme.badgeFont)
                        .lineLimit(1)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2.5)
                        .background(.ultraThinMaterial, in: Capsule())
                        .environment(\.colorScheme, .dark)
                        .foregroundStyle(.white)
                }
            }
            .padding(6)
        }
    }
}

private struct CompanionGroupedVideoSection: Identifiable {
    let id: String
    let heading: String?
    let items: [VideoDTO]
}

struct CompanionVideosView: View {
    @EnvironmentObject private var appState: AppState
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Environment(\.verticalSizeClass) private var verticalSizeClass
    @AppStorage("vh_ios_videos_view") private var viewMode: String = "medium"

    @State private var showFilterSheet = false
    @State private var showSaveCollectionAlert = false
    @State private var collectionNameDraft = ""
    @State private var selectedSheetVideo: VideoDTO?
    @State private var selectedStillVideo: VideoDTO?
    @State private var selectedPlayVideo: VideoDTO?

    @State private var page = 1
    @State private var pageSize = 48
    @State private var totalPages = 1
    @State private var total = 0
    @State private var videos: [VideoDTO] = []
    @State private var facets: VideoFacetsDTO?
    @State private var sources: [SourceFolderDTO] = []
    @State private var searchTask: Task<Void, Never>?
    @State private var statusBanner: String?

    private var groupedSections: [CompanionGroupedVideoSection] {
        guard appState.videoFilters.groupByActress else {
            return [CompanionGroupedVideoSection(id: "all", heading: nil, items: videos)]
        }
        var order: [String] = []
        var buckets: [String: [VideoDTO]] = [:]
        for v in videos {
            let key = v.primary_actress_name ?? "Uncredited"
            if buckets[key] == nil {
                order.append(key)
                buckets[key] = []
            }
            buckets[key]?.append(v)
        }
        return order.map { key in
            CompanionGroupedVideoSection(id: key, heading: key, items: buckets[key] ?? [])
        }
    }

    private var activeFilterCount: Int {
        let f = appState.videoFilters
        var c = 0
        if f.sourceId != nil { c += 1 }
        if !f.keyword.isEmpty { c += 1 }
        if !f.ext.isEmpty { c += 1 }
        if !f.resolution.isEmpty { c += 1 }
        if f.uncredited || f.actressId != nil { c += 1 }
        if !f.watched.isEmpty { c += 1 }
        if !f.rating.isEmpty { c += 1 }
        if !f.durationMin.isEmpty || !f.durationMax.isEmpty { c += 1 }
        return c
    }

    var body: some View {
        VStack(spacing: 0) {
            VStack(spacing: 8) {
                HStack(spacing: 8) {
                    HStack {
                        Image(systemName: "magnifyingglass").foregroundStyle(VHotpotTheme.mutedSage)
                        TextField("Search filenames, titles, actresses, aliases…", text: $appState.videoFilters.q)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                            .onChange(of: appState.videoFilters.q) { _, _ in
                                page = 1
                            }
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(.ultraThinMaterial, in: Capsule())
                    .overlay(Capsule().strokeBorder(VHotpotTheme.outerStroke, lineWidth: 0.75))

                    Button {
                        showFilterSheet = true
                    } label: {
                        Label(activeFilterCount > 0 ? "Filter (\(activeFilterCount))" : "Filter", systemImage: "line.3.horizontal.decrease.circle")
                            .lineLimit(1)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .fixedSize(horizontal: true, vertical: false)
                    .tint(VHotpotTheme.accent)
                }

                if verticalSizeClass != .compact {
                    Picker("Layout", selection: $viewMode) {
                        Text("Small").tag("small")
                        Text("Medium").tag("medium")
                        Text("Large").tag("large")
                        Text("List").tag("list")
                    }
                    .pickerStyle(.segmented)
                    .tint(VHotpotTheme.accent)
                    .onAppear {
                        if viewMode == "grid" {
                            viewMode = "medium"
                        }
                    }

                    ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        Picker("Watch", selection: $appState.videoFilters.watched) {
                            Text("All").tag("")
                            Text("Unwatched").tag("unwatched")
                            Text("Watched").tag("watched")
                        }
                        .pickerStyle(.menu)
                        .onChange(of: appState.videoFilters.watched) { _, _ in page = 1; scheduleReload() }

                        Picker("Rating", selection: $appState.videoFilters.rating) {
                            Text("Any rating").tag("")
                            ForEach(VideoRating.allCases) { r in Text(r.rawValue).tag(r.rawValue) }
                            Text("Unrated").tag("unrated")
                        }
                        .pickerStyle(.menu)
                        .onChange(of: appState.videoFilters.rating) { _, _ in page = 1; scheduleReload() }

                        Button {
                            let turningOn = !(appState.videoFilters.continueWatching || appState.videoFilters.sortBy == "continue_watching")
                            appState.videoFilters.continueWatching = turningOn
                            appState.videoFilters.sortBy = turningOn ? "continue_watching" : "recent"
                            page = 1
                            scheduleReload()
                        } label: {
                            Text("Continue Watching")
                        }
                        .buttonStyle(.bordered)
                        .tint(appState.videoFilters.continueWatching ? VHotpotTheme.accent : VHotpotTheme.mutedSage)
                        .font(.caption)
                        .accessibilityIdentifier("continue-watching-toggle")

                        Picker("Sort", selection: $appState.videoFilters.sortBy) {
                            Text("Recent").tag("recent")
                            Text("Name").tag("name")
                            Text("Duration").tag("duration")
                            Text("Actress").tag("actress")
                            Text("Rating").tag("rating")
                            Text("Watched first").tag("watched_first")
                            Text("Unwatched first").tag("unwatched_first")
                            Text("Continue watching").tag("continue_watching")
                        }
                        .pickerStyle(.menu)
                        .onChange(of: appState.videoFilters.sortBy) { _, newValue in
                            appState.videoFilters.continueWatching = (newValue == "continue_watching")
                            page = 1
                            scheduleReload()
                        }

                        Button(appState.videoFilters.sortDir == "desc" ? "↓ Desc" : "↑ Asc") {
                            appState.videoFilters.sortDir = appState.videoFilters.sortDir == "desc" ? "asc" : "desc"
                            page = 1
                            scheduleReload()
                        }
                        .buttonStyle(.bordered)
                        .font(.caption)

                        Toggle("Group by Actress", isOn: $appState.videoFilters.groupByActress)
                            .toggleStyle(.button)
                            .font(.caption)
                            .tint(VHotpotTheme.accent)
                            .onChange(of: appState.videoFilters.groupByActress) { _, _ in page = 1; scheduleReload() }

                        Picker("Per Page", selection: $pageSize) {
                            ForEach([24, 48, 100, 200], id: \.self) { ps in Text("\(ps)/pg").tag(ps) }
                        }
                        .pickerStyle(.menu)
                        .onChange(of: pageSize) { _, _ in page = 1; scheduleReload() }
                    }
                }
                }
            }
            .padding(12)
            .liquidGlassHeaderBar()

            if !activeFilterChips.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(activeFilterChips, id: \.0) { label, clearAction in
                            Button(action: clearAction) {
                                HStack(spacing: 4) {
                                    Text(label)
                                    Image(systemName: "xmark")
                                        .font(.caption2.weight(.bold))
                                        .imageScale(.small)
                                }
                                .font(.caption2.weight(.medium))
                                .padding(.horizontal, 9)
                                .padding(.vertical, 4)
                                .background(VHotpotTheme.accent.opacity(0.14))
                                .foregroundStyle(VHotpotTheme.accent)
                                .clipShape(Capsule())
                            }
                            .buttonStyle(.plain)
                        }
                        Button("Clear all") {
                            appState.videoFilters = CompanionVideoFilters()
                            page = 1
                            scheduleReload()
                        }
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(VHotpotTheme.mutedSage)
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                }
                .background(.ultraThinMaterial)
            }

            if let banner = statusBanner {
                Text(banner)
                    .font(.caption)
                    .padding(8)
                    .frame(maxWidth: .infinity)
                    .background(VHotpotTheme.accent.opacity(0.12))
                    .foregroundStyle(VHotpotTheme.accent)
            }

            if viewMode == "list" {
                List {
                    if videos.isEmpty {
                        VStack(spacing: 10) {
                            Image(systemName: "film.stack")
                                .font(.largeTitle)
                                .foregroundStyle(VHotpotTheme.mutedSage)
                            Text("No videos match your current search or filters.")
                                .font(.subheadline)
                                .foregroundStyle(VHotpotTheme.mutedSage)
                                .multilineTextAlignment(.center)
                        }
                        .frame(maxWidth: .infinity, minHeight: 220)
                        .listRowBackground(Color.clear)
                    } else {
                        ForEach(groupedSections) { section in
                            if let heading = section.heading {
                                Section(heading) {
                                    ForEach(section.items) { v in
                                        videoListRow(v)
                                    }
                                }
                            } else {
                                ForEach(section.items) { v in
                                    videoListRow(v)
                                }
                            }
                        }
                    }

                    paginationRow
                }
                .listStyle(.plain)
                .scrollDismissesKeyboard(.interactively)
                .scrollContentBackground(.hidden)
                .background(LiquidGlassAmbientBackground())
                .refreshable { await loadVideos(forceSync: true) }
            } else {
                GeometryReader { geo in
                    ScrollView {
                        if videos.isEmpty {
                            VStack(spacing: 10) {
                                Image(systemName: "film.stack")
                                    .font(.largeTitle)
                                    .foregroundStyle(VHotpotTheme.mutedSage)
                                Text("No videos match your current search or filters.")
                                    .font(.subheadline)
                                    .foregroundStyle(VHotpotTheme.mutedSage)
                            }
                            .frame(maxWidth: .infinity, minHeight: 260)
                        } else {
                            let effectiveSize = viewMode == "small" ? "small" : (viewMode == "large" ? "large" : "medium")
                            let pad: CGFloat = effectiveSize == "small" ? 10 : 14
                            let gridCols = companionVideoGridColumns(width: geo.size.width - (pad * 2), sizeMode: effectiveSize)

                            LazyVStack(alignment: .leading, spacing: 18) {
                                ForEach(groupedSections) { section in
                                    if let heading = section.heading {
                                        Text(heading)
                                            .font(.title3.weight(.semibold))
                                            .foregroundStyle(VHotpotTheme.primaryText)
                                            .padding(.top, 4)
                                    }
                                    LazyVGrid(
                                        columns: gridCols,
                                        spacing: effectiveSize == "small" ? 10 : (effectiveSize == "large" ? 14 : 12)
                                    ) {
                                        ForEach(section.items) { v in
                                            CompanionVideoGridCard(
                                                video: v,
                                                sizeMode: effectiveSize,
                                                onMutated: { scheduleReload(forceSync: true) },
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
                            .padding(pad)

                            paginationRow
                                .padding(.horizontal, 16)
                                .padding(.bottom, 22)
                        }
                    }
                    .background(LiquidGlassAmbientBackground())
                    .refreshable { await loadVideos(forceSync: true) }
                }
            }
        }
        .navigationTitle("Videos")
        .navigationBarTitleDisplayMode(.inline)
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
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Menu {
                    Button {
                        collectionNameDraft = ""
                        showSaveCollectionAlert = true
                    } label: {
                        Label("Save Current Collection…", systemImage: "bookmark.fill")
                    }
                    if activeFilterCount > 0 || !appState.videoFilters.q.isEmpty {
                        Button("Reset Filters") {
                            appState.videoFilters = CompanionVideoFilters()
                            page = 1
                            scheduleReload()
                        }
                    }
                    Divider()
                    Button("Bulk-Generate Missing Stills") {
                        Task { await triggerPost("/api/stills/bulk-generate", notice: "Started bulk screenshot job on PC.") }
                    }
                    Button("Bulk-Generate Screenshot Sheets") {
                        Task { await triggerPost("/api/sheets/bulk-generate", notice: "Started bulk screenshot sheets job on PC.") }
                    }
                    if let pending = facets?.pending_tag_count, pending > 0 {
                        Button("Apply \(pending) Pending AI Keywords") {
                            Task { await triggerPost("/api/tags/bulk-apply", notice: "Applied eligible pending keywords.") }
                        }
                    }
                } label: {
                    Image(systemName: "ellipsis.circle")
                }
            }
        }
        .onChange(of: appState.syncStore.dataVersion) { _, _ in
            guard appState.syncStore.isHydrated, appState.syncStore.catalogueProfile == appState.activeProfile else { return }
            let local = appState.syncStore.queryVideos(filters: appState.videoFilters, page: page, pageSize: pageSize)
            if page > local.totalPages { page = local.totalPages }
            self.videos = local.items
            self.total = local.total
            self.totalPages = local.totalPages
            self.facets = appState.syncStore.facets
            if !appState.syncStore.sources.isEmpty {
                self.sources = appState.syncStore.sources
            }
        }
        .task(id: "\(appState.activeProfile.rawValue):\(appState.sessionEpoch):\(appState.videoFilters.q):\(appState.videoFilters.sourceId ?? -1):\(appState.videoFilters.keyword):\(appState.videoFilters.ext):\(appState.videoFilters.resolution):\(appState.videoFilters.actressId ?? -1):\(appState.videoFilters.uncredited):\(appState.videoFilters.watched):\(appState.videoFilters.rating):\(appState.videoFilters.sortBy):\(appState.videoFilters.sortDir):\(appState.videoFilters.durationMin):\(appState.videoFilters.durationMax):\(appState.videoFilters.continueWatching)") {
            if !appState.videoFilters.q.trimmingCharacters(in: .whitespaces).isEmpty {
                try? await Task.sleep(nanoseconds: 180_000_000)
                if Task.isCancelled { return }
            }
            await loadVideos()
        }
        .sheet(isPresented: $showFilterSheet) {
            NavigationStack {
                Form {
                    Section("Source & Media") {
                        Picker("Folder", selection: $appState.videoFilters.sourceId) {
                            Text("All Folders").tag(Int?.none)
                            ForEach(sources) { s in Text(s.name).tag(Int?.some(s.id)) }
                        }
                        Picker("Format", selection: $appState.videoFilters.ext) {
                            Text("All Formats").tag("")
                            ForEach(facets?.formats ?? [], id: \.self) { f in Text(f.uppercased()).tag(f) }
                        }
                        Picker("Resolution", selection: $appState.videoFilters.resolution) {
                            Text("All Resolutions").tag("")
                            Text("4K (2160p+)").tag("4k")
                            Text("1080p").tag("1080p")
                            Text("720p").tag("720p")
                            Text("SD").tag("sd")
                        }
                        TextField("Min duration (sec)", text: $appState.videoFilters.durationMin)
                            .keyboardType(.numberPad)
                            .accessibilityLabel("Minimum duration in seconds")
                        TextField("Max duration (sec)", text: $appState.videoFilters.durationMax)
                            .keyboardType(.numberPad)
                            .accessibilityLabel("Maximum duration in seconds")
                    }
                    Section("People & Keywords") {
                        Toggle("Uncredited only", isOn: $appState.videoFilters.uncredited)
                        if !appState.videoFilters.uncredited {
                            Picker("Actress", selection: $appState.videoFilters.actressId) {
                                Text("Any Actress").tag(Int?.none)
                                ForEach(facets?.actresses ?? []) { af in
                                    Text("\(af.display_name) (\(af.video_count))").tag(Int?.some(af.id))
                                }
                            }
                        }
                        Picker("Keyword", selection: $appState.videoFilters.keyword) {
                            Text("Any Keyword").tag("")
                            ForEach(facets?.keywords ?? []) { kf in
                                Text("\(kf.tag) (\(kf.count))").tag(kf.tag)
                            }
                        }
                    }
                    Section {
                        Button("Reset All Filters", role: .destructive) {
                            appState.videoFilters = CompanionVideoFilters()
                            page = 1
                            showFilterSheet = false
                            scheduleReload()
                        }
                    }
                }
                .navigationTitle("Catalogue Filters")
                .toolbar {
                    ToolbarItem(placement: .confirmationAction) {
                        Button("Done") {
                            page = 1
                            showFilterSheet = false
                            scheduleReload()
                        }
                    }
                }
            }
        }
        .alert("Save Collection", isPresented: $showSaveCollectionAlert) {
            TextField("Collection name", text: $collectionNameDraft)
            Button("Save") { Task { await saveCollection() } }
            Button("Cancel", role: .cancel) {}
        }
    }

    private var paginationRow: some View {
        HStack {
            Button("Previous") { if page > 1 { page -= 1; scheduleReload() } }
                .buttonStyle(.bordered)
                .disabled(page <= 1)
            Spacer()
            Text("Page \(page) of \(totalPages) (\(total))").font(.caption)
            Spacer()
            Button("Next") { if page < totalPages { page += 1; scheduleReload() } }
                .buttonStyle(.bordered)
                .disabled(page >= totalPages)
        }
    }

    private func scheduleReload(forceSync: Bool = false) {
        searchTask?.cancel()
        searchTask = Task { await loadVideos(forceSync: forceSync) }
    }

    private func loadVideos(forceSync: Bool = false) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        let f = appState.videoFilters

        // Fast path: 0ms local query from persistent delta-synced snapshot!
        if appState.syncStore.isHydrated && appState.syncStore.catalogueProfile == appState.activeProfile {
            let local = appState.syncStore.queryVideos(filters: f, page: page, pageSize: pageSize)
            if page > local.totalPages { page = local.totalPages }
            self.videos = local.items
            self.total = local.total
            self.totalPages = local.totalPages
            self.facets = appState.syncStore.facets
            if !appState.syncStore.sources.isEmpty {
                self.sources = appState.syncStore.sources
            }
            let prefItems = local.items.flatMap { v -> [(path: String, cacheVersion: Double?)] in
                var out: [(path: String, cacheVersion: Double?)] = []
                if let tr = v.thumbnail_rel { out.append(("/api/assets/\(appState.activeProfile.rawValue)/\(tr)", v.updated_at)) }
                if let sr = v.sheet_preview_rel { out.append(("/api/assets/\(appState.activeProfile.rawValue)/\(sr)", v.updated_at)) }
                return out
            }
            CompanionImageCache.shared.prefetch(
                client: client,
                items: prefItems,
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            if forceSync {
                if let authErr = await appState.syncStore.syncDelta(client: client, token: tok, profile: profile, epoch: epoch) {
                    appState.handleAPIError(authErr)
                    return
                }
                if appState.syncStore.isHydrated && appState.syncStore.catalogueProfile == appState.activeProfile {
                    let refreshed = appState.syncStore.queryVideos(filters: appState.videoFilters, page: page, pageSize: pageSize)
                    if page > refreshed.totalPages { page = refreshed.totalPages }
                    self.videos = refreshed.items
                    self.total = refreshed.total
                    self.totalPages = refreshed.totalPages
                    self.facets = appState.syncStore.facets
                    if !appState.syncStore.sources.isEmpty {
                        self.sources = appState.syncStore.sources
                    }
                }
            } else {
                // Quietly check for new PC changes in background at most every 15s during paging/filtering
                let shouldSync = appState.syncStore.lastSyncedAt.map { Date().timeIntervalSince($0) >= 15 } ?? true
                if shouldSync {
                    Task {
                        if let authErr = await appState.syncStore.syncDelta(client: client, token: tok, profile: profile, epoch: epoch) {
                            appState.handleAPIError(authErr)
                            return
                        }
                        if appState.syncStore.isHydrated && appState.syncStore.catalogueProfile == appState.activeProfile {
                            let refreshed = appState.syncStore.queryVideos(filters: appState.videoFilters, page: page, pageSize: pageSize)
                            if page > refreshed.totalPages { page = refreshed.totalPages }
                            self.videos = refreshed.items
                            self.total = refreshed.total
                            self.totalPages = refreshed.totalPages
                            self.facets = appState.syncStore.facets
                            if !appState.syncStore.sources.isEmpty {
                                self.sources = appState.syncStore.sources
                            }
                        }
                    }
                }
            }
            return
        }

        var comps = URLComponents()
        comps.path = "/api/videos"
        var qItems = [
            URLQueryItem(name: "page", value: "\(page)"),
            URLQueryItem(name: "page_size", value: "\(pageSize)"),
            URLQueryItem(name: "sort_by", value: f.sortBy),
            URLQueryItem(name: "sort_dir", value: f.sortDir),
            URLQueryItem(name: "group_by_actress", value: f.groupByActress ? "true" : "false")
        ]
        if !f.q.trimmingCharacters(in: .whitespaces).isEmpty { qItems.append(URLQueryItem(name: "q", value: f.q)) }
        if let sid = f.sourceId { qItems.append(URLQueryItem(name: "source_id", value: "\(sid)")) }
        if !f.keyword.isEmpty { qItems.append(URLQueryItem(name: "keyword", value: f.keyword)) }
        if !f.ext.isEmpty { qItems.append(URLQueryItem(name: "ext", value: f.ext)) }
        if !f.resolution.isEmpty { qItems.append(URLQueryItem(name: "resolution", value: f.resolution)) }
        if !f.durationMin.isEmpty { qItems.append(URLQueryItem(name: "duration_min", value: f.durationMin)) }
        if !f.durationMax.isEmpty { qItems.append(URLQueryItem(name: "duration_max", value: f.durationMax)) }
        if f.uncredited {
            qItems.append(URLQueryItem(name: "uncredited", value: "true"))
        } else if let aid = f.actressId {
            qItems.append(URLQueryItem(name: "actress_id", value: "\(aid)"))
        }
        if !f.watched.isEmpty { qItems.append(URLQueryItem(name: "watched", value: f.watched)) }
        if !f.rating.isEmpty { qItems.append(URLQueryItem(name: "rating", value: f.rating)) }
        if f.continueWatching || f.sortBy == "continue_watching" {
            qItems.append(URLQueryItem(name: "continue_watching", value: "true"))
        }
        comps.queryItems = qItems
        guard let reqPath = comps.string else { return }

        do {
            async let srcFetch: SourcesResponse? = try? client.request(
                path: "/api/sources", sessionToken: tok, profile: profile, epoch: epoch
            )
            let res: VideosPageResponse = try await client.request(
                path: reqPath, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            if Task.isCancelled { return }
            self.videos = res.items
            self.total = res.total
            self.totalPages = res.total_pages
            self.facets = res.facets
            if let s = await srcFetch { self.sources = s.sources }
            let prefItems = res.items.compactMap { v -> (path: String, cacheVersion: Double?)? in
                guard let tr = v.thumbnail_rel else { return nil }
                return ("/api/assets/\(appState.activeProfile.rawValue)/\(tr)", v.updated_at)
            }
            CompanionImageCache.shared.prefetch(
                client: client,
                items: prefItems,
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            if !Task.isCancelled { appState.handleAPIError(error) }
        }
    }

    private func saveCollection() async {
        let trimmed = collectionNameDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let payload: [String: Any] = [
                "name": trimmed,
                "filters": appState.videoFilters.toFilterDictionary()
            ]
            let body = try JSONSerialization.data(withJSONObject: payload)
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/collections", method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusBanner = "Saved collection \"\(trimmed)\"."
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private var activeFilterChips: [(String, () -> Void)] {
        let f = appState.videoFilters
        var chips: [(String, () -> Void)] = []
        if !f.q.trimmingCharacters(in: .whitespaces).isEmpty {
            chips.append(("Search: \(f.q)", { appState.videoFilters.q = ""; page = 1; scheduleReload() }))
        }
        if let sid = f.sourceId {
            let name = sources.first(where: { $0.id == sid })?.name ?? "Folder #\(sid)"
            chips.append(("Folder: \(name)", { appState.videoFilters.sourceId = nil; page = 1; scheduleReload() }))
        }
        if !f.keyword.isEmpty {
            chips.append(("Tag: \(f.keyword)", { appState.videoFilters.keyword = ""; page = 1; scheduleReload() }))
        }
        if !f.ext.isEmpty {
            chips.append(("Format: \(f.ext.uppercased())", { appState.videoFilters.ext = ""; page = 1; scheduleReload() }))
        }
        if !f.resolution.isEmpty {
            chips.append(("Res: \(f.resolution.uppercased())", { appState.videoFilters.resolution = ""; page = 1; scheduleReload() }))
        }
        if f.uncredited {
            chips.append(("Uncredited", { appState.videoFilters.uncredited = false; page = 1; scheduleReload() }))
        } else if let aid = f.actressId {
            let name = facets?.actresses?.first(where: { $0.id == aid })?.display_name ?? "Actress #\(aid)"
            chips.append(("Actress: \(name)", { appState.videoFilters.actressId = nil; page = 1; scheduleReload() }))
        }
        if !f.watched.isEmpty {
            chips.append((f.watched.capitalized, { appState.videoFilters.watched = ""; page = 1; scheduleReload() }))
        }
        if !f.rating.isEmpty {
            chips.append(("Rating: \(f.rating)", { appState.videoFilters.rating = ""; page = 1; scheduleReload() }))
        }
        if !f.durationMin.isEmpty || !f.durationMax.isEmpty {
            let minLabel = f.durationMin.isEmpty ? "0" : f.durationMin
            let maxLabel = f.durationMax.isEmpty ? "∞" : f.durationMax
            chips.append(("Duration: \(minLabel)s–\(maxLabel)s", {
                appState.videoFilters.durationMin = ""
                appState.videoFilters.durationMax = ""
                page = 1
                scheduleReload()
            }))
        }
        if f.continueWatching || f.sortBy == "continue_watching" {
            chips.append(("Continue Watching", {
                appState.videoFilters.continueWatching = false
                if appState.videoFilters.sortBy == "continue_watching" {
                    appState.videoFilters.sortBy = "recent"
                }
                page = 1
                scheduleReload()
            }))
        }
        return chips
    }

    @ViewBuilder
    private func videoListRow(_ v: VideoDTO) -> some View {
        NavigationLink(destination: CompanionVideoDetailView(video: v, onMutated: { scheduleReload(forceSync: true) })) {
            HStack(spacing: 10) {
                ZStack {
                    VHotpotTheme.cinemaWell
                    AuthenticatedRemoteImage(
                        path: v.thumbnail_rel.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" },
                        contentMode: .fit,
                        cacheVersion: v.updated_at
                    )
                }
                .frame(width: 98, height: 58)
                .overlay(alignment: .bottom) {
                    if let fraction = resumableWatchFraction(position: v.playback_position_sec, duration: v.duration) {
                        WatchProgressBar(fraction: fraction)
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))

                if horizontalSizeClass != .compact {
                    if v.has_sheet {
                        let sheetPath = v.sheet_preview_rel.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" }
                            ?? "/api/videos/\(v.id)/sheet-image?preview=1"
                        AuthenticatedRemoteImage(
                            path: sheetPath,
                            alignment: .top,
                            cacheVersion: v.updated_at
                        )
                        .frame(width: 62, height: 58)
                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    } else if v.has_still {
                        AuthenticatedRemoteImage(path: "/api/videos/\(v.id)/still-image", cacheVersion: v.updated_at)
                            .frame(width: 62, height: 58)
                            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    }
                }

                VStack(alignment: .leading, spacing: 3) {
                    Text(v.title)
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(VHotpotTheme.primaryText)
                        .lineLimit(2)
                    Text(v.filename)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    HStack(spacing: 6) {
                        Text(formatDurationShort(v.duration))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(VHotpotTheme.mutedSage)
                            .lineLimit(1)
                        Text(v.res_bucket.uppercased())
                            .font(.caption2)
                            .foregroundStyle(VHotpotTheme.mutedSage)
                            .lineLimit(1)
                        if let r = v.rating {
                            Text(r)
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(VHotpotTheme.accent)
                                .lineLimit(1)
                        }
                        if let act = v.primary_actress_name {
                            Text(act)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }
                    }
                }
            }
            .padding(.vertical, 3)
        }
        .listRowBackground(VHotpotTheme.cardSurface.opacity(0.65))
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
            await loadVideos(forceSync: true)
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func triggerPost(_ endpoint: String, notice: String) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let empty: [String: Any] = [:]
            let body = try JSONSerialization.data(withJSONObject: empty)
            let _: IgnoredJSONResponse = try await client.request(
                path: endpoint, method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusBanner = notice
            await loadVideos(forceSync: true)
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }
}

private struct CompanionActressPickerSheet: View {
    @EnvironmentObject private var appState: AppState
    @Environment(\.dismiss) private var dismiss

    let currentPrimaryId: Int?
    let currentPrimaryName: String?
    let castMatches: [CastMatchDTO]
    let onSelect: (Int?) -> Void

    @State private var query = ""
    @State private var results: [ActressDTO] = []
    @State private var isLoading = false

    private var pinnedOptions: [(id: Int, name: String, badge: String?)] {
        var seen = Set<Int>()
        var items: [(id: Int, name: String, badge: String?)] = []
        if let cid = currentPrimaryId {
            seen.insert(cid)
            items.append((cid, currentPrimaryName ?? "Unidentified #\(cid)", "Current"))
        }
        for cm in castMatches where !seen.contains(cm.actress_id) {
            seen.insert(cm.actress_id)
            items.append((cm.actress_id, cm.name, "Cast"))
        }
        return items
    }

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Button {
                        onSelect(nil)
                        dismiss()
                    } label: {
                        HStack {
                            Text("Uncredited")
                                .foregroundStyle(VHotpotTheme.primaryText)
                            Spacer()
                            if currentPrimaryId == nil {
                                Image(systemName: "checkmark").foregroundStyle(VHotpotTheme.accent)
                            }
                        }
                    }
                }

                if query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !pinnedOptions.isEmpty {
                    Section("Assigned & Cast") {
                        ForEach(pinnedOptions, id: \.id) { opt in
                            Button {
                                onSelect(opt.id)
                                dismiss()
                            } label: {
                                HStack {
                                    Text(opt.name).foregroundStyle(VHotpotTheme.primaryText)
                                    if let badge = opt.badge {
                                        Text(badge)
                                            .font(.caption2)
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(VHotpotTheme.accent.opacity(0.14))
                                            .foregroundStyle(VHotpotTheme.accent)
                                            .clipShape(Capsule())
                                    }
                                    Spacer()
                                    if currentPrimaryId == opt.id {
                                        Image(systemName: "checkmark").foregroundStyle(VHotpotTheme.accent)
                                    }
                                }
                            }
                        }
                    }
                }

                Section(query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "All Actresses" : "Matches") {
                    if isLoading && results.isEmpty {
                        HStack {
                            ProgressView()
                            Text("Searching actresses…").font(.caption).foregroundStyle(.secondary)
                        }
                    } else if results.isEmpty {
                        Text("No matching actresses found.").font(.caption).foregroundStyle(.secondary)
                    } else {
                        ForEach(results) { a in
                            Button {
                                onSelect(a.id)
                                dismiss()
                            } label: {
                                HStack {
                                    Text(a.display_name).foregroundStyle(VHotpotTheme.primaryText)
                                    Spacer()
                                    Text("\(a.video_count)").font(.caption).foregroundStyle(.secondary)
                                    if currentPrimaryId == a.id {
                                        Image(systemName: "checkmark").foregroundStyle(VHotpotTheme.accent)
                                    }
                                }
                            }
                        }
                    }
                }
            }
            .searchable(text: $query, prompt: "Search actresses by name or alias")
            .navigationTitle("Select Primary Actress")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
            }
            .task(id: query) {
                await searchActresses()
            }
        }
    }

    private func searchActresses() async {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        if appState.syncStore.isHydrated && appState.syncStore.catalogueProfile == appState.activeProfile && appState.syncStore.syncedActressCount > 0 {
            let local = appState.syncStore.queryActresses(
                q: trimmed,
                favoritesOnly: false,
                page: 1,
                pageSize: 100
            )
            self.results = local.items
        }
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        if !trimmed.isEmpty {
            try? await Task.sleep(nanoseconds: 180_000_000)
            if Task.isCancelled { return }
        }
        isLoading = true
        defer { isLoading = false }
        var comps = URLComponents()
        comps.path = "/api/actresses"
        var items = [
            URLQueryItem(name: "page", value: "1"),
            URLQueryItem(name: "page_size", value: "100"),
        ]
        if !trimmed.isEmpty {
            items.append(URLQueryItem(name: "q", value: trimmed))
        }
        comps.queryItems = items
        guard let reqPath = comps.string else { return }
        if let res: ActressesPageResponse = try? await client.request(
            path: reqPath,
            sessionToken: tok,
            profile: appState.activeProfile,
            epoch: appState.sessionEpoch
        ) {
            if !Task.isCancelled {
                self.results = res.items
            }
        }
    }
}

struct CompanionVideoDetailView: View {
    @EnvironmentObject private var appState: AppState
    @Environment(\.dismiss) private var dismiss
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @State var video: VideoDTO
    let onMutated: () -> Void

    @State private var newTagText = ""
    @State private var showPlayer = false
    @State private var showShare = false
    @State private var showSheetViewer = false
    @State private var showDeleteConfirm = false
    @State private var showPermanentDeleteAlert = false
    @State private var showRenameAlert = false
    @State private var titleDraft = ""
    @State private var showActressPicker = false
    @State private var statusNotice: String?
    @State private var busy = false
    @State private var fullDetailReady = false
    @State private var detailSeq = 0

    var body: some View {
        GeometryReader { detailGeo in
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                // Full-width uncropped hero thumbnail stage (object-fit / scaledToFit — zero horizontal cropping!)
                ZStack {
                    VHotpotTheme.cinemaWell
                    AuthenticatedRemoteImage(
                        path: video.thumbnail_rel.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" },
                        contentMode: .fit,
                        cacheVersion: video.updated_at
                    )
                    .frame(maxHeight: horizontalSizeClass == .regular ? 400 : 285)
                }
                .frame(maxWidth: .infinity)
                .frame(minHeight: 190)
                .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 20, style: .continuous)
                        .strokeBorder(VHotpotTheme.specularRim, lineWidth: 1)
                )
                .overlay(alignment: .bottomTrailing) {
                    Text("\(formatDurationShort(video.duration)) · \(video.res_bucket.uppercased())")
                        .font(VHotpotTheme.numericBadgeFont)
                        .lineLimit(1)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(.ultraThinMaterial, in: Capsule())
                        .environment(\.colorScheme, .dark)
                        .foregroundStyle(.white)
                        .padding(10)
                }
                .shadow(color: .black.opacity(0.18), radius: 14, x: 0, y: 6)

                VStack(alignment: .leading, spacing: 4) {
                    HStack(alignment: .top, spacing: 8) {
                        Text(video.title)
                            .font(VHotpotTheme.detailTitleFont)
                            .foregroundStyle(VHotpotTheme.primaryText)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Button {
                            titleDraft = video.title
                            showRenameAlert = true
                        } label: {
                            Image(systemName: "pencil")
                                .font(.body)
                                .foregroundStyle(VHotpotTheme.accent)
                                .padding(6)
                        }
                        .disabled(!fullDetailReady || busy)
                        .accessibilityLabel("Rename video title")
                    }

                    Text("PC file: \(video.path)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                // Play + Share placed side-by-side cleanly below the hero thumbnail
                HStack(spacing: 12) {
                    Button {
                        showPlayer = true
                    } label: {
                        Label((video.playback_position_sec ?? 0) >= 5 ? "Resume" : "Play", systemImage: "play.fill")
                            .fontWeight(.semibold)
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .buttonBorderShape(.capsule)
                    .tint(VHotpotTheme.accent)
                    .controlSize(.large)

                    Button {
                        showShare = true
                    } label: {
                        Label("Share", systemImage: "square.and.arrow.up")
                            .fontWeight(.semibold)
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .buttonBorderShape(.capsule)
                    .tint(VHotpotTheme.accent)
                    .controlSize(.large)
                }

                // Adaptive 2-column split only when detail pane actually has >=720pt width
                if detailGeo.size.width >= 720 {
                    HStack(alignment: .top, spacing: 16) {
                        VStack(alignment: .leading, spacing: 14) {
                            secondaryVisualsCard
                            thumbnailCandidatesCard
                        }
                        .frame(maxWidth: .infinity)

                        VStack(alignment: .leading, spacing: 14) {
                            watchAndRatingCard
                            actressCard
                            keywordsCard
                            technicalCard
                        }
                        .frame(maxWidth: 390)
                    }
                } else {
                    secondaryVisualsCard
                    thumbnailCandidatesCard
                    watchAndRatingCard
                    actressCard
                    keywordsCard
                    technicalCard
                }

                if let note = statusNotice {
                    Text(note)
                        .font(.footnote)
                        .foregroundStyle(VHotpotTheme.accent)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .liquidGlassCard(cornerRadius: 12)
                }

                // Delete Video on PC
                Button(role: .destructive) {
                    showDeleteConfirm = true
                } label: {
                    Label("Delete video", systemImage: "trash")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .padding(.top, 6)
            }
            .padding(16)
        }
        .scrollDismissesKeyboard(.interactively)
        }
        .background(LiquidGlassAmbientBackground())
        .navigationTitle("Video Details")
        .navigationBarTitleDisplayMode(.inline)
        .task(id: "\(video.id):\(appState.activeProfile.rawValue):\(appState.sessionEpoch)") {
            await loadFullDetail()
        }
        .fullScreenCover(isPresented: $showPlayer) {
            VideoPlayerSheetView(video: video)
        }
        .sheet(isPresented: $showShare) {
            ShareOriginalVideoView(video: video)
        }
        .fullScreenCover(isPresented: $showSheetViewer) {
            CompanionAuthenticatedImageViewerSheet(
                title: "\(video.title) — Sheet",
                imagePath: "/api/videos/\(video.id)/sheet-image",
                cacheVersion: video.updated_at
            )
        }
        .sheet(isPresented: $showActressPicker) {
            CompanionActressPickerSheet(
                currentPrimaryId: video.primary_actress_id,
                currentPrimaryName: video.primary_actress_name,
                castMatches: video.cast_matches ?? []
            ) { selectedId in
                Task { await moveActress(selectedId) }
            }
        }
        .alert("Rename Title", isPresented: $showRenameAlert) {
            TextField("Display title", text: $titleDraft)
            Button("Save") {
                let trimmed = titleDraft.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { return }
                Task { await patchVideo(["title": trimmed]) }
            }
            Button("Cancel", role: .cancel) {}
        }
        .confirmationDialog("Delete video on PC?", isPresented: $showDeleteConfirm, titleVisibility: .visible) {
            Button("Remove from catalogue only", role: .destructive) {
                Task { await deleteVideo(deleteFile: false, permanent: false) }
            }
            Button("Delete original file on PC (Recycle Bin)", role: .destructive) {
                Task { await deleteVideo(deleteFile: true, permanent: false) }
            }
            Button("Delete permanently on PC (cannot undo)", role: .destructive) {
                showPermanentDeleteAlert = true
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("PC path: \(video.path)")
        }
        .alert("Permanently Delete File?", isPresented: $showPermanentDeleteAlert) {
            Button("Delete Permanently", role: .destructive) {
                Task { await deleteVideo(deleteFile: true, permanent: true) }
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("This bypasses the Windows Recycle Bin and cannot be undone.\n\n\(video.path)")
        }
    }

    private var isFolderSheet: Bool {
        guard let sp = video.sheet_path, !sp.isEmpty else { return false }
        let vp = video.path.replacingOccurrences(of: "\\", with: "/")
        let spn = sp.replacingOccurrences(of: "\\", with: "/")
        guard let slash = vp.lastIndex(of: "/") else { return false }
        let dir = String(vp[..<slash]).lowercased()
        return spn.lowercased().hasPrefix(dir + "/")
    }

    private func fileBasename(_ p: String) -> String {
        let norm = p.replacingOccurrences(of: "\\", with: "/")
        return norm.split(separator: "/").last.map(String.init) ?? p
    }

    private var secondaryVisualsCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Screenshot Sheet")
                    .font(.headline)
                    .foregroundStyle(VHotpotTheme.primaryText)
                if video.has_sheet {
                    Text(isFolderSheet ? "Folder" : "Generated")
                        .font(.caption2.weight(.semibold))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(VHotpotTheme.accent.opacity(0.14))
                        .foregroundStyle(VHotpotTheme.accent)
                        .clipShape(Capsule())
                }
                Spacer()
                Button {
                    Task { await resyncFolderMedia() }
                } label: {
                    Label("Rescan", systemImage: "arrow.triangle.2.circlepath")
                        .font(.caption2)
                        .lineLimit(1)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .fixedSize(horizontal: true, vertical: false)
                .disabled(busy)
            }

            if video.has_sheet {
                Button { showSheetViewer = true } label: {
                    AuthenticatedRemoteImage(
                        path: "/api/videos/\(video.id)/sheet-image",
                        contentMode: .fit,
                        alignment: .top,
                        maxPixelSize: nil,
                        cacheVersion: video.updated_at
                    )
                    .frame(maxWidth: .infinity)
                    .frame(maxHeight: 420)
                    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                }
                if let sp = video.sheet_path, isFolderSheet {
                    Text(fileBasename(sp))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            } else {
                ZStack {
                    Color(white: 0.14)
                    Text("No Sheet").font(.caption2).foregroundStyle(.white.opacity(0.55))
                }
                .frame(height: 168)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            }
            HStack(spacing: 6) {
                Button(video.has_sheet ? "Regenerate sheet" : "Generate sheet") { Task { await generateSheet() } }
                    .buttonStyle(.bordered)
                    .font(.caption2)
                    .disabled(busy)
                if let meta = video.sheet_meta {
                    Text("\(meta.panel_count) panels")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 18)
    }

    private var thumbnailCandidatesCard: some View {
        let cands = video.thumbnail_candidates ?? []
        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Text("Thumbnails (\(cands.count))")
                    .font(.headline)
                    .foregroundStyle(VHotpotTheme.primaryText)
                    .lineLimit(1)
                Spacer()
                if video.thumbnail_locked == true {
                    Button("Unlock") {
                        Task { await unlockAutoThumbnail() }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .lineLimit(1)
                    .fixedSize(horizontal: true, vertical: false)
                    .tint(VHotpotTheme.accent)
                    .font(.caption)
                    .disabled(busy)
                }
                Button(video.thumbnail_search_exhausted == true ? "Exhausted" : "Find Better") {
                    Task { await findBetterThumbs() }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
                .tint(VHotpotTheme.accent)
                .font(.caption)
                .disabled(busy || video.thumbnail_search_exhausted == true)
            }
            if cands.isEmpty {
                Text("No face thumbnail candidates yet. Tap Find Better to sample unexplored positions.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(cands) { c in
                            Button {
                                Task { await selectCandidate(c.id) }
                            } label: {
                                VStack(spacing: 3) {
                                    AuthenticatedRemoteImage(
                                        path: "/api/assets/\(appState.activeProfile.rawValue)/\(c.asset_rel)"
                                    )
                                    .frame(width: 96, height: 56)
                                    .background(VHotpotTheme.cinemaWell)
                                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                                            .stroke(c.is_selected == 1 ? VHotpotTheme.accent : VHotpotTheme.outerStroke, lineWidth: c.is_selected == 1 ? 2.5 : 0.75)
                                    )
                                    Text(formatDurationShort(c.timestamp_sec))
                                        .font(.caption2)
                                        .foregroundStyle(VHotpotTheme.mutedSage)
                                }
                            }
                        }
                    }
                }
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 18)
    }

    private var watchAndRatingCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Button(video.watched ? "Watched ✓" : "Mark Watched") {
                    Task { await patchVideo(["watched": !video.watched]) }
                }
                .buttonStyle(.bordered)
                .tint(VHotpotTheme.accent)
                .disabled(!fullDetailReady || busy)
                Spacer()
                Button("Re-analyze tags") {
                    Task { await reanalyzeTags() }
                }
                .buttonStyle(.bordered)
                .tint(VHotpotTheme.accent)
                .disabled(busy)
            }

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(VideoRating.allCases) { r in
                        Button(r.rawValue) {
                            let val: Any = (video.rating == r.rawValue) ? NSNull() : r.rawValue
                            Task { await patchVideo(["rating": val]) }
                        }
                        .buttonStyle(.bordered)
                        .tint(video.rating == r.rawValue ? VHotpotTheme.accent : .secondary)
                        .disabled(!fullDetailReady || busy)
                    }
                    Button("Unrated") {
                        Task { await patchVideo(["rating": NSNull()]) }
                    }
                    .buttonStyle(.bordered)
                    .disabled(!fullDetailReady || busy)
                }
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 18)
    }

    private var actressCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Primary Actress & Cast").font(.headline).foregroundStyle(VHotpotTheme.primaryText)
            Button {
                showActressPicker = true
            } label: {
                HStack {
                    Text(video.primary_actress_name ?? "Uncredited")
                        .foregroundStyle(VHotpotTheme.primaryText)
                    Spacer()
                    Label("Search", systemImage: "magnifyingglass")
                        .font(.caption)
                        .foregroundStyle(VHotpotTheme.accent)
                }
                .padding(10)
                .background(VHotpotTheme.chipFill)
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            }
            .disabled(!fullDetailReady || busy)
            if let cast = video.cast_matches, !cast.isEmpty {
                ForEach(cast) { cm in
                    NavigationLink(destination: CompanionActressDetailView(actressId: cm.actress_id, onMutated: {
                        onMutated()
                        Task { await loadFullDetail() }
                    })) {
                        HStack {
                            Image(systemName: "person.crop.circle")
                            Text(cm.name).fontWeight(cm.is_primary ? .semibold : .regular)
                            if cm.is_primary {
                                Text("Primary").font(.caption2).padding(.horizontal, 6).padding(.vertical, 2)
                                    .background(VHotpotTheme.accent.opacity(0.16)).foregroundStyle(VHotpotTheme.accent).clipShape(Capsule())
                            }
                            Spacer()
                            Text("\(cm.observation_count) hits").font(.caption2).foregroundStyle(.secondary)
                        }
                        .font(.caption)
                        .foregroundStyle(VHotpotTheme.primaryText)
                    }
                }
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 18)
    }

    private var keywordsCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Keywords").font(.headline).foregroundStyle(VHotpotTheme.primaryText)
            if !video.analyzed_models_used.isEmpty {
                Text("Last analyzed with: \(video.analyzed_models_used.joined(separator: " → "))")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            if video.tags.isEmpty {
                Text("No keywords applied yet.").font(.caption).foregroundStyle(.secondary)
            } else {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(video.tags) { t in
                            Button {
                                Task { await removeOrRejectTag(t.tag) }
                            } label: {
                                HStack(spacing: 4) {
                                    Text("\(t.tag) (\(t.source))")
                                    Image(systemName: "xmark.circle").font(.caption2)
                                }
                                .font(.caption)
                                .padding(.horizontal, 9)
                                .padding(.vertical, 5)
                                .background(t.source == "manual" ? VHotpotTheme.accent.opacity(0.16) : VHotpotTheme.chipFill)
                                .foregroundStyle(VHotpotTheme.primaryText)
                                .clipShape(Capsule())
                            }
                            .disabled(!fullDetailReady || busy)
                        }
                    }
                }
            }
            HStack {
                TextField("Add manual keyword…", text: $newTagText)
                    .textFieldStyle(.roundedBorder)
                Button("Add") { Task { await addManualTag() } }
                    .buttonStyle(.bordered)
                    .tint(VHotpotTheme.accent)
                    .disabled(!fullDetailReady || busy || newTagText.trimmingCharacters(in: .whitespaces).isEmpty)
            }
            if let rej = video.rejected_tags, !rej.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        Text("Rejected:").font(.caption2).foregroundStyle(.secondary)
                        ForEach(rej, id: \.self) { rt in
                            Button("↺ \(rt)") { Task { await restoreRejectedTag(rt) } }
                                .font(.caption2)
                                .buttonStyle(.bordered)
                        }
                    }
                }
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 18)
    }

    private var technicalCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Technical Info").font(.headline).foregroundStyle(VHotpotTheme.primaryText)
            Text("Resolution: \(video.width ?? 0)×\(video.height ?? 0) (\(video.res_bucket.uppercased())) · Duration: \(formatDurationShort(video.duration))")
            Text("Format: \(video.ext.uppercased()) · Size: \(ByteCountFormatter.string(fromByteCount: video.size_bytes, countStyle: .file))")
            Text("Frame Rate: \(video.fps.map { String(format: "%.2f fps", $0) } ?? "—") · Bitrate: \(video.bitrate.map { String(format: "%.2f Mbps", Double($0) / 1_000_000.0) } ?? "—")")
            Text("Codecs: \(video.video_codec ?? "—") / \(video.audio_codec ?? "—")")
        }
        .font(.caption)
        .foregroundStyle(VHotpotTheme.mutedSage)
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .liquidGlassCard(cornerRadius: 18)
    }

    private func evictVideoMediaCache() {
        guard let client = appState.apiClient else { return }
        let sk = client.serverCacheKey
        let prof = appState.activeProfile
        CompanionImageCache.shared.evict(serverKey: sk, profile: prof, path: "/api/videos/\(video.id)/still-image")
        CompanionImageCache.shared.evict(serverKey: sk, profile: prof, path: "/api/videos/\(video.id)/sheet-image?preview=1")
        CompanionImageCache.shared.evict(serverKey: sk, profile: prof, path: "/api/videos/\(video.id)/sheet-image")
        if let prev = video.sheet_preview_rel, !prev.isEmpty {
            CompanionImageCache.shared.evict(serverKey: sk, profile: prof, path: "/api/assets/\(prof.rawValue)/\(prev)")
        }
    }

    private func loadFullDetail() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        detailSeq += 1
        let seq = detailSeq
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        let videoId = video.id
        do {
            let det: VideoDetailResponse = try await client.request(
                path: "/api/videos/\(videoId)", sessionToken: tok, profile: profile, epoch: epoch
            )
            guard !Task.isCancelled, seq == detailSeq, appState.activeProfile == profile, appState.sessionEpoch == epoch, video.id == videoId else { return }
            self.video = det.video
            self.fullDetailReady = true
        } catch {
            guard !Task.isCancelled, seq == detailSeq, appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func patchVideo(_ dict: [String: Any]) async {
        guard !busy, let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        let videoId = video.id
        busy = true
        defer { busy = false }
        do {
            let body = try JSONSerialization.data(withJSONObject: dict)
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/videos/\(videoId)", method: "PATCH", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch, video.id == videoId else { return }
            await loadFullDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func reanalyzeTags() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        busy = true
        defer { busy = false }
        do {
            struct ReResp: Decodable, Sendable { let models_used: [String] }
            let res: ReResp = try await client.request(
                path: "/api/videos/\(video.id)/reanalyze-tags", method: "POST", sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusNotice = "Re-analyzed using \(res.models_used.joined(separator: " → "))."
            await loadFullDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
            statusNotice = error.localizedDescription
        }
    }

    private func findBetterThumbs() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        busy = true
        defer { busy = false }
        do {
            struct ThumbRes: Decodable, Sendable { let added_candidates: Int; let exhausted: Bool; let message: String? }
            let res: ThumbRes = try await client.request(
                path: "/api/videos/\(video.id)/thumbnails/find-better", method: "POST", sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusNotice = res.exhausted ? (res.message ?? "Timeline search exhausted.") : "Added \(res.added_candidates) new face candidates."
            await loadFullDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
            statusNotice = error.localizedDescription
        }
    }

    private func selectCandidate(_ cid: Int) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let body = try JSONSerialization.data(withJSONObject: ["candidate_id": cid])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/videos/\(video.id)/thumbnails/select", method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusNotice = "Thumbnail updated."
            await loadFullDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
            statusNotice = error.localizedDescription
        }
    }

    private func unlockAutoThumbnail() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        busy = true
        defer { busy = false }
        do {
            let body = try JSONSerialization.data(withJSONObject: ["unlock": true])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/videos/\(video.id)/thumbnails/select", method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusNotice = "Automatic thumbnail selection unlocked."
            await loadFullDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
            statusNotice = error.localizedDescription
        }
    }

    private func resyncFolderMedia() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        busy = true
        defer { busy = false }
        do {
            let empty: [String: Any] = [:]
            let body = try JSONSerialization.data(withJSONObject: empty)
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/videos/\(video.id)/sidecars/resync",
                method: "POST",
                body: body,
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            evictVideoMediaCache()
            statusNotice = "Rescanned video folder for screenshot sheets."
            await loadFullDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
            statusNotice = error.localizedDescription
        }
    }

    private func generateSheet() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        busy = true
        defer { busy = false }
        do {
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/videos/\(video.id)/sheet/generate", method: "POST", sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            evictVideoMediaCache()
            statusNotice = "Screenshot sheet generated."
            await loadFullDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
            statusNotice = error.localizedDescription
        }
    }

    private func moveActress(_ targetId: Int?) async {
        // List rows can lack the actress, so wait for the full record before replacing it.
        guard fullDetailReady, !busy, let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        busy = true
        defer { busy = false }
        do {
            var payload: [String: Any] = ["separate_from_current": true]
            payload["target_actress_id"] = targetId.map { $0 as Any } ?? NSNull()
            let body = try JSONSerialization.data(withJSONObject: payload)
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/videos/\(video.id)/move-actress", method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            await loadFullDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
            statusNotice = error.localizedDescription
        }
    }

    private func addManualTag() async {
        let trimmed = newTagText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard fullDetailReady, !busy, !trimmed.isEmpty, let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        let videoId = video.id
        do {
            let body = try JSONSerialization.data(withJSONObject: ["tag": trimmed])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/videos/\(videoId)/tags", method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch, video.id == videoId else { return }
            newTagText = ""
            await loadFullDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
            statusNotice = error.localizedDescription
        }
    }

    private func queryEncodedTag(_ tag: String) -> String {
        var allowed = CharacterSet.urlQueryAllowed
        allowed.remove(charactersIn: "&=+#/?")
        return tag.addingPercentEncoding(withAllowedCharacters: allowed) ?? tag
    }

    private func removeOrRejectTag(_ tag: String) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        let enc = queryEncodedTag(tag)
        do {
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/videos/\(video.id)/tags?tag=\(enc)", method: "DELETE", sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            await loadFullDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
            statusNotice = error.localizedDescription
        }
    }

    private func restoreRejectedTag(_ tag: String) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        let enc = queryEncodedTag(tag)
        do {
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/videos/\(video.id)/tags/restore?tag=\(enc)", method: "POST", sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusNotice = "Restored keyword \"\(tag)\"."
            await loadFullDetail()
            onMutated()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
            statusNotice = error.localizedDescription
        }
    }

    private func deleteVideo(deleteFile: Bool, permanent: Bool) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let payload: [String: Any] = [
                "video_id": video.id,
                "delete_original_file": deleteFile,
                "permanent": permanent,
                "confirmed": true
            ]
            let body = try JSONSerialization.data(withJSONObject: payload)
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/files/delete-video", method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            evictVideoMediaCache()
            if let authErr = await appState.syncStore.syncDelta(client: client, token: tok, profile: profile, epoch: epoch) {
                appState.handleAPIError(authErr)
            }
            onMutated()
            dismiss()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
            statusNotice = error.localizedDescription
        }
    }
}

struct CompanionActressesView: View {
    @EnvironmentObject private var appState: AppState
    @AppStorage("vh_ios_actresses_view") private var viewMode: String = "medium"

    @State private var actresses: [ActressDTO] = []
    @State private var sources: [SourceFolderDTO] = []
    @State private var searchQuery = ""
    @State private var favoritesOnly = false
    @State private var namedFilter: String = "all"
    @State private var sortBy: String = "videos"
    @State private var page = 1
    @State private var pageSize = 48
    @State private var totalPages = 1
    @State private var total = 0
    @State private var mergeSelectedIds: [Int] = []
    @State private var pendingMergeIds: [Int] = []
    @State private var mergeBusy = false
    @State private var showMergeConfirm = false
    @State private var suggestedMerges: [SuggestedMergeDTO] = []
    @State private var showReviewSheet = false
    @State private var reviewIndex = 0
    @State private var reviewResolveBusy = false
    @State private var reviewRequest = 0
    @State private var pendingTotal = 0
    @State private var skippedTotal = 0
    @State private var reviewingSkipped = false
    @State private var reviewPage = 1
    @State private var reviewPages = 1
    @State private var reviewLoadFailed = false
    @State private var reviewLoading = false
    @State private var namedReview: SuggestedMergeDTO?
    @State private var reviewActiveCropA: String?
    @State private var reviewActiveCropB: String?
    @State private var splitActressId: Int?
    @State private var splitPreview: SplitPreviewResponse?
    @State private var showSplitSheet = false
    @State private var splitBusy = false
    @State private var pendingPartlySame: SuggestedMergeDTO?
    @State private var splitProfile: CompanionProfile = .default
    @State private var splitEpoch: Int = 1
    @State private var reviewCount = 0
    @State private var reviewMergedCount = 0
    @State private var reviewDifferentCount = 0
    @State private var reviewSkippedCount = 0
    @State private var lastReviewHistoryID: Int?
    @State private var renamingActress: ActressDTO?
    @State private var renameDraft = ""
    @State private var notice: String?
    @State private var searchTask: Task<Void, Never>?

    var body: some View {
        VStack(spacing: 0) {
            VStack(spacing: 8) {
                HStack(spacing: 8) {
                    Text("\(total) groups")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(VHotpotTheme.mutedSage)
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    if pendingTotal + skippedTotal > 0 || reviewLoadFailed {
                        Button {
                            reviewIndex = 0
                            reviewActiveCropA = nil
                            reviewActiveCropB = nil
                            reviewCount = 0
                            reviewMergedCount = 0
                            reviewDifferentCount = 0
                            reviewSkippedCount = 0
                            reviewingSkipped = pendingTotal == 0 && skippedTotal > 0
                            reviewPage = 1
                            reviewLoading = true
                            showReviewSheet = true
                            Task { await loadSuggestedMerges() }
                        } label: {
                            Label(reviewLoadFailed ? "Reload Reviews" : "Review (\(pendingTotal + skippedTotal))", systemImage: "person.2.crop.square.stack")
                                .lineLimit(1)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .fixedSize(horizontal: true, vertical: false)
                        .buttonBorderShape(.capsule)
                        .tint(VHotpotTheme.accent)
                        .font(.caption)
                    }
                }

                if !mergeSelectedIds.isEmpty {
                    HStack(spacing: 8) {
                        Button("Merge selected (\(mergeSelectedIds.count)/2)") {
                            pendingMergeIds = mergeSelectedIds
                            showMergeConfirm = true
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                        .lineLimit(1)
                        .buttonBorderShape(.capsule)
                        .tint(VHotpotTheme.accent)
                        .font(.caption)
                        .disabled(mergeSelectedIds.count != 2 || mergeBusy)

                        Spacer()

                        Button("Clear") {
                            mergeSelectedIds.removeAll()
                        }
                        .font(.caption)
                        .foregroundStyle(VHotpotTheme.mutedSage)
                    }
                }

                HStack(spacing: 8) {
                    HStack {
                        Image(systemName: "magnifyingglass").foregroundStyle(VHotpotTheme.mutedSage)
                        TextField("Filter actresses or aliases…", text: $searchQuery)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                            .onChange(of: searchQuery) { _, newValue in
                                page = 1
                                searchTask?.cancel()
                                if newValue.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                                    searchTask = Task { await load() }
                                } else {
                                    searchTask = Task {
                                        try? await Task.sleep(for: .milliseconds(180))
                                        guard !Task.isCancelled else { return }
                                        await load()
                                    }
                                }
                            }
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(.ultraThinMaterial, in: Capsule())
                    .overlay(Capsule().strokeBorder(VHotpotTheme.outerStroke, lineWidth: 0.75))

                    Toggle(isOn: $favoritesOnly) {
                        Label("Favs", systemImage: favoritesOnly ? "heart.fill" : "heart")
                            .lineLimit(1)
                    }
                    .toggleStyle(.button)
                    .controlSize(.small)
                    .fixedSize(horizontal: true, vertical: false)
                    .font(.caption)
                    .tint(favoritesOnly ? VHotpotTheme.favoriteRose : VHotpotTheme.accent)
                    .onChange(of: favoritesOnly) { _, _ in page = 1; Task { await load() } }
                    .onChange(of: appState.hideMaleCostarGroups) { _, _ in page = 1; Task { await load() } }
                }

                HStack(spacing: 8) {
                    Picker("Group Filter", selection: $namedFilter) {
                        Text("All groups").tag("all")
                        Text("Named only").tag("named")
                        Text("Unnamed only").tag("unnamed")
                    }
                    .pickerStyle(.menu)
                    .onChange(of: namedFilter) { _, _ in page = 1; Task { await load() } }

                    Picker("Sort", selection: $sortBy) {
                        Text("Most videos").tag("videos")
                        Text("Name (A–Z)").tag("name")
                        Text("Recently updated").tag("recent")
                    }
                    .pickerStyle(.menu)
                    .onChange(of: sortBy) { _, _ in page = 1; Task { await load() } }

                    Spacer(minLength: 0)

                    Picker("Per Page", selection: $pageSize) {
                        ForEach([24, 48, 100, 200], id: \.self) { ps in Text("\(ps)/pg").tag(ps) }
                    }
                    .pickerStyle(.menu)
                    .onChange(of: pageSize) { _, _ in page = 1; Task { await load() } }
                }
                .font(.caption)

                Picker("Layout", selection: $viewMode) {
                    Text("Small").tag("small")
                    Text("Medium").tag("medium")
                    Text("Large").tag("large")
                    Text("List").tag("list")
                }
                .pickerStyle(.segmented)
                .tint(VHotpotTheme.accent)
                .onAppear {
                    if viewMode == "grid" {
                        viewMode = "medium"
                    }
                }
            }
            .padding(12)
            .liquidGlassHeaderBar()

            if let notice {
                Text(notice)
                    .font(.caption)
                    .padding(8)
                    .frame(maxWidth: .infinity)
                    .background(VHotpotTheme.accent.opacity(0.12))
                    .foregroundStyle(VHotpotTheme.accent)
            }

            if viewMode == "list" {
                List {
                    ForEach(actresses) { a in
                        actressRow(a, isSelectedForMerge: mergeSelectedIds.contains(a.id))
                    }
                    actressPaginationRow
                }
                .listStyle(.plain)
                .scrollContentBackground(.hidden)
                .background(LiquidGlassAmbientBackground())
                .refreshable { await load(forceSync: true) }
            } else {
                GeometryReader { geo in
                    ScrollView {
                        let effectiveSize = viewMode == "small" ? "small" : (viewMode == "large" ? "large" : "medium")
                        let pad: CGFloat = effectiveSize == "small" ? 10 : 14
                        let cols = companionActressGridColumns(width: geo.size.width - (pad * 2), sizeMode: effectiveSize)
                        LazyVGrid(
                            columns: cols,
                            spacing: effectiveSize == "small" ? 10 : (effectiveSize == "large" ? 16 : 14)
                        ) {
                            ForEach(actresses) { a in
                                let selected = mergeSelectedIds.contains(a.id)
                                actressGridCard(a, sizeMode: effectiveSize, isSelectedForMerge: selected)
                            }
                        }
                        .padding(pad)

                        actressPaginationRow
                            .padding(.horizontal, 16)
                            .padding(.bottom, 22)
                    }
                    .background(LiquidGlassAmbientBackground())
                    .refreshable { await load(forceSync: true) }
                }
            }
        }
        .navigationTitle("Actresses")
        .navigationBarTitleDisplayMode(.inline)
        .alert("Rename Actress", isPresented: Binding(
            get: { renamingActress != nil },
            set: { if !$0 { renamingActress = nil } }
        )) {
            TextField("Canonical name", text: $renameDraft)
            Button("Save") {
                if let target = renamingActress {
                    let trimmed = renameDraft
                    renamingActress = nil
                    Task { await renameActress(target.id, name: trimmed) }
                }
            }
            Button("Cancel", role: .cancel) { renamingActress = nil }
        }
        .confirmationDialog("Merge Selected Actresses?", isPresented: $showMergeConfirm, titleVisibility: .visible) {
            Button("Merge Actresses") {
                Task { await mergeSelected() }
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("The two selected actress cards and their videos will be combined into one identity.")
        }
        .sheet(isPresented: $showSplitSheet, onDismiss: {
            splitPreview = nil
            splitActressId = nil
        }) {
            NavigationStack {
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        if splitBusy && splitPreview == nil {
                            ProgressView("Loading split preview…")
                        } else if let preview = splitPreview {
                            if !preview.can_split {
                                Text(preview.reason ?? "No distinct groups found.")
                                    .foregroundStyle(.secondary)
                            } else {
                                Text("vHotpot found \(preview.clusters.count) face groups. The largest anchored group stays on this actress.")
                                    .font(.subheadline)
                                    .foregroundStyle(.secondary)
                                ForEach(Array(preview.clusters.enumerated()), id: \.offset) { _, cluster in
                                    VStack(alignment: .leading, spacing: 6) {
                                        Text(cluster.label).font(.headline)
                                        Text("\(cluster.video_count) videos · intra similarity \(String(format: "%.3f", cluster.intra_similarity))")
                                            .font(.caption.monospacedDigit())
                                            .foregroundStyle(.secondary)
                                    }
                                    .padding(10)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .liquidGlassCard(cornerRadius: 12)
                                }
                                Button {
                                    Task { await confirmSplit() }
                                } label: {
                                    Text(splitBusy ? "Splitting…" : "Confirm split")
                                        .frame(maxWidth: .infinity)
                                }
                                .buttonStyle(.borderedProminent)
                                .disabled(splitBusy)
                            }
                        }
                    }
                    .padding(16)
                }
                .navigationTitle("Split actress")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) {
                        Button("Close") {
                            showSplitSheet = false
                            splitPreview = nil
                            splitActressId = nil
                        }
                        .disabled(splitBusy)
                    }
                }
            }
        }
        .sheet(isPresented: $showReviewSheet, onDismiss: {
            namedReview = nil
            if let pair = pendingPartlySame {
                pendingPartlySame = nil
                Task { await openPartlySame(pair) }
            }
        }) {
            NavigationStack {
                ScrollView {
                    VStack(spacing: 16) {
                        Picker("Review queue", selection: Binding(
                            get: { reviewingSkipped },
                            set: { skipped in
                                guard !reviewLoading, !reviewResolveBusy, skipped != reviewingSkipped else { return }
                                reviewingSkipped = skipped
                                changeReviewPage(1)
                            }
                        )) {
                            Text("Pending (\(pendingTotal))").tag(false)
                            Text("Skipped (\(skippedTotal))").tag(true)
                        }
                        .pickerStyle(.segmented)
                        .disabled(reviewLoading || reviewResolveBusy)
                        if reviewLoading {
                            ProgressView("Refreshing matches…")
                        } else if reviewLoadFailed {
                            Text("Could not refresh the review queue.")
                            Button("Reload matches") { Task { await loadSuggestedMerges() } }
                        } else if suggestedMerges.isEmpty {
                            VStack(spacing: 12) {
                                Image(systemName: "checkmark.circle.fill")
                                    .font(.largeTitle)
                                    .foregroundStyle(VHotpotTheme.accent)
                                Text(reviewingSkipped ? "No skipped pairs" : "No pending pairs")
                                    .font(.headline)
                                    .foregroundStyle(VHotpotTheme.primaryText)
                                if reviewMergedCount + reviewDifferentCount > 0 {
                                    Text("\(reviewMergedCount) merged · \(reviewDifferentCount) different · \(reviewSkippedCount) skipped")
                                        .font(.caption)
                                        .foregroundStyle(VHotpotTheme.mutedSage)
                                    Button {
                                        showReviewSheet = false
                                        Task { await trigger("/api/faces/auto-group") }
                                    } label: {
                                        Label("Run Auto-Group Saved Faces", systemImage: "sparkles")
                                    }
                                    .buttonStyle(.borderedProminent)
                                    .tint(VHotpotTheme.accent)
                                }
                            }
                            .padding(24)
                        } else {
                            let idx = min(reviewIndex, suggestedMerges.count - 1)
                            let pair = suggestedMerges[idx]
                            let extraA = reviewCrops(pair.crop_a, pair.crops_a)
                            let extraB = reviewCrops(pair.crop_b, pair.crops_b)
                            let previewA = reviewActiveCropA ?? extraA.first
                            let previewB = reviewActiveCropB ?? extraB.first

                            Text("Pair \(idx + 1) of \(suggestedMerges.count) · Page \(reviewPage) of \(reviewPages) · Similarity \(String(format: "%.3f", pair.score))")
                                .font(.caption.weight(.medium).monospacedDigit())
                                .foregroundStyle(VHotpotTheme.mutedSage)
                                .multilineTextAlignment(.center)
                            Text(pair.reason_label ?? pair.reason)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .multilineTextAlignment(.center)

                            HStack(alignment: .top, spacing: 12) {
                                AuthenticatedRemoteImage(
                                    path: previewA.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" },
                                    contentMode: .fill,
                                    alignment: .top
                                )
                                .aspectRatio(1, contentMode: .fit)
                                .frame(maxWidth: 168)
                                .background(VHotpotTheme.cinemaWell)
                                .clipShape(RoundedRectangle(cornerRadius: 12))
                                .frame(maxWidth: .infinity)

                                AuthenticatedRemoteImage(
                                    path: previewB.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" },
                                    contentMode: .fill,
                                    alignment: .top
                                )
                                .aspectRatio(1, contentMode: .fit)
                                .frame(maxWidth: 168)
                                .background(VHotpotTheme.cinemaWell)
                                .clipShape(RoundedRectangle(cornerRadius: 12))
                                .frame(maxWidth: .infinity)
                            }
                            .contentShape(Rectangle())
                            .simultaneousGesture(
                                DragGesture(minimumDistance: 40)
                                    .onEnded { value in
                                        guard !reviewResolveBusy else { return }
                                        guard abs(value.translation.width) > abs(value.translation.height) * 1.4 else { return }
                                        if value.translation.width > 60 {
                                            if pair.named_a == true && pair.named_b == true && pair.name_a != pair.name_b {
                                                namedReview = pair
                                            } else {
                                                Task { await resolveSuggestedMerge(pair, action: "same_person") }
                                            }
                                        } else if value.translation.width < -60 {
                                            Task { await resolveSuggestedMerge(pair, action: "different") }
                                        }
                                    }
                            )

                            // Crop strips sit outside the swipe gesture subtree so scrolling crops never triggers Same/Different.
                            HStack(alignment: .top, spacing: 12) {
                                VStack(spacing: 6) {
                                    if extraA.count > 1 {
                                        ScrollView(.horizontal, showsIndicators: false) {
                                            HStack(spacing: 4) {
                                                ForEach(extraA, id: \.self) { crop in
                                                    Button {
                                                        reviewActiveCropA = crop
                                                    } label: {
                                                        AuthenticatedRemoteImage(
                                                            path: "/api/assets/\(appState.activeProfile.rawValue)/\(crop)",
                                                            contentMode: .fill,
                                                            alignment: .top
                                                        )
                                                        .frame(width: 30, height: 30)
                                                        .clipShape(RoundedRectangle(cornerRadius: 6))
                                                        .overlay(
                                                            RoundedRectangle(cornerRadius: 6)
                                                                .stroke(previewA == crop ? VHotpotTheme.accent : Color.clear, lineWidth: 2)
                                                        )
                                                    }
                                                    .buttonStyle(.plain)
                                                }
                                            }
                                        }
                                    }
                                    Text(pair.name_a)
                                        .font(.subheadline.weight(.semibold))
                                        .lineLimit(1)
                                    Text("\(pair.videos_a) \(pair.videos_a == 1 ? "video" : "videos")")
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(VHotpotTheme.mutedSage)
                                    let sourcea = pair.crop_videos_a?[previewA ?? ""]
                                    if let va = sourcea ?? pair.video_a {
                                        Text((sourcea == nil ? "Example · " : "Source · ") + va.title)
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)
                                            .lineLimit(1)
                                    }
                                }
                                .frame(maxWidth: .infinity)

                                VStack(spacing: 6) {
                                    if extraB.count > 1 {
                                        ScrollView(.horizontal, showsIndicators: false) {
                                            HStack(spacing: 4) {
                                                ForEach(extraB, id: \.self) { crop in
                                                    Button {
                                                        reviewActiveCropB = crop
                                                    } label: {
                                                        AuthenticatedRemoteImage(
                                                            path: "/api/assets/\(appState.activeProfile.rawValue)/\(crop)",
                                                            contentMode: .fill,
                                                            alignment: .top
                                                        )
                                                        .frame(width: 30, height: 30)
                                                        .clipShape(RoundedRectangle(cornerRadius: 6))
                                                        .overlay(
                                                            RoundedRectangle(cornerRadius: 6)
                                                                .stroke(previewB == crop ? VHotpotTheme.accent : Color.clear, lineWidth: 2)
                                                        )
                                                    }
                                                    .buttonStyle(.plain)
                                                }
                                            }
                                        }
                                    }
                                    Text(pair.name_b)
                                        .font(.subheadline.weight(.semibold))
                                        .lineLimit(1)
                                    Text("\(pair.videos_b) \(pair.videos_b == 1 ? "video" : "videos")")
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(VHotpotTheme.mutedSage)
                                    let sourceb = pair.crop_videos_b?[previewB ?? ""]
                                    if let vb = sourceb ?? pair.video_b {
                                        Text((sourceb == nil ? "Example · " : "Source · ") + vb.title)
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)
                                            .lineLimit(1)
                                    }
                                }
                                .frame(maxWidth: .infinity)
                            }

                            VStack(spacing: 8) {
                                Button {
                                    if pair.named_a == true && pair.named_b == true && pair.name_a != pair.name_b {
                                        namedReview = pair
                                    } else {
                                        Task { await resolveSuggestedMerge(pair, action: "same_person") }
                                    }
                                } label: {
                                    Text("Same Person")
                                        .lineLimit(1)
                                        .frame(maxWidth: .infinity)
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(VHotpotTheme.accent)
                                .disabled(reviewResolveBusy)

                                HStack(spacing: 10) {
                                    Button {
                                        Task { await resolveSuggestedMerge(pair, action: "different") }
                                    } label: {
                                        Text("Different People")
                                            .lineLimit(1)
                                            .minimumScaleFactor(0.82)
                                            .frame(maxWidth: .infinity)
                                    }
                                    .buttonStyle(.bordered)
                                    .disabled(reviewResolveBusy)

                                    Button {
                                        Task { await resolveSuggestedMerge(pair, action: reviewingSkipped ? "restore" : "skip") }
                                    } label: {
                                        Text(reviewingSkipped ? "Return Pending" : "Not Sure")
                                            .lineLimit(1)
                                            .minimumScaleFactor(0.82)
                                            .frame(maxWidth: .infinity)
                                    }
                                    .buttonStyle(.bordered)
                                    .disabled(reviewResolveBusy)
                                }
                                Button {
                                    pendingPartlySame = pair
                                    showReviewSheet = false
                                } label: {
                                    Text("Partly the same")
                                        .lineLimit(1)
                                        .frame(maxWidth: .infinity)
                                }
                                .buttonStyle(.bordered)
                                .disabled(reviewResolveBusy || splitBusy)
                            }
                            if let compare = pair.compare_pairs, !compare.isEmpty {
                                VStack(alignment: .leading, spacing: 6) {
                                    Text("Pose-matched comparisons")
                                        .font(.caption.weight(.semibold))
                                        .foregroundStyle(VHotpotTheme.mutedSage)
                                    ScrollView(.horizontal, showsIndicators: false) {
                                        HStack(spacing: 10) {
                                            ForEach(Array(compare.enumerated()), id: \.offset) { _, row in
                                                HStack(spacing: 4) {
                                                    AuthenticatedRemoteImage(
                                                        path: row.crop_a.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" },
                                                        contentMode: .fill,
                                                        alignment: .top
                                                    )
                                                    .frame(width: 52, height: 52)
                                                    .clipShape(RoundedRectangle(cornerRadius: 8))
                                                    AuthenticatedRemoteImage(
                                                        path: row.crop_b.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" },
                                                        contentMode: .fill,
                                                        alignment: .top
                                                    )
                                                    .frame(width: 52, height: 52)
                                                    .clipShape(RoundedRectangle(cornerRadius: 8))
                                                }
                                                .padding(4)
                                                .background(VHotpotTheme.chipFill, in: RoundedRectangle(cornerRadius: 10))
                                            }
                                        }
                                    }
                                }
                            }
                            HStack {
                                Button("Previous") {
                                    if idx == 0 { changeReviewPage(reviewPage - 1, last: true) }
                                    else { selectReviewIndex(idx - 1) }
                                }.disabled(reviewResolveBusy || (idx == 0 && reviewPage == 1))
                                Spacer()
                                Button("Next") {
                                    if idx + 1 >= suggestedMerges.count { changeReviewPage(reviewPage + 1) }
                                    else { selectReviewIndex(idx + 1) }
                                }.disabled(reviewResolveBusy || (idx + 1 >= suggestedMerges.count && reviewPage == reviewPages))
                            }
                            Text(reviewingSkipped ? "Skipped pairs do not train grouping until you decide." : "Not Sure parks this pair. Swipe right for Same, left for Different.")
                                .font(.caption)
                            if lastReviewHistoryID != nil {
                                Button("Undo last decision") {
                                    Task { await undoLastReview() }
                                }
                                .font(.caption)
                                .disabled(reviewResolveBusy)
                            }
                            if reviewCount > 0 {
                                Text("\(reviewCount) reviewed · \(reviewMergedCount) merged · \(reviewDifferentCount) different · \(reviewSkippedCount) skipped")
                                    .font(.caption2)
                                    .foregroundStyle(VHotpotTheme.mutedSage)
                            }
                        }
                    }
                    .padding(16)
                }
                .background(LiquidGlassAmbientBackground())
                .interactiveDismissDisabled(reviewResolveBusy)
                .confirmationDialog("Which name should the merged card keep?", isPresented: Binding(
                    get: { namedReview != nil }, set: { if !$0 { namedReview = nil } }
                ), titleVisibility: .visible, presenting: namedReview) { pair in
                    Button("Keep \(pair.name_a)") {
                        Task { await resolveSuggestedMerge(pair, action: "same_person", winnerID: pair.actress_a) }
                    }
                    Button("Keep \(pair.name_b)") {
                        Task { await resolveSuggestedMerge(pair, action: "same_person", winnerID: pair.actress_b) }
                    }
                    Button("Cancel", role: .cancel) {}
                } message: { _ in
                    Text("The other name becomes an alias.")
                }
                .navigationTitle("Review Close Matches")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) {
                        Button("Close") { showReviewSheet = false }.disabled(reviewResolveBusy)
                    }
                }
            }
        }
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Menu {
                    Button("Scan New Videos for Faces") { Task { await trigger("/api/faces/scan-new") } }
                    Button("Auto-Group Saved Faces") { Task { await trigger("/api/faces/auto-group") } }
                    Menu("Scan Folder for Faces") {
                        Button("All Folders") { Task { await trigger("/api/faces/scan-folder") } }
                        ForEach(sources) { s in
                            Button(s.name) {
                                let p: [String: Any] = ["source_id": s.id, "blocking": false]
                                Task { await trigger("/api/faces/scan-folder", bodyDict: p) }
                            }
                        }
                    }
                } label: {
                    Label("Faces", systemImage: "faceid")
                }
            }
        }
        .onChange(of: appState.syncStore.dataVersion) { _, _ in
            guard appState.syncStore.isHydrated, appState.syncStore.catalogueProfile == appState.activeProfile else { return }
            let local = appState.syncStore.queryActresses(
                q: searchQuery,
                favoritesOnly: favoritesOnly,
                namedFilter: namedFilter,
                sortBy: sortBy,
                page: page,
                pageSize: pageSize,
                hideMaleCostars: appState.hideMaleCostarGroups
            )
            if page > local.totalPages { page = local.totalPages }
            self.actresses = local.items
            self.totalPages = local.totalPages
            self.total = local.total
            if !appState.syncStore.sources.isEmpty {
                self.sources = appState.syncStore.sources
            }
        }
        .task(id: "\(appState.activeProfile.rawValue):\(appState.sessionEpoch)") {
            self.actresses = []
            self.sources = []
            self.mergeSelectedIds = []
            self.pendingMergeIds = []
            self.lastReviewHistoryID = nil
            reviewRequest += 1
            reviewingSkipped = false
            pendingTotal = 0
            skippedTotal = 0
            reviewPage = 1
            reviewResolveBusy = false
            reviewLoadFailed = false
            reviewLoading = false
            showReviewSheet = false
            namedReview = nil
            self.suggestedMerges = []
            self.notice = nil
            await load()
            await loadSuggestedMerges()
        }
    }

    private var actressPaginationRow: some View {
        HStack {
            Button("Previous") { if page > 1 { page -= 1; Task { await load() } } }
                .buttonStyle(.bordered)
                .disabled(page <= 1)
            Spacer()
            Text("Page \(page) of \(totalPages) (\(total))").font(.caption)
            Spacer()
            Button("Next") { if page < totalPages { page += 1; Task { await load() } } }
                .buttonStyle(.bordered)
                .disabled(page >= totalPages)
        }
    }

    @ViewBuilder
    private func actressGridCard(_ a: ActressDTO, sizeMode: String, isSelectedForMerge: Bool) -> some View {
        let isSmall = (sizeMode == "small")
        VStack(alignment: .leading, spacing: 0) {
            NavigationLink(destination: CompanionActressDetailView(actressId: a.id, onMutated: { Task { await load(forceSync: true) } })) {
                ZStack {
                    AuthenticatedRemoteImage(
                        path: a.cover_asset_rel.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" },
                        contentMode: .fill,
                        alignment: .top
                    )
                    VStack {
                        HStack {
                            Spacer()
                            if isSelectedForMerge {
                                Image(systemName: "checkmark.circle.fill")
                                    .font(.title3)
                                    .foregroundStyle(VHotpotTheme.accent)
                                    .background(Color.white.clipShape(Circle()))
                            }
                        }
                        Spacer()
                        HStack {
                            Spacer()
                            Text("\(a.video_count) \(a.video_count == 1 ? "video" : "videos")")
                                .font(VHotpotTheme.numericBadgeFont)
                                .lineLimit(1)
                                .padding(.horizontal, isSmall ? 5 : 7)
                                .padding(.vertical, 2.5)
                                .background(.ultraThinMaterial, in: Capsule())
                                .environment(\.colorScheme, .dark)
                                .foregroundStyle(.white)
                        }
                    }
                    .padding(isSmall ? 5 : 7)
                }
                .aspectRatio(4.0 / 4.4, contentMode: .fit)
                .background(VHotpotTheme.cinemaWell)
            }
            .buttonStyle(.plain)

            VStack(alignment: .leading, spacing: isSmall ? 3 : 5) {
                HStack(spacing: 4) {
                    NavigationLink(destination: CompanionActressDetailView(actressId: a.id, onMutated: { Task { await load(forceSync: true) } })) {
                        Text(a.display_name)
                            .font(isSmall ? .caption.weight(.semibold) : .subheadline.weight(.semibold))
                            .foregroundStyle(VHotpotTheme.primaryText)
                            .lineLimit(1)
                    }
                    .buttonStyle(.plain)

                    Spacer(minLength: 0)

                    Button {
                        renameDraft = a.name ?? ""
                        renamingActress = a
                    } label: {
                        Image(systemName: "pencil")
                            .font(.caption2)
                            .foregroundStyle(VHotpotTheme.mutedSage)
                            .padding(3)
                    }
                    .buttonStyle(.borderless)
                    .accessibilityLabel("Rename actress")
                }

                if !a.aliases.isEmpty && !isSmall {
                    Text("aka \(a.aliases.joined(separator: ", "))")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                HStack {
                    Button {
                        Task { await toggleFavorite(a) }
                    } label: {
                        Image(systemName: a.is_favorite ? "heart.fill" : "heart")
                            .font(.caption)
                            .foregroundStyle(a.is_favorite ? VHotpotTheme.favoriteRose : VHotpotTheme.mutedSage)
                            .padding(2)
                    }
                    .buttonStyle(.borderless)
                    .accessibilityLabel(a.is_favorite ? "Unfavorite" : "Favorite")

                    Spacer()

                    Button {
                        toggleMergeSelection(a.id)
                    } label: {
                        Text(isSelectedForMerge ? "Selected" : "Merge")
                            .font(.caption2.weight(.medium))
                            .lineLimit(1)
                            .fixedSize(horizontal: true, vertical: false)
                            .padding(.horizontal, isSmall ? 6 : 8)
                            .padding(.vertical, 3)
                            .background(isSelectedForMerge ? VHotpotTheme.accent : VHotpotTheme.chipFill)
                            .foregroundStyle(isSelectedForMerge ? Color.white : VHotpotTheme.primaryText)
                            .clipShape(Capsule())
                    }
                    .buttonStyle(.borderless)
                }
            }
            .padding(isSmall ? 6 : 9)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
        .liquidGlassCard(cornerRadius: 18, isSelected: isSelectedForMerge)
    }

    @ViewBuilder
    private func actressRow(_ a: ActressDTO, isSelectedForMerge: Bool) -> some View {
        HStack(spacing: 12) {
            NavigationLink(destination: CompanionActressDetailView(actressId: a.id, onMutated: { Task { await load(forceSync: true) } })) {
                HStack(spacing: 12) {
                    AuthenticatedRemoteImage(
                        path: a.cover_asset_rel.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" },
                        alignment: .top
                    )
                    .frame(width: 56, height: 56)
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                    VStack(alignment: .leading, spacing: 2) {
                        Text(a.display_name).fontWeight(.semibold).foregroundStyle(VHotpotTheme.primaryText)
                        if !a.aliases.isEmpty {
                            Text("aka \(a.aliases.joined(separator: ", "))").font(.caption2).foregroundStyle(.secondary).lineLimit(1)
                        }
                        Text("\(a.video_count) primary \(a.video_count == 1 ? "video" : "videos")").font(.caption).foregroundStyle(VHotpotTheme.mutedSage)
                    }
                }
            }
            .buttonStyle(.plain)

            Spacer()

            Button {
                renameDraft = a.name ?? ""
                renamingActress = a
            } label: {
                Image(systemName: "pencil").font(.caption).foregroundStyle(VHotpotTheme.mutedSage)
            }
            .buttonStyle(.borderless)

            Button {
                Task { await toggleFavorite(a) }
            } label: {
                Image(systemName: a.is_favorite ? "heart.fill" : "heart").font(.caption).foregroundStyle(a.is_favorite ? VHotpotTheme.favoriteRose : VHotpotTheme.mutedSage)
            }
            .buttonStyle(.borderless)

            Button {
                toggleMergeSelection(a.id)
            } label: {
                Image(systemName: isSelectedForMerge ? "checkmark.circle.fill" : "circle.dashed")
                    .foregroundStyle(isSelectedForMerge ? VHotpotTheme.accent : VHotpotTheme.mutedSage)
            }
            .buttonStyle(.borderless)
        }
        .listRowBackground(VHotpotTheme.cardSurface.opacity(0.65))
    }

    private func toggleFavorite(_ a: ActressDTO) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let body = try JSONSerialization.data(withJSONObject: ["is_favorite": !a.is_favorite])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/actresses/\(a.id)", method: "PATCH", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            await load(forceSync: true)
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func renameActress(_ id: Int, name: String) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let body = try JSONSerialization.data(withJSONObject: ["name": name])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/actresses/\(id)", method: "PATCH", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            await load(forceSync: true)
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func toggleMergeSelection(_ id: Int) {
        if let idx = mergeSelectedIds.firstIndex(of: id) {
            mergeSelectedIds.remove(at: idx)
        } else {
            if mergeSelectedIds.count >= 2 { mergeSelectedIds.removeFirst() }
            mergeSelectedIds.append(id)
        }
    }

    private func mergeSelected() async {
        let ids = pendingMergeIds.count == 2 ? pendingMergeIds : mergeSelectedIds
        guard !mergeBusy, ids.count == 2, let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        mergeBusy = true
        defer { mergeBusy = false }
        do {
            let body = try JSONSerialization.data(withJSONObject: [
                "winner_id": ids[0],
                "absorbed_id": ids[1]
            ])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/actresses/merge", method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            mergeSelectedIds.removeAll()
            pendingMergeIds.removeAll()
            notice = "Merged selected actresses."
            await load(forceSync: true)
            await loadSuggestedMerges()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func openPartlySame(_ pair: SuggestedMergeDTO) async {
        let actressId = pair.videos_a >= pair.videos_b ? pair.actress_a : pair.actress_b
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        splitBusy = true
        splitActressId = actressId
        splitPreview = nil
        splitProfile = profile
        splitEpoch = epoch
        showSplitSheet = true
        defer { splitBusy = false }
        do {
            let preview: SplitPreviewResponse = try await client.request(
                path: "/api/actresses/\(actressId)/split-preview",
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else {
                showSplitSheet = false
                splitActressId = nil
                splitPreview = nil
                return
            }
            splitPreview = preview
        } catch {
            showSplitSheet = false
            splitActressId = nil
            splitPreview = nil
            appState.handleAPIError(error)
        }
    }

    private func confirmSplit() async {
        guard let actressId = splitActressId, let preview = splitPreview, preview.can_split else { return }
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        guard appState.activeProfile == splitProfile, appState.sessionEpoch == splitEpoch else { return }
        splitBusy = true
        defer { splitBusy = false }
        do {
            let clusters: [[String: Any]] = preview.clusters.map { cluster in
                [
                    "video_ids": cluster.video_ids,
                    "video_count": cluster.video_count,
                    "intra_similarity": cluster.intra_similarity,
                    "sample_crops": cluster.sample_crops,
                    "contains_locked": cluster.contains_locked,
                    "contains_cover": cluster.contains_cover,
                    "keep_primary": cluster.keep_primary,
                    "label": cluster.label,
                ]
            }
            let body = try JSONSerialization.data(withJSONObject: [
                "clusters": clusters,
                "write_exclusions": true,
            ])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/actresses/\(actressId)/split",
                method: "POST",
                body: body,
                sessionToken: tok,
                profile: splitProfile,
                epoch: splitEpoch
            )
            guard appState.activeProfile == splitProfile, appState.sessionEpoch == splitEpoch else { return }
            showSplitSheet = false
            splitPreview = nil
            splitActressId = nil
            notice = "Actress split into separate groups."
            await load(forceSync: true)
            await loadSuggestedMerges()
        } catch {
            guard appState.activeProfile == splitProfile, appState.sessionEpoch == splitEpoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func reviewCrops(_ primary: String?, _ extras: [String]?) -> [String] {
        var crops: [String] = []
        for crop in [primary].compactMap({ $0 }) + (extras ?? []) where !crop.isEmpty && !crops.contains(crop) {
            crops.append(crop)
            if crops.count == 6 { break }
        }
        return crops
    }

    private func selectReviewIndex(_ index: Int) {
        reviewActiveCropA = nil
        reviewActiveCropB = nil
        reviewIndex = index
    }

    private func changeReviewPage(_ page: Int, last: Bool = false) {
        reviewLoading = true
        reviewPage = page
        selectReviewIndex(last ? Int.max : 0)
        Task { await loadSuggestedMerges() }
    }

    private func loadSuggestedMerges() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else {
            reviewLoading = false
            reviewLoadFailed = true
            return
        }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        reviewRequest += 1
        let request = reviewRequest
        reviewLoading = true
        defer { if request == reviewRequest { reviewLoading = false } }
        do {
            let res: SuggestedMergesResponse = try await client.request(
                path: "/api/actresses/suggested-merges?page=\(reviewPage)&skipped=\(reviewingSkipped)&counts_only=\(!showReviewSheet)",
                sessionToken: tok, profile: profile, epoch: epoch
            )
            guard request == reviewRequest, appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            reviewLoadFailed = false
            pendingTotal = res.pending_total ?? res.total ?? res.items.count
            skippedTotal = res.skipped_total ?? 0
            reviewPage = res.page ?? 1
            reviewPages = res.pages ?? 1
            reviewActiveCropA = nil
            reviewActiveCropB = nil
            suggestedMerges = res.items
            reviewIndex = min(reviewIndex, max(0, res.items.count - 1))
        } catch {
            if request == reviewRequest {
                reviewLoadFailed = true
                appState.handleAPIError(error)
            }
        }
    }

    private func undoLastReview() async {
        guard !reviewResolveBusy, let historyID = lastReviewHistoryID, let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        reviewResolveBusy = true
        defer { reviewResolveBusy = false }
        do {
            let body = try JSONSerialization.data(withJSONObject: ["history_id": historyID])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/grouping/review/undo",
                method: "POST",
                body: body,
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            lastReviewHistoryID = nil
            await loadSuggestedMerges()
            await load(forceSync: true)
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func resolveSuggestedMerge(_ pair: SuggestedMergeDTO, action: String, winnerID: Int? = nil) async {
        guard suggestedMerges.indices.contains(reviewIndex), suggestedMerges[reviewIndex] == pair else { return }
        guard !reviewResolveBusy, !reviewLoading, !reviewLoadFailed, let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        reviewResolveBusy = true
        defer {
            if appState.activeProfile == profile && appState.sessionEpoch == epoch { reviewResolveBusy = false }
        }
        do {
            var payload: [String: Any] = ["action": action, "expected_pair": [pair.actress_a, pair.actress_b], "from_skipped": reviewingSkipped]
            if let revision = pair.revision {
                payload["expected_revision"] = revision
            }
            if let winnerID { payload["winner_id"] = winnerID }
            let body = try JSONSerialization.data(withJSONObject: payload)
            let resolved: ResolveSuggestedMergeResponse = try await client.request(
                path: "/api/actresses/suggested-merges/\(pair.id)/resolve",
                method: "POST",
                body: body,
                sessionToken: tok,
                profile: appState.activeProfile,
                epoch: appState.sessionEpoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            lastReviewHistoryID = resolved.history_id
            if action != "restore" { reviewCount += 1 }
            if action == "same_person" { reviewMergedCount += 1 }
            else if action == "different" { reviewDifferentCount += 1 }
            else if action == "skip" { reviewSkippedCount += 1 }
            reviewActiveCropA = nil
            reviewActiveCropB = nil
            await loadSuggestedMerges()
            if action == "same_person" {
                await load(forceSync: true)
            }
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
            await loadSuggestedMerges()
        }
    }

    private func load(forceSync: Bool = false) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch

        // Fast path: 0ms local query from persistent delta-synced snapshot!
        if appState.syncStore.isHydrated && appState.syncStore.catalogueProfile == appState.activeProfile {
            let local = appState.syncStore.queryActresses(
                q: searchQuery,
                favoritesOnly: favoritesOnly,
                namedFilter: namedFilter,
                sortBy: sortBy,
                page: page,
                pageSize: pageSize,
                hideMaleCostars: appState.hideMaleCostarGroups
            )
            if page > local.totalPages { page = local.totalPages }
            self.actresses = local.items
            self.totalPages = local.totalPages
            self.total = local.total
            if !appState.syncStore.sources.isEmpty {
                self.sources = appState.syncStore.sources
            }
            let prefPaths = local.items.compactMap { $0.cover_asset_rel.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" } }
            CompanionImageCache.shared.prefetch(
                client: client,
                paths: prefPaths,
                sessionToken: tok,
                profile: profile,
                epoch: epoch,
                maxPixelSize: 320
            )
            if forceSync {
                if let authErr = await appState.syncStore.syncDelta(client: client, token: tok, profile: profile, epoch: epoch) {
                    appState.handleAPIError(authErr)
                    return
                }
                if appState.syncStore.isHydrated && appState.syncStore.catalogueProfile == appState.activeProfile {
                    let refreshed = appState.syncStore.queryActresses(
                        q: searchQuery,
                        favoritesOnly: favoritesOnly,
                        namedFilter: namedFilter,
                        sortBy: sortBy,
                        page: page,
                        pageSize: pageSize,
                        hideMaleCostars: appState.hideMaleCostarGroups
                    )
                    if page > refreshed.totalPages { page = refreshed.totalPages }
                    self.actresses = refreshed.items
                    self.totalPages = refreshed.totalPages
                    self.total = refreshed.total
                    if !appState.syncStore.sources.isEmpty {
                        self.sources = appState.syncStore.sources
                    }
                }
            } else {
                let shouldSync = appState.syncStore.lastSyncedAt.map { Date().timeIntervalSince($0) >= 15 } ?? true
                if shouldSync {
                    Task {
                        if let authErr = await appState.syncStore.syncDelta(client: client, token: tok, profile: profile, epoch: epoch) {
                            appState.handleAPIError(authErr)
                            return
                        }
                        if appState.syncStore.isHydrated && appState.syncStore.catalogueProfile == appState.activeProfile {
                            let refreshed = appState.syncStore.queryActresses(
                                q: searchQuery,
                                favoritesOnly: favoritesOnly,
                                namedFilter: namedFilter,
                                sortBy: sortBy,
                                page: page,
                                pageSize: pageSize,
                                hideMaleCostars: appState.hideMaleCostarGroups
                            )
                            if page > refreshed.totalPages { page = refreshed.totalPages }
                            self.actresses = refreshed.items
                            self.totalPages = refreshed.totalPages
                            self.total = refreshed.total
                            if !appState.syncStore.sources.isEmpty {
                                self.sources = appState.syncStore.sources
                            }
                        }
                    }
                }
            }
            return
        }

        var comps = URLComponents()
        comps.path = "/api/actresses"
        var qItems = [
            URLQueryItem(name: "page", value: "\(page)"),
            URLQueryItem(name: "page_size", value: "\(pageSize)"),
            URLQueryItem(name: "favorites_only", value: favoritesOnly ? "true" : "false"),
            URLQueryItem(name: "named_filter", value: namedFilter),
            URLQueryItem(name: "sort_by", value: sortBy)
        ]
        if !searchQuery.trimmingCharacters(in: .whitespaces).isEmpty {
            qItems.append(URLQueryItem(name: "q", value: searchQuery))
        }
        comps.queryItems = qItems
        guard let path = comps.string else { return }
        do {
            async let srcFetch: SourcesResponse? = try? client.request(
                path: "/api/sources", sessionToken: tok, profile: profile, epoch: epoch
            )
            let res: ActressesPageResponse = try await client.request(
                path: path, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            self.actresses = res.items
            self.totalPages = res.total_pages
            self.total = res.total
            if let s = await srcFetch { self.sources = s.sources }
            let prefPaths = res.items.compactMap { $0.cover_asset_rel.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" } }
            CompanionImageCache.shared.prefetch(
                client: client,
                paths: prefPaths,
                sessionToken: tok,
                profile: profile,
                epoch: epoch,
                maxPixelSize: 320
            )
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private struct FaceJobResponse: Decodable, Sendable {
        let paused: Bool?
    }

    private func trigger(_ path: String, bodyDict: [String: Any] = ["blocking": false]) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let body = try JSONSerialization.data(withJSONObject: bodyDict)
            let result: FaceJobResponse = try await client.request(
                path: path, method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            notice = result.paused == true
                ? "Scan queued. Resume the paused queue in Job Status on the PC."
                : "Face job queued — check Job Status."
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }
}

struct CompanionFoldersView: View {
    @EnvironmentObject private var appState: AppState
    @State private var sources: [SourceFolderDTO] = []
    @State private var unreadable: [UnreadableVideoDTO] = []
    @State private var showAddFolderAlert = false
    @State private var newFolderPath = ""
    @State private var folderToDelete: SourceFolderDTO?
    @State private var reconnectTarget: SourceFolderDTO?
    @State private var reconnectPath = ""
    @State private var notice: String?

    var body: some View {
        List {
            if let notice {
                Section { Text(notice).font(.caption).foregroundStyle(VHotpotTheme.accent) }
            }
            Section("PC Scan Actions") {
                Button("Scan for new or changed videos") { Task { await scan("/api/scan/incremental") } }
                Button("Full Scan and Analyze") { Task { await scan("/api/scan/full") } }
            }
            Section("PC Source Folders") {
                ForEach(sources) { s in
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text(s.name).fontWeight(.semibold)
                            Spacer()
                            Text(s.status.uppercased())
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(s.status == "offline" ? VHotpotTheme.warning : VHotpotTheme.success)
                        }
                        Text("PC path: \(s.path)").font(.caption2).foregroundStyle(.secondary)
                        Text("\(s.video_count) videos").font(.caption).foregroundStyle(VHotpotTheme.mutedSage)
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 8) {
                                if s.status == "offline" {
                                    Button("Reconnect") { Task { await reconnect(s.id) } }
                                        .buttonStyle(.borderedProminent)
                                        .controlSize(.small)
                                        .lineLimit(1)
                                        .fixedSize(horizontal: true, vertical: false)
                                        .buttonBorderShape(.capsule)
                                        .tint(VHotpotTheme.accent)
                                        .font(.caption)
                                    Button("Change Path") {
                                        reconnectPath = s.path
                                        reconnectTarget = s
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                    .lineLimit(1)
                                    .fixedSize(horizontal: true, vertical: false)
                                    .font(.caption)
                                }
                                Button("Scan New") { Task { await scan("/api/scan/incremental", sourceId: s.id) } }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                    .lineLimit(1)
                                    .fixedSize(horizontal: true, vertical: false)
                                    .font(.caption)
                                Button("Refresh Thumbs") { Task { await refreshThumbnails(sourceId: s.id) } }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                    .lineLimit(1)
                                    .fixedSize(horizontal: true, vertical: false)
                                    .font(.caption)
                                Button("Rescan All") { Task { await scan("/api/scan/full", sourceId: s.id) } }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                    .lineLimit(1)
                                    .fixedSize(horizontal: true, vertical: false)
                                    .font(.caption)
                                Button("Delete", role: .destructive) { folderToDelete = s }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                    .lineLimit(1)
                                    .fixedSize(horizontal: true, vertical: false)
                                    .font(.caption)
                            }
                        }
                    }
                    .padding(.vertical, 3)
                }
            }
            if !unreadable.isEmpty {
                Section("Unreadable / Unknown Duration (\(unreadable.count))") {
                    Button("Retry Probe on PC") { Task { await retryUnreadable() } }
                        .buttonStyle(.borderedProminent)
                        .buttonBorderShape(.capsule)
                        .tint(VHotpotTheme.accent)
                    ForEach(unreadable) { u in
                        VStack(alignment: .leading, spacing: 2) {
                            Text(u.filename).font(.caption.weight(.medium))
                            Text(u.probe_error ?? "Duration unreadable").font(.caption2).foregroundStyle(.secondary)
                        }
                    }
                }
            }
        }
        .scrollContentBackground(.hidden)
        .background(LiquidGlassAmbientBackground())
        .navigationTitle("Folders")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Button {
                    newFolderPath = ""
                    showAddFolderAlert = true
                } label: {
                    Label("Add PC Folder", systemImage: "folder.badge.plus")
                }
            }
        }
        .refreshable { await load() }
        .task(id: "\(appState.activeProfile.rawValue):\(appState.sessionEpoch)") {
            self.sources = []
            self.unreadable = []
            self.notice = nil
            await load()
        }
        .alert("Add PC Source Folder", isPresented: $showAddFolderAlert) {
            TextField(#"e.g. D:\Videos\Collection"#, text: $newFolderPath)
            Button("Add") { Task { await addFolder() } }
            Button("Cancel", role: .cancel) {}
        }
        .alert("Reconnect Folder (New PC Path)", isPresented: Binding(get: { reconnectTarget != nil }, set: { if !$0 { reconnectTarget = nil } })) {
            TextField(#"e.g. E:\Videos\Collection"#, text: $reconnectPath)
            Button("Reconnect") {
                if let target = reconnectTarget {
                    let trimmed = reconnectPath.trimmingCharacters(in: .whitespacesAndNewlines)
                    reconnectTarget = nil
                    Task { await reconnect(target.id, newPath: trimmed.isEmpty ? nil : trimmed) }
                }
            }
            Button("Cancel", role: .cancel) { reconnectTarget = nil }
        } message: {
            if let t = reconnectTarget {
                Text("Enter the new PC path for \(t.name) to preserve edits and previews.")
            }
        }
        .confirmationDialog(
            "Delete folder on PC?",
            isPresented: Binding(get: { folderToDelete != nil }, set: { if !$0 { folderToDelete = nil } }),
            titleVisibility: .visible
        ) {
            if let f = folderToDelete {
                Button("Remove from catalogue only", role: .destructive) {
                    Task { await deleteFolder(f, deleteFiles: false) }
                }
                Button("Delete original PC folder (Recycle Bin)", role: .destructive) {
                    Task { await deleteFolder(f, deleteFiles: true) }
                }
            }
            Button("Cancel", role: .cancel) { folderToDelete = nil }
        } message: {
            if let f = folderToDelete { Text("PC path: \(f.path)") }
        }
    }

    private func load() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let res: SourcesResponse = try await client.request(path: "/api/sources", sessionToken: tok, profile: profile, epoch: epoch)
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            self.sources = res.sources
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
        do {
            let ures: UnreadableVideosResponse = try await client.request(path: "/api/videos/unreadable", sessionToken: tok, profile: profile, epoch: epoch)
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            self.unreadable = ures.items
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func addFolder() async {
        let p = newFolderPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !p.isEmpty, let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let body = try JSONSerialization.data(withJSONObject: ["path": p])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/sources", method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            notice = "Added folder: \(p)"
            await load()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func reconnect(_ id: Int, newPath: String? = nil) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            var payload: [String: Any] = [:]
            if let np = newPath, !np.isEmpty { payload["new_path"] = np }
            let body = try JSONSerialization.data(withJSONObject: payload)
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/sources/\(id)/reconnect", method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            notice = "Source reconnected."
            await load()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func retryUnreadable() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let empty: [String: Any] = [:]
            let body = try JSONSerialization.data(withJSONObject: empty)
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/videos/unreadable/retry", method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            notice = "Retried unreadable files on PC."
            await load()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func deleteFolder(_ f: SourceFolderDTO, deleteFiles: Bool) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let payload: [String: Any] = [
                "source_id": f.id,
                "folder_path": f.path,
                "delete_original_files": deleteFiles,
                "permanent": false,
                "confirmed": true
            ]
            let body = try JSONSerialization.data(withJSONObject: payload)
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/files/delete-folder", method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            folderToDelete = nil
            if let authErr = await appState.syncStore.syncDelta(client: client, token: tok, profile: profile, epoch: epoch) {
                appState.handleAPIError(authErr)
                return
            }
            await load()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func scan(_ endpoint: String, sourceId: Int? = nil) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            var dict: [String: Any] = ["blocking": false]
            if let sourceId { dict["source_id"] = sourceId }
            let body = try JSONSerialization.data(withJSONObject: dict)
            let _: IgnoredJSONResponse = try await client.request(
                path: endpoint, method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            notice = "Scan job queued — check Job Status."
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func refreshThumbnails(sourceId: Int) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let body = try JSONSerialization.data(withJSONObject: ["source_id": sourceId, "blocking": false])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/thumbnails/refresh", method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            notice = "Refreshing thumbnails. Locked thumbnails stay in place. Job Status shows refreshed, locked, and failed."
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }
}

struct CompanionCollectionsView: View {
    @EnvironmentObject private var appState: AppState
    @State private var collections: [CollectionDTO] = []

    var body: some View {
        List {
            if collections.isEmpty {
                Text("No saved collections yet. Save a filter view from the Videos screen.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            ForEach(collections) { col in
                Button {
                    appState.applyCollection(col)
                } label: {
                    HStack {
                        Label(col.name, systemImage: "bookmark.fill")
                            .foregroundStyle(VHotpotTheme.primaryText)
                        Spacer()
                        Text("Apply").font(.caption).foregroundStyle(VHotpotTheme.mutedSage)
                        Image(systemName: "chevron.right").font(.caption2).foregroundStyle(.secondary)
                    }
                }
            }
            .onDelete { offsets in
                let ids = offsets.map { collections[$0].id }
                let profile = appState.activeProfile
                let epoch = appState.sessionEpoch
                Task {
                    for id in ids {
                        // IDs belong to the library the swipe happened in.
                        guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
                        await deleteCollection(id)
                    }
                    await load()
                }
            }
        }
        .scrollContentBackground(.hidden)
        .background(LiquidGlassAmbientBackground())
        .navigationTitle("Saved Collections")
        .navigationBarTitleDisplayMode(.inline)
        .refreshable { await load() }
        .task(id: "\(appState.activeProfile.rawValue):\(appState.sessionEpoch)") {
            self.collections = []
            await load()
        }
    }

    private func load() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let res: CollectionsResponse = try await client.request(
                path: "/api/collections", sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            self.collections = res.collections
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func deleteCollection(_ id: Int) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/collections/\(id)", method: "DELETE", sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }
}

struct CompanionDuplicatesView: View {
    @EnvironmentObject private var appState: AppState
    @State private var groups: [DuplicateGroupDTO] = []
    @State private var exactCount = 0
    @State private var reencodeCount = 0
    @State private var deleteTarget: VideoDTO?
    @State private var notice: String?

    var body: some View {
        List {
            if let notice {
                Section { Text(notice).font(.caption).foregroundStyle(VHotpotTheme.accent) }
            }
            Section {
                HStack {
                    Text("\(exactCount) exact · \(reencodeCount) re-encodes").font(.caption).foregroundStyle(VHotpotTheme.mutedSage)
                    Spacer()
                    Button("Index Duplicates") { Task { await indexDuplicates() } }
                        .buttonStyle(.borderedProminent)
                        .buttonBorderShape(.capsule)
                        .tint(VHotpotTheme.accent)
                        .font(.caption)
                }
            }
            ForEach(groups) { g in
                Section("\(g.label) — \(g.suggestion.reason)") {
                    ForEach(g.items) { v in
                        HStack(spacing: 10) {
                            NavigationLink(destination: CompanionVideoDetailView(video: v, onMutated: { Task { await load() } })) {
                                HStack(spacing: 10) {
                                    AuthenticatedRemoteImage(
                                        path: v.thumbnail_rel.map { "/api/assets/\(appState.activeProfile.rawValue)/\($0)" },
                                        cacheVersion: v.updated_at
                                    )
                                    .frame(width: 72, height: 42)
                                    .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))

                                    VStack(alignment: .leading, spacing: 2) {
                                        HStack {
                                            Text(v.title).font(.subheadline.weight(.medium)).lineLimit(1)
                                            if g.suggestion.suggested_video_id == v.id {
                                                Text("Suggested")
                                                    .font(VHotpotTheme.badgeFont)
                                                    .lineLimit(1)
                                                    .fixedSize(horizontal: true, vertical: false)
                                                    .padding(.horizontal, 5)
                                                    .padding(.vertical, 1)
                                                    .background(VHotpotTheme.accent.opacity(0.14))
                                                    .foregroundStyle(VHotpotTheme.accent)
                                                    .clipShape(Capsule())
                                            }
                                        }
                                        Text("\(v.width ?? 0)×\(v.height ?? 0) · \(ByteCountFormatter.string(fromByteCount: v.size_bytes, countStyle: .file)) · \(v.ext.uppercased())")
                                            .font(.caption2.monospacedDigit())
                                            .foregroundStyle(VHotpotTheme.mutedSage)
                                            .lineLimit(1)
                                        Text(v.path).font(.caption2).foregroundStyle(.secondary).lineLimit(1)
                                    }
                                }
                            }
                            Button(role: .destructive) {
                                deleteTarget = v
                            } label: {
                                Image(systemName: "trash")
                            }
                            .buttonStyle(.borderless)
                        }
                    }
                }
            }
        }
        .scrollContentBackground(.hidden)
        .background(LiquidGlassAmbientBackground())
        .navigationTitle("Duplicates")
        .navigationBarTitleDisplayMode(.inline)
        .refreshable { await load() }
        .task(id: "\(appState.activeProfile.rawValue):\(appState.sessionEpoch)") {
            self.groups = []
            self.exactCount = 0
            self.reencodeCount = 0
            self.notice = nil
            await load()
        }
        .confirmationDialog(
            "Delete duplicate video?",
            isPresented: Binding(get: { deleteTarget != nil }, set: { if !$0 { deleteTarget = nil } }),
            titleVisibility: .visible
        ) {
            if let v = deleteTarget {
                Button("Remove from catalogue only", role: .destructive) { Task { await deleteDup(v, deleteFile: false) } }
                Button("Delete original PC file (Recycle Bin)", role: .destructive) { Task { await deleteDup(v, deleteFile: true) } }
            }
            Button("Cancel", role: .cancel) { deleteTarget = nil }
        } message: {
            if let v = deleteTarget { Text("PC path: \(v.path)") }
        }
    }

    private func load() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let res: DuplicatesResponse = try await client.request(
                path: "/api/duplicates", sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            self.groups = res.groups
            self.exactCount = res.exact_count
            self.reencodeCount = res.reencode_count
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func indexDuplicates() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let body = try JSONSerialization.data(withJSONObject: ["blocking": false])
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/duplicates/index", method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            notice = "Duplicate indexing started on PC."
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func deleteDup(_ v: VideoDTO, deleteFile: Bool) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let payload: [String: Any] = [
                "video_id": v.id, "delete_original_file": deleteFile, "permanent": false, "confirmed": true
            ]
            let body = try JSONSerialization.data(withJSONObject: payload)
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/files/delete-video", method: "POST", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            deleteTarget = nil
            if let authErr = await appState.syncStore.syncDelta(client: client, token: tok, profile: profile, epoch: epoch) {
                appState.handleAPIError(authErr)
                return
            }
            await load()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }
}

struct CompanionAISettingsView: View {
    @EnvironmentObject private var appState: AppState
    @State private var full: AISettingsFullResponse?
    @State private var liveDownloads: [String: DownloadStatusDTO] = [:]
    @State private var initialized = false
    @State private var selectedTagger = "clip-vit-b32"
    @State private var combineAdultWithClip = true
    @State private var preferGpu = true
    @State private var reviewMode = "selective"
    @State private var useVisionForFaces = true
    @State private var faceEnsembleEnabled = true
    @State private var filterMaleCostars = true
    @State private var hideMaleCostarGroups = false
    @State private var enableRotatedDetection = true
    @State private var enableTemporalTracklets = true
    @State private var enableAsnormGraph = true
    @State private var autoCheckUpdates = true
    @State private var lastUpdateCheckAt: Double?
    @State private var updatesAvailableCount = 0
    @State private var settingsSeq = 0
    @State private var saveInFlight = 0
    @State private var pendingAIPatches: [[String: Any]] = []
    @State private var checkingUpdates = false
    @State private var applyingUpdates = false
    @State private var showAdvancedPipeline = false
    @State private var packFilter = "all"
    @State private var analysisScope = "all"
    @State private var analysisSourceId: Int?
    @State private var includePrevAnalyzed = false
    @State private var packPendingRemoval: ModelPackDTO?
    @State private var didAutoCheckKey = ""
    @State private var previewResult: AnalysisPreviewDTO?
    @State private var statusBanner: String?

    private var hasActiveDownloads: Bool {
        liveDownloads.values.contains {
            $0.state == "Connecting" || $0.state == "Downloading" || $0.state == "Verifying"
        }
    }

    private func formatSpeed(_ bps: Double?) -> String? {
        guard let bps, bps > 1024 else { return nil }
        return "\(ByteCountFormatter.string(fromByteCount: Int64(bps), countStyle: .file))/s"
    }

    var body: some View {
        Form {
            if let full {
                hardwareSection(full)
                updatesSection()
                jobsHelpSection()
                taggingSection(full)
                facePipelineSection(full)
                analysisSection(full)
                packsSection(full)
            } else {
                HStack(spacing: 10) {
                    ProgressView()
                    Text("Loading PC AI configuration…")
                        .font(VHotpotTheme.helperFont)
                        .foregroundStyle(VHotpotTheme.mutedSage)
                }
                .padding(.vertical, 8)
                Button("Retry") { Task { await hydrate() } }
                    .font(.caption)
            }
        }
        .disabled(saveInFlight > 0)
        .scrollDismissesKeyboard(.interactively)
        .scrollContentBackground(.hidden)
        .background(LiquidGlassAmbientBackground())
        .safeAreaInset(edge: .top, spacing: 0) {
            if let banner = statusBanner {
                HStack(spacing: 8) {
                    Text(banner)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(VHotpotTheme.accent)
                        .lineLimit(3)
                    Spacer(minLength: 4)
                    Button {
                        statusBanner = nil
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(VHotpotTheme.mutedSage)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Dismiss status")
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(.ultraThinMaterial)
                .overlay(alignment: .bottom) { Divider() }
            }
        }
        .navigationTitle("AI Settings")
        .navigationBarTitleDisplayMode(.inline)
        .refreshable { await hydrate() }
        .task(id: "\(appState.activeProfile.rawValue):\(appState.sessionEpoch)") {
            self.full = nil
            self.liveDownloads = [:]
            self.previewResult = nil
            self.statusBanner = nil
            self.initialized = false
            await hydrate()
        }
        .task(id: hasActiveDownloads) {
            guard hasActiveDownloads else { return }
            while !Task.isCancelled && hasActiveDownloads {
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                if Task.isCancelled { break }
                await pollDownloadsOnce()
            }
            if !Task.isCancelled {
                await hydrate()
            }
        }
        .alert(
            packPendingRemoval?.source_location == "override" ? "Revert to Bundled Weights?" : "Remove Model Weights?",
            isPresented: Binding(
                get: { packPendingRemoval != nil },
                set: { if !$0 { packPendingRemoval = nil } }
            ),
            presenting: packPendingRemoval
        ) { pack in
            Button(pack.source_location == "override" ? "Revert" : "Remove", role: .destructive) {
                Task { await uninstallPack(pack) }
            }
            Button("Cancel", role: .cancel) {}
        } message: { pack in
            Text("Delete downloaded weights for \(pack.name) on the PC to free disk space.")
        }
    }

    @ViewBuilder
    private func hardwareSection(_ full: AISettingsFullResponse) -> some View {
                let visionRtOk = full.vision_runtime_available ?? true
                let multiModelPack = full.packs.first(where: { $0.id == "multi-model-vision" })
                let multiModelReady = (multiModelPack?.ready ?? false) && visionRtOk

                Section("PC Hardware & Model Folder") {
                    Text("PC folder: \(full.settings.model_folder)").font(.caption2).foregroundStyle(.secondary)
                    if let installedBytes = full.installed_models_bytes, installedBytes > 0 {
                        Text("Stored weights: \(ByteCountFormatter.string(fromByteCount: installedBytes, countStyle: .file))")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    if let gpus = full.hardware?.gpus, let first = gpus.first {
                        Text("GPU: \(first.name) (\((first.vram_total_mb ?? 0) / 1024) GB VRAM)").font(.caption)
                    }
                    if let note = full.hardware?.recommendation_note {
                        Text(note).font(.caption).foregroundStyle(VHotpotTheme.accent)
                    }
                    if let recPack = full.hardware?.recommended_pack {
                        Button("Apply Recommended Setup") {
                            let recMode = full.hardware?.recommended_review_mode ?? "selective"
                            let hasGpu = !(full.hardware?.gpus ?? []).isEmpty
                            let recVision = full.hardware?.recommended_use_vision_for_faces
                                ?? (multiModelReady && ((full.hardware?.gpus?.first?.vram_total_mb ?? 0) >= 10000))
                            initialized = false
                            selectedTagger = recPack
                            reviewMode = recMode
                            preferGpu = hasGpu
                            useVisionForFaces = recVision
                            combineAdultWithClip = true
                            Task {
                                await saveAI([
                                    "selected_tagger": recPack,
                                    "review_mode": recMode,
                                    "prefer_gpu": hasGpu,
                                    "use_vision_for_faces": recVision,
                                    "combine_adult_with_clip": true
                                ])
                            }
                        }
                        .buttonStyle(.bordered)
                        .font(.caption)
                    }
                }
    }

    @ViewBuilder
    private func updatesSection() -> some View {
                Section("AI Model Updates") {
                    Toggle("Auto-check updates every 24h", isOn: $autoCheckUpdates)
                        .onChange(of: autoCheckUpdates) { _, val in
                            if initialized { Task { await saveAI(["auto_check_model_updates": val]) } }
                        }
                    if let checkedAt = lastUpdateCheckAt {
                        Text("Last checked: \(Date(timeIntervalSince1970: checkedAt).formatted(date: .abbreviated, time: .shortened))")
                            .font(.caption2)
                            .foregroundStyle(VHotpotTheme.mutedSage)
                    } else {
                        Text("Last checked: Never checked")
                            .font(.caption2)
                            .foregroundStyle(VHotpotTheme.mutedSage)
                    }
                    Button(checkingUpdates ? "Checking…" : "Check for Updates") {
                        Task { await checkForUpdates(silent: false) }
                    }
                    .buttonStyle(.bordered)
                    .disabled(checkingUpdates)

                    if updatesAvailableCount > 0 {
                        Button(applyingUpdates ? "Applying…" : "Download & Apply All (\(updatesAvailableCount))") {
                            Task { await applyAllUpdates() }
                        }
                        .buttonStyle(.borderedProminent)
                        .buttonBorderShape(.capsule)
                        .tint(VHotpotTheme.accent)
                        .disabled(applyingUpdates)
                    }
                }
    }

    @ViewBuilder
    private func jobsHelpSection() -> some View {
                Section {
                    DisclosureGroup("How PC jobs use these settings") {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Folder Scan and Analyze does not detect faces. Incremental scan adds new or changed videos and relinks a moved or renamed file when one surviving copy uniquely matches size and quick hash. Full Scan and Analyze then re-analyzes tags.")
                                .font(VHotpotTheme.helperFont)
                                .foregroundStyle(.secondary)
                            Text("Face Scanning detects faces and stores embeddings. It does not call Vision Review. When a video is scanned, Face Scan finishes with Auto Grouping. If no video needed a new scan, grouping is left to Auto-Group.")
                                .font(VHotpotTheme.helperFont)
                                .foregroundStyle(.secondary)
                            Text("Actress Auto Grouping clusters saved faces. Re-run it after names, pins, or review decisions. Vision Review, when enabled and ready, checks close lookalike pairs only.")
                                .font(VHotpotTheme.helperFont)
                                .foregroundStyle(.secondary)
                            Text("Auto Tagging uses the active tagger. CLIP ViT-B/32 is the default. Adult catalogues work best with StashTag plus CLIP, or Adult-content ViT if StashTag is not installed.")
                                .font(VHotpotTheme.helperFont)
                                .foregroundStyle(.secondary)
                        }
                        .padding(.vertical, 4)
                    }
                }
    }

    @ViewBuilder
    private func taggingSection(_ full: AISettingsFullResponse) -> some View {
                Section("Video Auto-Tagging") {
                    let taggerPacks = full.packs.filter { $0.family != "face" }
                    let isAdultSelected = selectedTagger == "stashtag-adult-onnx"
                        || selectedTagger == "adult-content-vit"
                        || (taggerPacks.first(where: { $0.id == selectedTagger })?.tagger_category == "adult")
                    let isAdultOnnx = selectedTagger == "stashtag-adult-onnx" || selectedTagger == "adult-content-vit"

                    Picker("Tagging Style", selection: Binding(
                        get: {
                            if isAdultSelected { return "adult" }
                            if selectedTagger == "multi-model-vision" { return "review" }
                            return "general"
                        },
                        set: { style in
                            let target: String
                            if style == "adult" {
                                target = taggerPacks.first(where: { $0.id == "stashtag-adult-onnx" && $0.ready })?.id
                                    ?? taggerPacks.first(where: { $0.id == "adult-content-vit" && $0.ready })?.id
                                    ?? "stashtag-adult-onnx"
                            } else if style == "review" {
                                target = "multi-model-vision"
                            } else {
                                target = "clip-vit-b32"
                            }
                            selectedTagger = target
                        }
                    )) {
                        Text("Standard").tag("general")
                        Text("Adult").tag("adult")
                        Text("Vision").tag("review")
                    }
                    .pickerStyle(.segmented)

                    Picker("Active Model", selection: $selectedTagger) {
                        ForEach(taggerPacks) { p in
                            let cat = (p.tagger_category == "adult") ? " [Adult]" : ((p.id == "multi-model-vision" || p.tagger_category == "review") ? " [Review]" : "")
                            Text("\(p.name)\(cat) (\(p.ready ? "Ready" : p.state))").tag(p.id)
                        }
                    }
                    .onChange(of: selectedTagger) { _, val in
                        previewResult = nil
                        if initialized { Task { await saveAI(["selected_tagger": val]) } }
                    }

                    if let activePack = taggerPacks.first(where: { $0.id == selectedTagger }) {
                        Text(activePack.purpose).font(.caption2).foregroundStyle(.secondary)
                    }

                    if isAdultOnnx {
                        Toggle("Pair Adult Tagger with CLIP scene & attire tags", isOn: $combineAdultWithClip)
                            .onChange(of: combineAdultWithClip) { _, val in
                                if initialized { Task { await saveAI(["combine_adult_with_clip": val]) } }
                            }
                    }

                    DisclosureGroup("About Multi-Model Vision Review") {
                        Text("Runs Qwen2.5-VL 7B → MiniCPM-V 4.5 → Qwen3.5-9B sequentially via llama-server (one model in VRAM at a time, ~10.5 GB peak VRAM). Best on 20–32 GB GPUs in Selective mode as a second opinion for borderline Auto Grouping pairs. Face Scan does not use these models. For bulk tagging, use StashTag plus CLIP, or CLIP ViT-B/32.")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .padding(.vertical, 4)
                    }

                    if let r = full.active_readiness {
                        Text(r.ready ? "Ready: \(r.model_name ?? selectedTagger)" : "Blocked: \((r.reasons ?? []).joined(separator: "; "))")
                            .font(.caption)
                            .foregroundStyle(r.ready ? VHotpotTheme.success : VHotpotTheme.danger)
                        if !r.ready, let activePack = taggerPacks.first(where: { $0.id == selectedTagger }) {
                            Button("Download \(activePack.name) on PC") {
                                Task { await dlAction(activePack.id, "download") }
                            }
                            .buttonStyle(.borderedProminent)
                            .buttonBorderShape(.capsule)
                            .tint(VHotpotTheme.accent)
                            .font(.caption)
                        }
                    }
                }
    }

    @ViewBuilder
    private func facePipelineSection(_ full: AISettingsFullResponse) -> some View {
                let visionRtOk = full.vision_runtime_available ?? true
                let multiModelPack = full.packs.first(where: { $0.id == "multi-model-vision" })
                let multiModelReady = (multiModelPack?.ready ?? false) && visionRtOk

                Section("Face AI & Actress Grouping Pipeline") {
                    Text("1. Detect (SCRFD / YuNet) → 2. Filter occluded faces & co-stars → 3. Embed (ArcFace W600K + SFace) → 4. Group with AS-Norm & graph constraints.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)

                    if let stack = full.face_ensemble_stack {
                        Text("Active: \(stack.detector) · \(stack.backbones.joined(separator: " + ")) · \(stack.active_provider)")
                            .font(.caption2)
                            .foregroundStyle(VHotpotTheme.success)
                    }

                    Toggle("Prioritize female actress over male co-stars (age-free)", isOn: $filterMaleCostars)
                        .onChange(of: filterMaleCostars) { _, val in
                            if initialized { Task { await saveAI(["filter_male_costars": val]) } }
                        }
                    Toggle("Hide unnamed 0-video male co-star cards", isOn: $hideMaleCostarGroups)
                        .onChange(of: hideMaleCostarGroups) { _, val in
                            if initialized { Task { await saveAI(["hide_male_costar_groups": val]) } }
                        }
                    Toggle("Use Multi-model Vision (2×2) for borderline faces", isOn: $useVisionForFaces)
                        .onChange(of: useVisionForFaces) { _, val in
                            if initialized { Task { await saveAI(["use_vision_for_faces": val]) } }
                        }
                    if selectedTagger == "multi-model-vision" || useVisionForFaces {
                        Picker("Review Mode", selection: $reviewMode) {
                            Text("Selective review (Default)").tag("selective")
                            Text("Qwen-only (~6 GB)").tag("qwen_only")
                            Text("Full review (All 3 models)").tag("full_review")
                        }
                        .onChange(of: reviewMode) { _, val in
                            if initialized { Task { await saveAI(["review_mode": val]) } }
                        }
                        if !multiModelReady {
                            Text(visionRtOk
                                ? "Multi-model weights not installed yet — download the pack below to enable VLM review."
                                : "llama-server runtime is missing on PC.")
                                .font(.caption2)
                                .foregroundStyle(VHotpotTheme.warning)
                        }
                    }

                    DisclosureGroup("Advanced Face & Hardware Pipeline", isExpanded: $showAdvancedPipeline) {
                        Toggle("SCRFD-10GF + 512-D Face Ensemble", isOn: $faceEnsembleEnabled)
                            .onChange(of: faceEnsembleEnabled) { _, val in
                                if initialized { Task { await saveAI(["face_ensemble_enabled": val]) } }
                            }
                        Toggle("Tilted face detection (±40° / ±90°)", isOn: $enableRotatedDetection)
                            .onChange(of: enableRotatedDetection) { _, val in
                                if initialized { Task { await saveAI(["enable_rotated_face_detection": val]) } }
                            }
                        Toggle("Temporal micro-burst tracklets", isOn: $enableTemporalTracklets)
                            .onChange(of: enableTemporalTracklets) { _, val in
                                if initialized { Task { await saveAI(["enable_temporal_tracklets": val]) } }
                            }
                        Toggle("AS-Norm & constrained graph clustering", isOn: $enableAsnormGraph)
                            .onChange(of: enableAsnormGraph) { _, val in
                                if initialized { Task { await saveAI(["enable_asnorm_graph_clustering": val]) } }
                            }
                        Toggle("Prefer PC GPU / DirectML acceleration", isOn: $preferGpu)
                            .onChange(of: preferGpu) { _, val in
                                if initialized { Task { await saveAI(["prefer_gpu": val]) } }
                            }
                        Button("Reset to Recommended Defaults") {
                            Task {
                                await saveAI([
                                    "face_ensemble_enabled": true,
                                    "filter_male_costars": true,
                                    "hide_male_costar_groups": false,
                                    "enable_rotated_face_detection": true,
                                    "enable_temporal_tracklets": true,
                                    "enable_asnorm_graph_clustering": true,
                                    "prefer_gpu": true
                                ])
                            }
                        }
                        .font(.caption)
                    }
                }
    }

    @ViewBuilder
    private func analysisSection(_ full: AISettingsFullResponse) -> some View {
                Section("Tag Existing Videos") {
                    Text("Catalogue Analysis adds searchable tags to videos already on the PC. Use Folder Scan to find new or changed files. Full Scan and Analyze also runs tagging when the model is ready.")
                        .font(VHotpotTheme.helperFont)
                        .foregroundStyle(.secondary)
                    Text("Face Scan and Auto Grouping run separately in Actresses. Tagging is optional.")
                        .font(VHotpotTheme.helperFont)
                        .foregroundStyle(.secondary)
                    Picker("Scope", selection: $analysisScope) {
                        Text("All Folders").tag("all")
                        Text("Specific Folder").tag("source")
                    }
                    .pickerStyle(.segmented)
                    .onChange(of: analysisScope) { _, _ in previewResult = nil }

                    if analysisScope == "source" {
                        Picker("Folder", selection: $analysisSourceId) {
                            Text("Choose folder…").tag(Optional<Int>.none)
                            ForEach(appState.syncStore.sources) { src in
                                Text(src.name).tag(Optional(src.id))
                            }
                        }
                        .onChange(of: analysisSourceId) { _, _ in previewResult = nil }
                    }

                    Toggle("Retag videos last processed by this model", isOn: $includePrevAnalyzed)
                        .onChange(of: includePrevAnalyzed) { _, _ in previewResult = nil }

                    let scopeInvalid = analysisScope == "source" && analysisSourceId == nil
                    Button("Preview Video Count") { Task { await previewAnalysis() } }
                        .disabled(scopeInvalid)
                    Button("Tag Videos on PC") { Task { await runAnalysis() } }
                        .disabled(!(full.active_readiness?.ready ?? false) || scopeInvalid)

                    if let pr = previewResult {
                        VStack(alignment: .leading, spacing: 3) {
                            Text("Videos to analyze: \(pr.video_count) (prev by this model: \(pr.previously_analyzed_count))")
                            Text("Model: \(pr.model_name) (\(pr.review_mode))")
                            Text(pr.ready ? "Readiness: Verified & Ready" : "Blocked: \((pr.reasons ?? []).joined(separator: "; "))")
                        }
                        .font(.caption)
                    }
                }
    }

    @ViewBuilder
    private func packsSection(_ full: AISettingsFullResponse) -> some View {
                let visionRtOk = full.vision_runtime_available ?? true

                Section("Local Model Packs") {
                    Picker("Filter", selection: $packFilter) {
                        Text("All").tag("all")
                        Text("Tags").tag("tagging")
                        Text("Faces").tag("face")
                        Text("Ready").tag("installed")
                    }
                    .pickerStyle(.segmented)

                    let visiblePacks = full.packs.filter { p in
                        if p.deprecated == true && !p.ready { return false }
                        switch packFilter {
                        case "tagging": return p.family != "face"
                        case "face": return p.family == "face"
                        case "installed": return p.ready
                        default: return true
                        }
                    }

                    ForEach(visiblePacks) { pack in
                        let dl = liveDownloads[pack.id] ?? full.downloads[pack.id]
                        let dlIsActiveOrBlocked = dl.map {
                            ["Connecting", "Downloading", "Verifying", "Paused", "Failed"].contains($0.state)
                        } ?? false
                        let effectiveState = dlIsActiveOrBlocked
                            ? dl!.state
                            : ((dl?.state == "Ready" && !pack.ready)
                                ? pack.state
                                : ((dl?.state != nil && dl?.state != "Not Installed") ? dl!.state : pack.state))
                        let isActiveDl = effectiveState == "Downloading" || effectiveState == "Connecting" || effectiveState == "Verifying"
                        let isTaggerPack = pack.family == "tagger" || pack.family == "vision_review"
                        let isActiveTagger = isTaggerPack && selectedTagger == pack.id

                        VStack(alignment: .leading, spacing: 6) {
                            HStack(alignment: .top, spacing: 8) {
                                Text(pack.name)
                                    .fontWeight(.semibold)
                                    .lineLimit(2)
                                Spacer(minLength: 4)
                                Text(effectiveState)
                                    .font(VHotpotTheme.badgeFont)
                                    .lineLimit(1)
                                    .fixedSize(horizontal: true, vertical: false)
                                    .foregroundStyle(effectiveState == "Ready" ? VHotpotTheme.success : (effectiveState == "Failed" ? VHotpotTheme.danger : VHotpotTheme.mutedSage))
                            }
                            let metaParts: [String] = [
                                (pack.is_included == true || pack.source_location == "bundled") ? (pack.source_location == "override" ? "Included (Updated)" : "Included") : "Downloadable",
                                isActiveTagger ? "Active" : nil,
                                pack.id == "multi-model-vision" ? (visionRtOk ? "llama-server ready" : "runtime missing") : nil,
                                ByteCountFormatter.string(fromByteCount: pack.total_download_bytes, countStyle: .file),
                            ].compactMap { $0 }
                            Text(metaParts.joined(separator: " · "))
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                            Text(pack.purpose)
                                .font(VHotpotTheme.helperFont)
                                .foregroundStyle(.secondary)
                            if pack.update_available, let reason = pack.update_reason {
                                Text(reason).font(.caption2).foregroundStyle(VHotpotTheme.warning)
                            }
                            if let dl, isActiveDl {
                                ProgressView(value: min(1.0, max(0.0, dl.percent / 100.0)))
                                HStack(spacing: 8) {
                                    Text("\(Int(dl.percent))%\(formatSpeed(dl.speed_bps).map { " · \($0)" } ?? "")")
                                        .font(.caption2.monospacedDigit())
                                    Spacer()
                                    Button("Pause") { Task { await dlAction(pack.id, "pause") } }
                                        .buttonStyle(.bordered)
                                        .controlSize(.small)
                                        .lineLimit(1)
                                        .fixedSize(horizontal: true, vertical: false)
                                        .font(.caption)
                                    Button("Cancel", role: .destructive) { Task { await dlAction(pack.id, "cancel") } }
                                        .buttonStyle(.bordered)
                                        .controlSize(.small)
                                        .lineLimit(1)
                                        .fixedSize(horizontal: true, vertical: false)
                                        .font(.caption)
                                }
                            } else {
                                if let err = dl?.error, effectiveState == "Failed" {
                                    Text(err).font(.caption2).foregroundStyle(VHotpotTheme.danger)
                                }
                                ScrollView(.horizontal, showsIndicators: false) {
                                    HStack(spacing: 8) {
                                        if isTaggerPack && pack.ready && !isActiveTagger {
                                            Button("Set Active") {
                                                selectedTagger = pack.id
                                            }
                                            .buttonStyle(.bordered)
                                            .controlSize(.small)
                                            .lineLimit(1)
                                            .fixedSize(horizontal: true, vertical: false)
                                            .font(.caption)
                                        }

                                        if !pack.ready || pack.update_available || effectiveState == "Paused" || effectiveState == "Failed" {
                                            Button(effectiveState == "Paused" ? "Resume" : (effectiveState == "Failed" ? "Retry" : (pack.update_available ? "Update" : "Download"))) {
                                                Task { await dlAction(pack.id, "download") }
                                            }
                                            .buttonStyle(.borderedProminent)
                                            .controlSize(.small)
                                            .lineLimit(1)
                                            .fixedSize(horizontal: true, vertical: false)
                                            .buttonBorderShape(.capsule)
                                            .tint(VHotpotTheme.accent)
                                            .font(.caption)
                                        }

                                        if effectiveState == "Paused" {
                                            Button("Cancel", role: .destructive) {
                                                Task { await dlAction(pack.id, "cancel") }
                                            }
                                            .buttonStyle(.bordered)
                                            .controlSize(.small)
                                            .lineLimit(1)
                                            .fixedSize(horizontal: true, vertical: false)
                                            .font(.caption)
                                        }

                                        if pack.can_uninstall == true {
                                            Button(pack.source_location == "override" ? "Revert" : "Remove", role: .destructive) {
                                                packPendingRemoval = pack
                                            }
                                            .buttonStyle(.bordered)
                                            .controlSize(.small)
                                            .lineLimit(1)
                                            .fixedSize(horizontal: true, vertical: false)
                                            .font(.caption)
                                        }
                                    }
                                }
                            }
                        }
                        .padding(.vertical, 3)
                    }
                }
    }

    private func pollDownloadsOnce() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        struct DownloadsResp: Decodable, Sendable { let downloads: [String: DownloadStatusDTO] }
        if let res: DownloadsResp = try? await client.request(
            path: "/api/ai/models/downloads", sessionToken: tok, profile: appState.activeProfile, epoch: appState.sessionEpoch
        ) {
            self.liveDownloads = res.downloads
        }
    }

    private func hydrate() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let seq = settingsSeq
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        if saveInFlight > 0 { return }
        do {
            let res: AISettingsFullResponse = try await client.request(
                path: "/api/ai/settings", sessionToken: tok, profile: profile, epoch: epoch
            )
            guard seq == settingsSeq, saveInFlight == 0, profile == appState.activeProfile, epoch == appState.sessionEpoch else { return }
            initialized = false
            self.full = res
            self.liveDownloads = res.downloads
            self.selectedTagger = res.settings.selected_tagger
            self.combineAdultWithClip = res.settings.combine_adult_with_clip ?? true
            self.preferGpu = res.settings.prefer_gpu ?? true
            self.reviewMode = res.settings.review_mode
            self.useVisionForFaces = res.settings.use_vision_for_faces
            self.faceEnsembleEnabled = res.settings.face_ensemble_enabled ?? true
            self.filterMaleCostars = res.settings.filter_male_costars ?? true
            self.hideMaleCostarGroups = res.settings.hide_male_costar_groups ?? false
            appState.hideMaleCostarGroups = self.hideMaleCostarGroups
            self.enableRotatedDetection = res.settings.enable_rotated_face_detection ?? true
            self.enableTemporalTracklets = res.settings.enable_temporal_tracklets ?? true
            self.enableAsnormGraph = res.settings.enable_asnorm_graph_clustering ?? true
            self.autoCheckUpdates = res.settings.auto_check_model_updates ?? true
            self.lastUpdateCheckAt = res.settings.last_model_update_check_at
            self.updatesAvailableCount = res.updates_available_count ?? 0
            await Task.yield()
            initialized = true

            let key = "\(appState.activeProfile.rawValue):\(appState.sessionEpoch)"
            if res.auto_check_due == true, didAutoCheckKey != key {
                didAutoCheckKey = key
                Task { await checkForUpdates(silent: true) }
            }
        } catch {
            appState.handleAPIError(error)
        }
    }

    private func saveAI(_ patch: [String: Any]) async {
        pendingAIPatches.append(patch)
        if saveInFlight > 0 { return }
        while !pendingAIPatches.isEmpty {
            let next = pendingAIPatches.removeFirst()
            await performSaveAI(next)
        }
    }

    private func performSaveAI(_ patch: [String: Any]) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        settingsSeq += 1
        let seq = settingsSeq
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        saveInFlight += 1
        defer { saveInFlight = max(0, saveInFlight - 1) }
        do {
            let body = try JSONSerialization.data(withJSONObject: patch)
            let res: AISettingsFullResponse = try await client.request(
                path: "/api/ai/settings", method: "PUT", body: body, sessionToken: tok, profile: profile, epoch: epoch
            )
            guard seq == settingsSeq, profile == appState.activeProfile, epoch == appState.sessionEpoch else { return }
            self.full = res
            self.liveDownloads = res.downloads
            initialized = false
            self.selectedTagger = res.settings.selected_tagger
            self.combineAdultWithClip = res.settings.combine_adult_with_clip ?? true
            self.preferGpu = res.settings.prefer_gpu ?? true
            self.reviewMode = res.settings.review_mode
            self.useVisionForFaces = res.settings.use_vision_for_faces
            self.faceEnsembleEnabled = res.settings.face_ensemble_enabled ?? true
            self.filterMaleCostars = res.settings.filter_male_costars ?? true
            self.hideMaleCostarGroups = res.settings.hide_male_costar_groups ?? false
            appState.hideMaleCostarGroups = self.hideMaleCostarGroups
            self.enableRotatedDetection = res.settings.enable_rotated_face_detection ?? true
            self.enableTemporalTracklets = res.settings.enable_temporal_tracklets ?? true
            self.enableAsnormGraph = res.settings.enable_asnorm_graph_clustering ?? true
            self.autoCheckUpdates = res.settings.auto_check_model_updates ?? true
            self.lastUpdateCheckAt = res.settings.last_model_update_check_at
            self.updatesAvailableCount = res.updates_available_count ?? 0
            self.previewResult = nil
            statusBanner = "AI settings saved on PC."
            await Task.yield()
            initialized = true
        } catch {
            guard seq == settingsSeq, profile == appState.activeProfile, epoch == appState.sessionEpoch else { return }
            if self.full != nil { initialized = true }
            appState.handleAPIError(error)
        }
    }

    private func previewAnalysis() async {
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        let source = analysisSourceId
        let model = selectedTagger
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        if analysisScope == "source" && analysisSourceId == nil {
            statusBanner = "Select a source folder first."
            return
        }
        do {
            var payload: [String: Any] = [
                "scope": analysisScope,
                "include_previously_analyzed": includePrevAnalyzed
            ]
            if analysisScope == "source", let sid = analysisSourceId {
                payload["source_id"] = sid
            }
            let body = try JSONSerialization.data(withJSONObject: payload)
            let res: AnalysisPreviewDTO = try await client.request(
                path: "/api/ai/analysis/preview", method: "POST", body: body, sessionToken: tok, profile: appState.activeProfile, epoch: appState.sessionEpoch
            )
            guard profile == appState.activeProfile, epoch == appState.sessionEpoch,
                  source == analysisSourceId, model == selectedTagger, res.scope == analysisScope,
                  res.include_previously_analyzed == includePrevAnalyzed else { return }
            self.previewResult = res
        } catch {
            appState.handleAPIError(error)
            statusBanner = error.localizedDescription
        }
    }

    private func runAnalysis() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        if analysisScope == "source" && analysisSourceId == nil {
            statusBanner = "Select a source folder first."
            return
        }
        do {
            var payload: [String: Any] = [
                "scope": analysisScope,
                "include_previously_analyzed": includePrevAnalyzed,
                "blocking": false
            ]
            if analysisScope == "source", let sid = analysisSourceId {
                payload["source_id"] = sid
            }
            let body = try JSONSerialization.data(withJSONObject: payload)
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/ai/analysis/run", method: "POST", body: body, sessionToken: tok, profile: appState.activeProfile, epoch: appState.sessionEpoch
            )
            previewResult = nil
            statusBanner = "Video tagging queued on Windows PC."
        } catch {
            appState.handleAPIError(error)
            statusBanner = error.localizedDescription
        }
    }

    private func checkForUpdates(silent: Bool) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        checkingUpdates = true
        defer { checkingUpdates = false }
        do {
            let body = try JSONSerialization.data(withJSONObject: ["scope": "all"])
            let res: ModelUpdatesCheckResponse = try await client.request(
                path: "/api/ai/models/check-updates",
                method: "POST",
                body: body,
                sessionToken: tok,
                profile: appState.activeProfile,
                epoch: appState.sessionEpoch
            )
            self.lastUpdateCheckAt = res.checked_at
            self.updatesAvailableCount = res.updates_available_count
            await hydrate()
            if !silent || res.updates_available_count > 0 {
                if res.updates_available_count > 0 {
                    statusBanner = "Found \(res.updates_available_count) model update(s) ready to download & apply."
                } else if let errs = res.errors, !errs.isEmpty {
                    let preview = errs.prefix(2).map { "\($0.key): \($0.value)" }.joined(separator: " · ")
                    statusBanner = "Checked \(res.checked_count) pack(s) with warnings (\(preview))."
                } else {
                    statusBanner = "Checked \(res.checked_count) model pack(s) — all up to date."
                }
            }
        } catch {
            appState.handleAPIError(error)
            if !silent {
                statusBanner = error.localizedDescription
            }
        }
    }

    private func applyAllUpdates() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        applyingUpdates = true
        defer { applyingUpdates = false }
        do {
            let empty: [String: Any] = [:]
            let body = try JSONSerialization.data(withJSONObject: empty)
            let res: ModelUpdatesApplyResponse = try await client.request(
                path: "/api/ai/models/apply-updates",
                method: "POST",
                body: body,
                sessionToken: tok,
                profile: appState.activeProfile,
                epoch: appState.sessionEpoch
            )
            statusBanner = res.count > 0
                ? "Downloading & applying updates on PC: \(res.started.joined(separator: ", "))."
                : "No model updates waiting."
            await pollDownloadsOnce()
            await hydrate()
        } catch {
            appState.handleAPIError(error)
            statusBanner = error.localizedDescription
        }
    }

    private func dlAction(_ packId: String, _ action: String) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        struct DLActionResp: Decodable, Sendable { let download: DownloadStatusDTO }
        do {
            let res: DLActionResp = try await client.request(
                path: "/api/ai/models/\(packId)/\(action)", method: "POST", sessionToken: tok, profile: appState.activeProfile, epoch: appState.sessionEpoch
            )
            liveDownloads[packId] = res.download
            if res.download.state == "Ready" || action == "cancel" {
                await hydrate()
            }
        } catch {
            appState.handleAPIError(error)
            statusBanner = error.localizedDescription
        }
    }

    private func uninstallPack(_ pack: ModelPackDTO) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        struct UninstallResp: Decodable, Sendable { let action: String; let freed_bytes: Int64 }
        do {
            let res: UninstallResp = try await client.request(
                path: "/api/ai/models/\(pack.id)", method: "DELETE", sessionToken: tok, profile: appState.activeProfile, epoch: appState.sessionEpoch
            )
            let freed = ByteCountFormatter.string(fromByteCount: res.freed_bytes, countStyle: .file)
            statusBanner = res.action == "reverted_to_bundled"
                ? "Reverted \(pack.name) to bundled weights (freed \(freed))."
                : "Removed \(pack.name) weights (freed \(freed))."
            await hydrate()
        } catch {
            appState.handleAPIError(error)
            statusBanner = error.localizedDescription
        }
    }
}

struct CompanionJobsView: View {
    @EnvironmentObject private var appState: AppState
    @State private var jobs: [JobDTO] = []
    @State private var filter: String = "all"
    @State private var statusBanner: String?

    private var activeJobs: [JobDTO] {
        jobs.filter { $0.status == "running" || $0.status == "queued" }
    }

    private var finishedJobs: [JobDTO] {
        let base = jobs.filter { $0.status != "running" && $0.status != "queued" }
        switch filter {
        case "completed": return base.filter { $0.status == "completed" }
        case "failed": return base.filter { $0.status == "failed" || $0.status == "cancelled" }
        default: return base
        }
    }

    private var totalFinishedCount: Int {
        jobs.filter { $0.status != "running" && $0.status != "queued" }.count
    }

    private func friendlyJobName(_ raw: String) -> String {
        switch raw {
        case "face_auto_group", "auto_group_faces": return "Auto-Group Saved Faces"
        case "face_scan_folder", "scan_faces_folder": return "Face Scan (Folder)"
        case "face_scan_new", "scan_faces_new": return "Face Scan (New Videos)"
        case "catalogue_analysis", "ai_catalogue_analysis": return "AI Catalogue Analysis"
        case "scan_incremental": return "Scan New / Changed Videos"
        case "scan_full": return "Full Scan and Analyze"
        case "bulk_sheets": return "Bulk Screenshot Sheets"
        case "bulk_stills": return "Bulk Stills / Covers"
        case "thumbnail_refresh": return "Refresh Thumbnails"
        case "duplicate_index": return "Duplicate Indexing"
        case "check_model_updates": return "Check Model Updates"
        default:
            return raw.replacingOccurrences(of: "_", with: " ").capitalized
        }
    }

    private func statusColor(_ status: String) -> Color {
        switch status {
        case "running", "queued": return VHotpotTheme.accent
        case "completed": return VHotpotTheme.success
        case "failed": return VHotpotTheme.danger
        default: return VHotpotTheme.mutedSage
        }
    }

    private func elapsedLabel(_ job: JobDTO) -> String? {
        guard let start = job.started_at, start > 0 else { return nil }
        let end = job.finished_at ?? Date().timeIntervalSince1970
        let secs = max(0, Int(end - start))
        if secs < 60 { return "\(secs)s" }
        if secs < 3600 { return "\(secs / 60)m \(secs % 60)s" }
        return "\(secs / 3600)h \((secs % 3600) / 60)m"
    }

    private func startedTimeLabel(_ job: JobDTO) -> String? {
        guard let start = job.started_at, start > 0 else { return nil }
        return Date(timeIntervalSince1970: start).formatted(date: .omitted, time: .shortened)
    }

    @ViewBuilder
    private func jobRow(_ j: JobDTO, isActive: Bool) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .center, spacing: 8) {
                Text(friendlyJobName(j.job_type))
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(VHotpotTheme.primaryText)
                    .lineLimit(2)
                Spacer(minLength: 4)
                Text(j.status.uppercased())
                    .font(VHotpotTheme.badgeFont)
                    .lineLimit(1)
                    .fixedSize(horizontal: true, vertical: false)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(statusColor(j.status).opacity(0.14))
                    .foregroundStyle(statusColor(j.status))
                    .clipShape(Capsule())
                if isActive {
                    Button("Cancel", role: .destructive) { Task { await cancelJob(j.id) } }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .lineLimit(1)
                        .fixedSize(horizontal: true, vertical: false)
                        .font(.caption2)
                } else {
                    Button {
                        Task { await dismissJob(j.id) }
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Dismiss activity")
                }
            }
            if !j.stage.isEmpty {
                Text(j.stage).font(.caption).foregroundStyle(.primary)
            }
            if isActive {
                HStack(spacing: 8) {
                    ProgressView(value: min(1.0, max(0.0, j.progress)))
                        .tint(VHotpotTheme.accent)
                    Text("\(Int((j.progress * 100).rounded()))%")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(VHotpotTheme.mutedSage)
                }
            }
            HStack(spacing: 10) {
                if let t = startedTimeLabel(j) {
                    Label(t, systemImage: "clock").font(.caption2).foregroundStyle(.secondary)
                }
                if let dur = elapsedLabel(j) {
                    Text("Elapsed: \(dur)").font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                }
            }
            if let err = j.error, !err.isEmpty {
                Text(err).font(.caption2).foregroundStyle(VHotpotTheme.danger)
            }
            if let sum = j.summary, !sum.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        if let fd = sum["face_detections"]?.intValue { summaryChip("Faces: \(fd)") }
                        if let gs = sum["groups_split"]?.intValue, gs > 0 { summaryChip("Split: \(gs)") }
                        if let gm = sum["groups_merged"]?.intValue { summaryChip("Merged: \(gm)") }
                        if let fa = sum["filename_assisted_merges"]?.intValue, fa > 0 { summaryChip("Filename: \(fa)") }
                        if let fo = sum["folder_assisted_merges"]?.intValue, fo > 0 { summaryChip("Folder: \(fo)") }
                        if let vc = sum["vision_calls"]?.intValue { summaryChip("Vision: \(vc)") }
                        if let gen = sum["generated"]?.intValue { summaryChip("Generated: \(gen)") }
                        if let refreshed = sum["refreshed"]?.intValue { summaryChip("Refreshed: \(refreshed)") }
                        if let locked = sum["skipped_locked"]?.intValue { summaryChip("Locked, kept: \(locked)") }
                        if let added = sum["added"]?.intValue { summaryChip("Added: \(added)") }
                        if let up = sum["updated"]?.intValue { summaryChip("Updated: \(up)") }
                        if let relinked = sum["relinked"]?.intValue, relinked > 0 { summaryChip("Relinked: \(relinked)") }
                        if let analyzed = sum["analyzed"]?.intValue { summaryChip("Analyzed: \(analyzed)") }
                        if let aiAnalyzed = sum["ai_analyzed"]?.intValue { summaryChip("AI analyzed: \(aiAnalyzed)") }
                        if sum["ai_failed"] == nil, let failed = sum["failed"]?.intValue, failed > 0 { summaryChip("Failed: \(failed)") }
                        if case let .array(failures)? = sum["failures"], !failures.isEmpty {
                            let labels = failures.prefix(4).compactMap { item -> String? in
                                guard case let .object(row) = item else { return nil }
                                let vid = row["video_id"]?.intValue
                                let err = row["error"]?.stringValue
                                if let vid { return err?.isEmpty == false ? "#\(vid) \(err!)" : "#\(vid)" }
                                return err
                            }
                            if !labels.isEmpty { summaryChip("Failed videos: \(labels.joined(separator: "; "))") }
                        }
                        if let aiFailed = sum["ai_failed"]?.intValue, aiFailed > 0 { summaryChip("AI failed: \(aiFailed)") }
                        if let skipped = sum["videos_skipped"]?.intValue, skipped > 0 { summaryChip("Skipped: \(skipped)") }
                        if case let .array(errors)? = sum["errors"], !errors.isEmpty { summaryChip("Analysis errors: \(errors.count)") }
                        if case let .array(warnings)? = sum["warnings"], !warnings.isEmpty { summaryChip("Scan warnings: \(warnings.count)") }
                        if let visionWarning = sum["vision_warning"]?.stringValue, !visionWarning.isEmpty { summaryChip(visionWarning) }
                        if let analysisWarning = sum["analysis_warning"]?.stringValue, !analysisWarning.isEmpty { summaryChip(analysisWarning) }
                        if sum["grouping_skipped"]?.boolValue == true { summaryChip("Grouping skipped") }
                    }
                }
            }
        }
        .padding(.vertical, 4)
    }

    private func summaryChip(_ text: String) -> some View {
        Text(text)
            .font(.caption2)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(VHotpotTheme.chipFill)
            .foregroundStyle(VHotpotTheme.mutedSage)
            .clipShape(RoundedRectangle(cornerRadius: 5))
    }

    var body: some View {
        List {
            if let banner = statusBanner {
                Section {
                    Text(banner).font(.caption).foregroundStyle(VHotpotTheme.accent)
                }
            }

            if !activeJobs.isEmpty {
                Section("Active Tasks (\(activeJobs.count))") {
                    ForEach(activeJobs) { j in
                        jobRow(j, isActive: true)
                    }
                }
            }

            Section {
                Picker("Filter", selection: $filter) {
                    Text("All").tag("all")
                    Text("Completed").tag("completed")
                    Text("Failed").tag("failed")
                }
                .pickerStyle(.segmented)
                .listRowInsets(EdgeInsets(top: 6, leading: 12, bottom: 6, trailing: 12))

                if finishedJobs.isEmpty {
                    Text(totalFinishedCount == 0 ? "No recent activity yet." : "No tasks match this filter.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .padding(.vertical, 8)
                } else {
                    ForEach(finishedJobs) { j in
                        jobRow(j, isActive: false)
                    }
                }
            } header: {
                Text("Recent Activity (\(finishedJobs.count))")
            }
        }
        .scrollContentBackground(.hidden)
        .background(LiquidGlassAmbientBackground())
        .navigationTitle("Job Status")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Button(role: .destructive) {
                    Task { await clearFinishedJobs() }
                } label: {
                    Label("Clear", systemImage: "trash")
                }
                .disabled(totalFinishedCount == 0)
            }
        }
        .refreshable { await loadJobs() }
        .task(id: "\(appState.activeProfile.rawValue):\(appState.sessionEpoch)") {
            self.jobs = []
            self.statusBanner = nil
            await loadJobs()
            var idleTicks = 0
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(2))
                if Task.isCancelled { break }
                // Keep checking slowly while idle so jobs started on the PC still appear.
                idleTicks += 1
                if idleTicks >= 5 || jobs.contains(where: { $0.status == "running" || $0.status == "queued" }) {
                    idleTicks = 0
                    await loadJobs()
                }
            }
        }
    }

    private func loadJobs() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let res: JobsResponse = try await client.request(
                path: "/api/jobs", sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            self.jobs = res.jobs
            appState.activeJobCount = res.jobs.filter { $0.status == "running" || $0.status == "queued" }.count
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func cancelJob(_ id: String) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/jobs/\(id)/cancel", method: "POST", sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            await loadJobs()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
        }
    }

    private func dismissJob(_ id: String) async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let _: IgnoredJSONResponse = try await client.request(
                path: "/api/jobs/\(id)", method: "DELETE", sessionToken: tok, profile: profile, epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            await loadJobs()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
            statusBanner = error.localizedDescription
        }
    }

    private func clearFinishedJobs() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
        let profile = appState.activeProfile
        let epoch = appState.sessionEpoch
        do {
            let empty: [String: Any] = [:]
            let body = try JSONSerialization.data(withJSONObject: empty)
            let res: JobsClearResponse = try await client.request(
                path: "/api/jobs/clear",
                method: "POST",
                body: body,
                sessionToken: tok,
                profile: profile,
                epoch: epoch
            )
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            statusBanner = res.cleared > 0
                ? "Cleared \(res.cleared) finished \(res.cleared == 1 ? "activity" : "activities")."
                : "No finished activities to clear."
            await loadJobs()
        } catch {
            guard appState.activeProfile == profile, appState.sessionEpoch == epoch else { return }
            appState.handleAPIError(error)
            statusBanner = error.localizedDescription
        }
    }
}

struct CompanionSecuritySettingsView: View {
    @EnvironmentObject private var appState: AppState
    @AppStorage("vh_ios_appearance") private var appearanceMode: String = "system"
    @State private var newPasscode = ""
    @State private var cacheBytes: Int64 = 0
    @State private var cacheNotice: String?
    @State private var showEditAddress = false
    @State private var showUnpairConfirm = false

    var body: some View {
        Form {
            Section("Appearance") {
                Picker("Theme", selection: $appearanceMode) {
                    Text("System").tag("system")
                    Text("Light").tag("light")
                    Text("Dark").tag("dark")
                }
                .pickerStyle(.segmented)
                .tint(VHotpotTheme.accent)
            }

            Section("Quick Sign-In & Biometrics") {
                HStack {
                    Text("\(BiometricAuthHelper.biometryDisplayName) PC Sign-In")
                    Spacer()
                    Text(appState.hasQuickLoginSaved ? "Enabled" : "Off")
                        .font(.caption)
                        .foregroundStyle(appState.hasQuickLoginSaved ? VHotpotTheme.success : .secondary)
                }
                if appState.hasQuickLoginSaved {
                    Button("Clear Saved PC Sign-In Password", role: .destructive) {
                        appState.clearQuickLoginPassword()
                    }
                }
                HStack {
                    Text("\(BiometricAuthHelper.biometryDisplayName) Super User Unlock")
                    Spacer()
                    Text(appState.hasSuperUserQuickUnlockSaved ? "Enabled" : "Off")
                        .font(.caption)
                        .foregroundStyle(appState.hasSuperUserQuickUnlockSaved ? VHotpotTheme.success : .secondary)
                }
                if appState.hasSuperUserQuickUnlockSaved {
                    Button("Disable Super User Quick Unlock", role: .destructive) {
                        appState.clearSuperUserQuickUnlock()
                    }
                }
            }

            Section("Local Cache & Delta Sync") {
                LabeledContent("Synced catalogue") {
                    Text("\(appState.syncStore.syncedVideoCount) videos · \(appState.syncStore.syncedActressCount) actresses")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                LabeledContent("Revision & cache") {
                    Text("rev #\(appState.syncStore.lastRev) · \(ByteCountFormatter.string(fromByteCount: cacheBytes, countStyle: .file))")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                if let err = appState.syncStore.lastSyncError {
                    Text(err).font(.caption2).foregroundStyle(VHotpotTheme.danger)
                }
                if let notice = cacheNotice {
                    Text(notice).font(.caption2).foregroundStyle(VHotpotTheme.accent)
                }
                Button(appState.syncStore.isSyncing ? "Syncing…" : "Sync New Changes") {
                    Task {
                        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
                        if let authErr = await appState.syncStore.syncDelta(client: client, token: tok, profile: appState.activeProfile, epoch: appState.sessionEpoch) {
                            appState.handleAPIError(authErr)
                            return
                        }
                        cacheBytes = await appState.syncStore.totalCacheBytesAsync(serverKey: client.serverCacheKey, profile: appState.activeProfile)
                        cacheNotice = "Synced through revision #\(appState.syncStore.lastRev)."
                    }
                }
                .disabled(appState.syncStore.isSyncing)
                Button("Full Resync") {
                    Task {
                        guard let client = appState.apiClient, let tok = appState.sessionToken else { return }
                        if let authErr = await appState.syncStore.syncDelta(client: client, token: tok, profile: appState.activeProfile, epoch: appState.sessionEpoch, forceFull: true) {
                            appState.handleAPIError(authErr)
                            return
                        }
                        cacheBytes = await appState.syncStore.totalCacheBytesAsync(serverKey: client.serverCacheKey, profile: appState.activeProfile)
                        cacheNotice = "Full catalogue snapshot refreshed."
                    }
                }
                .disabled(appState.syncStore.isSyncing)
                Button("Clear Local Cache", role: .destructive) {
                    Task {
                        guard let client = appState.apiClient else { return }
                        await appState.syncStore.clearCacheOnDiskAsync(serverKey: client.serverCacheKey, profile: appState.activeProfile)
                        cacheBytes = 0
                        cacheNotice = "Cleared local cache for \(appState.activeProfile.displayName)."
                    }
                }
            }
            .task(id: "\(appState.activeProfile.rawValue):\(appState.sessionEpoch)") {
                cacheNotice = nil
                if let client = appState.apiClient {
                    cacheBytes = await appState.syncStore.totalCacheBytesAsync(serverKey: client.serverCacheKey, profile: appState.activeProfile)
                }
            }

            Section("App Lock (Independent of PC Login & Super User)") {
                Toggle("Use Face ID / Touch ID / Device Passcode", isOn: Binding(
                    get: { appState.lockManager.useSystemBiometrics },
                    set: { appState.lockManager.useSystemBiometrics = $0 }
                ))
                if appState.lockManager.isEnabled {
                    Button("Disable App Lock", role: .destructive) {
                        appState.lockManager.disable()
                    }
                } else {
                    SecureField("Set 4+ digit app passcode", text: $newPasscode)
                    Button("Enable App Lock") {
                        if newPasscode.count >= 4 {
                            try? appState.lockManager.enable(passcode: newPasscode)
                            newPasscode = ""
                        }
                    }
                    .disabled(newPasscode.count < 4)
                }
                Text("App Switcher privacy masking is always active even when App Lock is off.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Section("Streaming & Codec") {
                Picker("Preferred Codec", selection: $appState.selectedCodec) {
                    ForEach(StreamCodecPreference.allCases) { c in
                        let supported = (c != .av1 || appState.supportsHardwareAV1) && (c != .hevc || appState.supportsHardwareHEVC)
                        Text(supported ? c.label : "\(c.label) (No HW)").tag(c)
                    }
                }
                LabeledContent("AV1 Hardware Decode") {
                    Text(appState.supportsHardwareAV1 ? "Supported (fMP4)" : "Using HEVC")
                        .font(.caption)
                        .foregroundStyle(appState.supportsHardwareAV1 ? VHotpotTheme.success : .secondary)
                }
                LabeledContent("HEVC Hardware Decode") {
                    Text(appState.supportsHardwareHEVC ? "Supported (hvc1)" : "Using H.264")
                        .font(.caption)
                        .foregroundStyle(appState.supportsHardwareHEVC ? VHotpotTheme.success : .secondary)
                }
                Toggle("Allow unencrypted HTTP stream on trusted Wi-Fi (explicit opt-in)", isOn: $appState.allowInsecureHTTPStreamCompat)
                Text("Default is encrypted HTTPS. Built-in player proxies over pinned local TLS automatically; HTTP compat is restricted strictly to stream routes for third-party players (VLC / Infuse).")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Section("PC Session & Trusted Pairing") {
                if let r = appState.pairingReceipt {
                    Text("Paired PC: \(r.bonjourName) (\(r.host):\(r.port))").font(.caption)
                    Text("TLS pin: \(r.certSha256.prefix(16))…").font(.caption2.monospaced()).foregroundStyle(.secondary)
                    Button("Edit PC Address") {
                        showEditAddress = true
                    }
                }
                if !appState.bonjour.discovered.isEmpty {
                    Text("Update route via Bonjour").font(.caption.weight(.semibold)).foregroundStyle(VHotpotTheme.mutedSage)
                    ForEach(appState.bonjour.discovered) { pc in
                        Button("Reconnect to \(pc.name) (\(pc.host):\(pc.port))") {
                            appState.updateDiscoveredHost(pc)
                            Task { await appState.resumeSessionOnForeground() }
                        }
                        .font(.caption)
                    }
                }
                let ver = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "1.0.9"
                let build = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "1008"
                Text("vHotpot \(ver) (Build \(build))").font(.caption2).foregroundStyle(.secondary)
                Button("Sign Out (Keep Trusted Pairing)") {
                    Task { await appState.signOut() }
                }
                Button("Forget Pairing Receipt", role: .destructive) {
                    showUnpairConfirm = true
                }
            }
        }
        .scrollDismissesKeyboard(.interactively)
        .scrollContentBackground(.hidden)
        .background(LiquidGlassAmbientBackground())
        .navigationTitle("Security")
        .navigationBarTitleDisplayMode(.inline)
        .onAppear { appState.bonjour.start() }
        .onDisappear { appState.bonjour.stop() }
        .sheet(isPresented: $showEditAddress) {
            EditPCAddressSheet()
        }
        .confirmationDialog(
            "Forget Pairing Receipt?",
            isPresented: $showUnpairConfirm,
            titleVisibility: .visible
        ) {
            Button("Forget Pairing & Clear Cache", role: .destructive) {
                appState.unpairDevice()
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("This unpairs this device, clears saved quick sign-in credentials, and deletes cached thumbnails.")
        }
    }
}
