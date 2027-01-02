import Foundation
import SwiftUI
import UIKit

enum VHotpotTheme {
    // Authentic Apple Design Language Palette (macOS Tahoe / iOS 26–27 Liquid Glass + Apple HIG)
    static let pageBackground = Color(uiColor: .systemGroupedBackground)
    static let sidebarBackground = Color(uiColor: UIColor { trait in
        trait.userInterfaceStyle == .dark
            ? UIColor(red: 0.110, green: 0.110, blue: 0.118, alpha: 0.80) // #1C1C1E
            : UIColor(white: 1.0, alpha: 0.78)
    })
    static let cardSurface = Color(uiColor: .secondarySystemGroupedBackground)
    static let primaryText = Color(uiColor: .label)
    static let accent = Color(uiColor: .systemBlue)                          // #007AFF / #0A84FF
    static let accentIris = Color(uiColor: .systemIndigo)
    static let accentCyan = Color(uiColor: .systemTeal)
    static let favoriteRose = Color(uiColor: .systemPink)
    static let success = Color(uiColor: .systemGreen)                        // #34C759 / #30D158
    static let warning = Color(uiColor: .systemOrange)
    static let danger = Color(uiColor: .systemRed)
    static let cinemaWell = Color(red: 0.043, green: 0.043, blue: 0.055)     // #0B0B0E
    static let mutedSage = Color(uiColor: .secondaryLabel)
    static let hairline = Color(uiColor: UIColor { trait in
        trait.userInterfaceStyle == .dark
            ? UIColor(white: 1.0, alpha: 0.12)
            : UIColor(white: 1.0, alpha: 0.85)
    })
    static let outerStroke = Color(uiColor: .separator).opacity(0.45)
    static let chipFill = Color(uiColor: .tertiarySystemFill)

    // Shared Dynamic Type typography tokens
    static let heroTitleFont: Font = .largeTitle.weight(.bold)
    static let displayTitleFont: Font = .title.weight(.semibold)
    static let detailTitleFont: Font = .title2.weight(.semibold)
    static let sectionTitleFont: Font = .title3.weight(.semibold)
    static let cardTitleFont: Font = .headline
    static let helperFont: Font = .footnote
    static let badgeFont: Font = .caption2.weight(.semibold)
    static let numericBadgeFont: Font = .caption2.weight(.semibold).monospacedDigit()

    static let accentGradient = LinearGradient(
        colors: [
            Color(red: 0.078, green: 0.510, blue: 1.0),
            Color(red: 0.0, green: 0.478, blue: 1.0)
        ],
        startPoint: .top,
        endPoint: .bottom
    )
    // Restrained Apple Graphite/Obsidian Vault gradient for Super User
    static let vaultGradient = LinearGradient(
        colors: [
            Color(red: 0.216, green: 0.216, blue: 0.247),
            Color(red: 0.114, green: 0.114, blue: 0.133)
        ],
        startPoint: .top,
        endPoint: .bottom
    )
    static let specularRim = LinearGradient(
        colors: [
            Color.white.opacity(0.55),
            Color.white.opacity(0.12),
            Color.white.opacity(0.05),
            Color.white.opacity(0.18)
        ],
        startPoint: .topLeading,
        endPoint: .bottomTrailing
    )
}

/// Calm, neutral-luminous Apple system backdrop behind Liquid Glass surfaces.
struct LiquidGlassAmbientBackground: View {
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        let isDark = (colorScheme == .dark)
        ZStack {
            VHotpotTheme.pageBackground
            LinearGradient(
                colors: isDark
                    ? [Color.white.opacity(0.04), Color.clear, VHotpotTheme.accent.opacity(0.04)]
                    : [Color.white.opacity(0.70), Color.clear, VHotpotTheme.accent.opacity(0.025)],
                startPoint: .top,
                endPoint: .bottom
            )
        }
        .ignoresSafeArea()
    }
}

/// Refined Apple-style squircle brand emblem shared across Pairing, Login, Lock, and Privacy Vault screens.
struct vHotpotBrandEmblem: View {
    var size: CGFloat = 52
    var iconName: String = "film.stack.fill"
    var useVaultGradient: Bool = false

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: size * 0.24, style: .continuous)
                .fill(useVaultGradient ? VHotpotTheme.vaultGradient : VHotpotTheme.accentGradient)
                .frame(width: size, height: size)
                .overlay(
                    RoundedRectangle(cornerRadius: size * 0.24, style: .continuous)
                        .strokeBorder(
                            Color.white.opacity(0.28),
                            lineWidth: 0.75
                        )
                )
                .shadow(color: Color.black.opacity(useVaultGradient ? 0.24 : 0.14), radius: size * 0.18, x: 0, y: size * 0.08)
            Image(systemName: iconName)
                .font(.system(size: size * 0.44, weight: .semibold))
                .foregroundStyle(.white)
        }
    }
}

struct LiquidGlassCardModifier: ViewModifier {
    let cornerRadius: CGFloat
    let isSelected: Bool
    @Environment(\.colorScheme) private var colorScheme

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        #if compiler(>=6.2)
        if #available(iOS 26.0, *) {
            content
                .glassEffect(.regular, in: .rect(cornerRadius: cornerRadius))
                .overlay(
                    shape.strokeBorder(
                        isSelected
                            ? AnyShapeStyle(VHotpotTheme.accent)
                            : (colorScheme == .dark ? AnyShapeStyle(VHotpotTheme.specularRim) : AnyShapeStyle(VHotpotTheme.outerStroke)),
                        lineWidth: isSelected ? 2.5 : 0.75
                    )
                )
                .shadow(
                    color: (isSelected ? VHotpotTheme.accent : Color.black).opacity(colorScheme == .dark ? 0.34 : 0.08),
                    radius: isSelected ? 12 : 10,
                    x: 0,
                    y: 4
                )
        } else {
            fallbackCard(content: content, shape: shape)
        }
        #else
        fallbackCard(content: content, shape: shape)
        #endif
    }

    private func fallbackCard(content: Content, shape: RoundedRectangle) -> some View {
        content
            .background(.ultraThinMaterial, in: shape)
            .background(VHotpotTheme.cardSurface.opacity(0.35), in: shape)
            .overlay(
                shape.strokeBorder(
                    isSelected
                        ? AnyShapeStyle(VHotpotTheme.accent)
                        : (colorScheme == .dark ? AnyShapeStyle(VHotpotTheme.specularRim) : AnyShapeStyle(VHotpotTheme.outerStroke)),
                    lineWidth: isSelected ? 2.5 : 1.0
                )
            )
            .shadow(
                color: (isSelected ? VHotpotTheme.accent : Color.black).opacity(colorScheme == .dark ? 0.34 : 0.08),
                radius: isSelected ? 12 : 10,
                x: 0,
                y: 4
            )
    }
}

struct LiquidGlassCapsuleModifier: ViewModifier {
    let interactive: Bool
    let tint: Color?

    func body(content: Content) -> some View {
        #if compiler(>=6.2)
        if #available(iOS 26.0, *) {
            if let tint, interactive {
                content.glassEffect(.regular.tint(tint).interactive(), in: .capsule)
            } else if let tint {
                content.glassEffect(.regular.tint(tint), in: .capsule)
            } else if interactive {
                content.glassEffect(.regular.interactive(), in: .capsule)
            } else {
                content.glassEffect(.regular, in: .capsule)
            }
        } else {
            fallbackCapsule(content: content)
        }
        #else
        fallbackCapsule(content: content)
        #endif
    }

    private func fallbackCapsule(content: Content) -> some View {
        content
            .background {
                if let tint {
                    Capsule().fill(tint.opacity(0.22)).background(.ultraThinMaterial, in: Capsule())
                } else {
                    Capsule().fill(.ultraThinMaterial)
                }
            }
            .overlay(
                Capsule().strokeBorder(VHotpotTheme.specularRim, lineWidth: 0.85)
            )
    }
}

extension View {
    func liquidGlassCard(cornerRadius: CGFloat = 18, isSelected: Bool = false) -> some View {
        modifier(LiquidGlassCardModifier(cornerRadius: cornerRadius, isSelected: isSelected))
    }

    func liquidGlassCapsule(interactive: Bool = false, tint: Color? = nil) -> some View {
        modifier(LiquidGlassCapsuleModifier(interactive: interactive, tint: tint))
    }

    func liquidGlassHeaderBar() -> some View {
        self
            .background(.ultraThinMaterial)
            .overlay(alignment: .bottom) {
                Rectangle()
                    .fill(VHotpotTheme.outerStroke)
                    .frame(height: 0.75)
            }
    }
}

enum CompanionProfile: String, Codable, CaseIterable, Sendable {
    case `default` = "default"
    case superuser = "superuser"

    var displayName: String {
        switch self {
        case .default: return "Default"
        case .superuser: return "Super User"
        }
    }
}

enum CompanionNavDestination: String, CaseIterable, Identifiable {
    case videos = "Videos"
    case actresses = "Actresses"
    case folders = "Folders"
    case collections = "Saved Collections"
    case duplicates = "Duplicates"
    case aiSettings = "AI Settings"
    case jobs = "Job Status"
    case security = "Connection & App Lock"

    var id: String { rawValue }

    var systemImage: String {
        switch self {
        case .videos: return "film.stack"
        case .actresses: return "person.2"
        case .folders: return "folder"
        case .collections: return "bookmark"
        case .duplicates: return "doc.on.doc"
        case .aiSettings: return "sparkles"
        case .jobs: return "waveform.path.ecg"
        case .security: return "lock.shield"
        }
    }
}

enum VideoRating: String, CaseIterable, Identifiable {
    case best = "Best"
    case prettyGood = "Pretty Good"
    case decent = "Decent"
    case kindaBad = "Kinda Bad"
    var id: String { rawValue }
}

enum StreamQuality: String, CaseIterable, Identifiable {
    case auto = "auto"
    case p720 = "720p"
    case p1080 = "1080p"
    case native = "native"

    var id: String { rawValue }
    var label: String {
        switch self {
        case .auto: return "Auto"
        case .p720: return "720p"
        case .p1080: return "1080p"
        case .native: return "Native"
        }
    }
}

enum StreamCodecPreference: String, CaseIterable, Identifiable {
    case auto = "auto"
    case av1 = "av1"
    case hevc = "hevc"
    case h264 = "h264"

    var id: String { rawValue }
    var label: String {
        switch self {
        case .auto: return "Auto"
        case .av1: return "AV1"
        case .hevc: return "HEVC"
        case .h264: return "H.264"
        }
    }
}

struct PairingReceipt: Codable, Equatable, Sendable {
    var deviceId: String
    var deviceSecret: String
    var host: String
    var port: Int
    var bonjourName: String
    var certSha256: String
    var spkiSha256: String
    var username: String?
}

struct PairingOfferParsed: Sendable {
    let host: String
    let port: Int
    let bonjourName: String
    let token: String
    let certSha256: String
    let spkiSha256: String

    static func parse(from raw: String) -> PairingOfferParsed? {
        guard let url = URL(string: raw.trimmingCharacters(in: .whitespacesAndNewlines)),
              let scheme = url.scheme?.lowercased(),
              (scheme == "vhotpot" || scheme == "gframekeep" || scheme == "framekeep"),
              let comps = URLComponents(url: url, resolvingAgainstBaseURL: false),
              let items = comps.queryItems else {
            return nil
        }
        let dict = Dictionary(
            items.compactMap { item in item.value.map { (item.name, $0) } },
            uniquingKeysWith: { _, last in last }
        )
        guard let host = dict["host"],
              let portStr = dict["port"], let port = Int(portStr),
              let token = dict["token"], !token.isEmpty,
              let certSha = dict["cert_sha256"], !certSha.isEmpty else {
            return nil
        }
        return PairingOfferParsed(
            host: host,
            port: port,
            bonjourName: dict["bonjour"] ?? "vHotpot PC",
            token: token,
            certSha256: certSha.lowercased(),
            spkiSha256: dict["spki_sha256"] ?? ""
        )
    }
}

struct ThumbnailCandidateDTO: Codable, Identifiable, Hashable, Sendable {
    let id: Int
    let timestamp_sec: Double
    let asset_rel: String
    let score: Double
    let face_score: Double?
    let sharpness: Double?
    let exposure: Double?
    let is_selected: Int
}

struct CastMatchDTO: Codable, Identifiable, Hashable, Sendable {
    var id: Int { actress_id }
    let actress_id: Int
    let name: String
    let is_named: Bool
    let is_primary: Bool
    let confidence: Double
    let observation_count: Int
    let cover_asset_rel: String?
}

struct SheetMetaDTO: Codable, Hashable, Sendable {
    let cols: Int
    let rows: Int
    let tile_w: Int
    let tile_h: Int
    let total_w: Int
    let total_h: Int
    let panel_count: Int
    let interval_sec: Double
}

struct PortraitCandidateDTO: Codable, Identifiable, Hashable, Sendable {
    var id: String { asset_rel }
    let asset_rel: String
    let source: String
    let source_kind: String
    let video_id: Int
    let sharpness: Double?
    let title: String?
}

enum JSONValue: Codable, Hashable, @unchecked Sendable {
    case string(String)
    case int(Int)
    case double(Double)
    case bool(Bool)
    case array([JSONValue])
    case object([String: JSONValue])
    case null

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() { self = .null; return }
        if let b = try? c.decode(Bool.self) { self = .bool(b); return }
        if let i = try? c.decode(Int.self) { self = .int(i); return }
        if let d = try? c.decode(Double.self) { self = .double(d); return }
        if let s = try? c.decode(String.self) { self = .string(s); return }
        if let a = try? c.decode([JSONValue].self) { self = .array(a); return }
        if let o = try? c.decode([String: JSONValue].self) { self = .object(o); return }
        self = .null
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .string(let v): try c.encode(v)
        case .int(let v): try c.encode(v)
        case .double(let v): try c.encode(v)
        case .bool(let v): try c.encode(v)
        case .array(let v): try c.encode(v)
        case .object(let v): try c.encode(v)
        case .null: try c.encodeNil()
        }
    }

    var stringValue: String? {
        switch self {
        case .string(let s): return s
        case .int(let i): return String(i)
        case .double(let d): return String(d)
        default: return nil
        }
    }

    var intValue: Int? {
        switch self {
        case .int(let i): return i
        case .double(let d): return Int(d)
        case .string(let s): return Int(s)
        default: return nil
        }
    }

    var boolValue: Bool? {
        switch self {
        case .bool(let b): return b
        case .int(let i): return i != 0
        default: return nil
        }
    }

    var anyObject: Any {
        switch self {
        case .string(let s): return s
        case .int(let i): return i
        case .double(let d): return d
        case .bool(let b): return b
        case .array(let a): return a.map(\.anyObject)
        case .object(let o): return o.mapValues(\.anyObject)
        case .null: return NSNull()
        }
    }
}

struct IgnoredJSONResponse: Decodable, Sendable {}

struct VideoTagDTO: Codable, Identifiable, Hashable, Sendable {
    var id: String { tag }
    let tag: String
    let source: String
    let status: String
    let confidence: Double
    let model_used: String?
}

struct VideoDTO: Codable, Identifiable, Hashable, Sendable {
    let id: Int
    let source_id: Int
    let path: String
    let filename: String
    let title: String
    let ext: String
    let size_bytes: Int64
    let duration: Double?
    let width: Int?
    let height: Int?
    let fps: Double?
    let bitrate: Int?
    let video_codec: String?
    let audio_codec: String?
    let res_bucket: String
    let watched: Bool
    let rating: String?
    let primary_actress_id: Int?
    let primary_actress_name: String?
    let primary_actress_locked: Bool?
    let thumbnail_rel: String?
    let thumbnail_locked: Bool?
    let thumbnail_search_exhausted: Bool?
    let playback_position_sec: Double?
    let playback_updated_at: Double?
    let has_still: Bool
    let still_kind: String?
    let still_path: String?
    let has_sheet: Bool
    let sheet_path: String?
    let sheet_preview_rel: String?
    let sheet_meta: SheetMetaDTO?
    let analyzed_models_used: [String]
    let tags: [VideoTagDTO]
    let thumbnail_candidates: [ThumbnailCandidateDTO]?
    let cast_matches: [CastMatchDTO]?
    let rejected_tags: [String]?
    let centroid_sim: Double?
    let is_outlier: Bool?
    let group_rule_label: String?
    let matched_crop: String?
    let match_score: Double?
    let faces: [VideoFaceDTO]?
    let added_at: Double?
    let updated_at: Double?

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(Int.self, forKey: .id)
        source_id = try c.decodeIfPresent(Int.self, forKey: .source_id) ?? 0
        path = try c.decodeIfPresent(String.self, forKey: .path) ?? ""
        filename = try c.decodeIfPresent(String.self, forKey: .filename) ?? ""
        title = try c.decodeIfPresent(String.self, forKey: .title) ?? filename
        ext = try c.decodeIfPresent(String.self, forKey: .ext) ?? ""
        size_bytes = try c.decodeIfPresent(Int64.self, forKey: .size_bytes) ?? 0
        duration = try c.decodeIfPresent(Double.self, forKey: .duration)
        width = try c.decodeIfPresent(Int.self, forKey: .width)
        height = try c.decodeIfPresent(Int.self, forKey: .height)
        fps = try c.decodeIfPresent(Double.self, forKey: .fps)
        bitrate = try c.decodeIfPresent(Int.self, forKey: .bitrate)
        video_codec = try c.decodeIfPresent(String.self, forKey: .video_codec)
        audio_codec = try c.decodeIfPresent(String.self, forKey: .audio_codec)
        res_bucket = try c.decodeIfPresent(String.self, forKey: .res_bucket) ?? ""
        watched = try c.decodeIfPresent(Bool.self, forKey: .watched) ?? false
        rating = try c.decodeIfPresent(String.self, forKey: .rating)
        primary_actress_id = try c.decodeIfPresent(Int.self, forKey: .primary_actress_id)
        primary_actress_name = try c.decodeIfPresent(String.self, forKey: .primary_actress_name)
        primary_actress_locked = try c.decodeIfPresent(Bool.self, forKey: .primary_actress_locked)
        thumbnail_rel = try c.decodeIfPresent(String.self, forKey: .thumbnail_rel)
        thumbnail_locked = try c.decodeIfPresent(Bool.self, forKey: .thumbnail_locked)
        thumbnail_search_exhausted = try c.decodeIfPresent(Bool.self, forKey: .thumbnail_search_exhausted)
        playback_position_sec = try c.decodeIfPresent(Double.self, forKey: .playback_position_sec)
        playback_updated_at = try c.decodeIfPresent(Double.self, forKey: .playback_updated_at)
        has_still = try c.decodeIfPresent(Bool.self, forKey: .has_still) ?? false
        still_kind = try c.decodeIfPresent(String.self, forKey: .still_kind)
        still_path = try c.decodeIfPresent(String.self, forKey: .still_path)
        has_sheet = try c.decodeIfPresent(Bool.self, forKey: .has_sheet) ?? false
        sheet_path = try c.decodeIfPresent(String.self, forKey: .sheet_path)
        sheet_preview_rel = try c.decodeIfPresent(String.self, forKey: .sheet_preview_rel)
        sheet_meta = try c.decodeIfPresent(SheetMetaDTO.self, forKey: .sheet_meta)
        analyzed_models_used = try c.decodeIfPresent([String].self, forKey: .analyzed_models_used) ?? []
        tags = try c.decodeIfPresent([VideoTagDTO].self, forKey: .tags) ?? []
        thumbnail_candidates = try c.decodeIfPresent([ThumbnailCandidateDTO].self, forKey: .thumbnail_candidates)
        cast_matches = try c.decodeIfPresent([CastMatchDTO].self, forKey: .cast_matches)
        rejected_tags = try c.decodeIfPresent([String].self, forKey: .rejected_tags)
        centroid_sim = try c.decodeIfPresent(Double.self, forKey: .centroid_sim)
        is_outlier = try c.decodeIfPresent(Bool.self, forKey: .is_outlier)
        group_rule_label = try c.decodeIfPresent(String.self, forKey: .group_rule_label)
        matched_crop = try c.decodeIfPresent(String.self, forKey: .matched_crop)
        match_score = try c.decodeIfPresent(Double.self, forKey: .match_score)
        faces = try c.decodeIfPresent([VideoFaceDTO].self, forKey: .faces)
        added_at = try c.decodeIfPresent(Double.self, forKey: .added_at)
        updated_at = try c.decodeIfPresent(Double.self, forKey: .updated_at)
    }
}

struct VideoFaceDTO: Codable, Hashable, Sendable {
    let observation_id: Int
    let actress_id: Int?
    let crop_asset_rel: String
}

struct BatchSeparateResponse: Codable, Sendable {
    let actress_id: Int
    let removed_count: Int
    let learning_recorded: Bool?
}

struct SuggestedMergeVideoDTO: Codable, Hashable, Sendable {
    let id: Int
    let filename: String
    let title: String
}

struct SuggestedMergeDTO: Codable, Identifiable, Hashable, Sendable {
    let revision: String?
    let crop_videos_a: [String: SuggestedMergeVideoDTO]?
    let crop_videos_b: [String: SuggestedMergeVideoDTO]?
    let id: Int
    let actress_a: Int
    let actress_b: Int
    let name_a: String
    let name_b: String
    let named_a: Bool?
    let named_b: Bool?
    let videos_a: Int
    let videos_b: Int
    let score: Double
    let reason: String
    let reason_label: String?
    let crop_a: String?
    let crop_b: String?
    let crops_a: [String]?
    let crops_b: [String]?
    let video_a: SuggestedMergeVideoDTO?
    let video_b: SuggestedMergeVideoDTO?
    let uncertainty: Double?
    let compare_pairs: [CompareCropPairDTO]?
}

struct CompareCropPairDTO: Codable, Hashable, Sendable {
    let crop_a: String?
    let crop_b: String?
    let pose_delta: Double?
}

struct SuggestedMergesResponse: Codable, Sendable {
    let page: Int?
    let pages: Int?
    let pending_total: Int?
    let skipped_total: Int?
    let total: Int?
    let items: [SuggestedMergeDTO]
    let count: Int
}

struct ResolveSuggestedMergeResponse: Codable, Sendable {
    let id: Int
    let action: String
    let status: String
    let history_id: Int?
    let label_counter_text: String?
}

struct SplitClusterPreviewDTO: Codable, Hashable, Sendable {
    let video_ids: [Int]
    let video_count: Int
    let intra_similarity: Double
    let sample_crops: [String]
    let contains_locked: Bool
    let contains_cover: Bool
    let keep_primary: Bool
    let label: String
}

struct SplitPreviewResponse: Codable, Sendable {
    let actress_id: Int?
    let can_split: Bool
    let clusters: [SplitClusterPreviewDTO]
    let reason: String?
}

struct ReviewHistoryItemDTO: Codable, Identifiable, Sendable {
    let id: Int
    let kind: String
    let reversed: Bool
}

struct ReviewHistoryResponse: Codable, Sendable {
    let items: [ReviewHistoryItemDTO]
    let new_labels: Int?
    let label_counter_text: String?
    let wrong_merge_corrections_this_week: Int?
    let videos_auto_assigned: Int?
    let videos_corrected: Int?
}

struct FlagVideosResponse: Codable, Sendable {
    let history_id: Int?
    let learning_recorded: Bool?
    let label_counter_text: String?
    let also_likely_wrong: [LikelyWrongVideoDTO]?
}

struct LikelyWrongVideoDTO: Codable, Hashable, Sendable {
    let video_id: Int
    let title: String
    let score: Double
}

struct MoveTargetDTO: Codable, Hashable, Sendable {
    let actress_id: Int
    let name: String
    let score: Double
}

struct MoveTargetsResponse: Codable, Sendable {
    let items: [MoveTargetDTO]
}

struct KeywordFacetDTO: Codable, Hashable, Identifiable, Sendable {
    var id: String { tag }
    let tag: String
    let count: Int
}

struct ActressFacetDTO: Codable, Hashable, Identifiable, Sendable {
    let id: Int
    let display_name: String
    let video_count: Int
}

struct VideoFacetsDTO: Codable, Sendable {
    let formats: [String]
    let keywords: [KeywordFacetDTO]
    let actresses: [ActressFacetDTO]?
    let pending_tag_count: Int
}

struct VideosPageResponse: Codable, Sendable {
    let profile: String
    let epoch: Int
    let page: Int
    let page_size: Int
    let total: Int
    let total_pages: Int
    let items: [VideoDTO]
    let facets: VideoFacetsDTO?
}

struct VideoDetailResponse: Codable, Sendable {
    let profile: String
    let epoch: Int
    let video: VideoDTO
}

struct ActressDTO: Codable, Identifiable, Hashable, Sendable {
    let id: Int
    let name: String?
    let display_name: String
    let is_named: Bool
    let is_favorite: Bool
    let cover_asset_rel: String?
    let cover_locked: Bool?
    let video_count: Int
    let aliases: [String]
    let female_prob: Double?
    let updated_at: Double?
    let reference_asset_rel: String?
}

struct ActressDetailResponse: Codable, Sendable {
    let profile: String
    let epoch: Int
    let actress: ActressDTO
    let videos: [VideoDTO]
    let portrait_candidates: [PortraitCandidateDTO]
}

struct ActressesPageResponse: Codable, Sendable {
    let profile: String
    let epoch: Int
    let page: Int
    let page_size: Int
    let total: Int
    let total_pages: Int
    let items: [ActressDTO]
}

struct SyncDeltaResponse: Codable, Sendable {
    let profile: String
    let epoch: Int
    let sync_epoch: String
    let latest_rev: Int
    let snapshot_start_rev: Int?
    let next_rev: Int
    let reset_required: Bool
    let up_to_date: Bool
    let has_more: Bool
    let next_cursor_type: String
    let next_cursor_id: Int
    let videos_upserted: [VideoDTO]
    let videos_deleted: [Int]
    let actresses_upserted: [ActressDTO]
    let actresses_deleted: [Int]
    let sources: [SourceFolderDTO]?
    let facets: VideoFacetsDTO?
}

struct SourceFolderDTO: Codable, Identifiable, Sendable {
    let id: Int
    let path: String
    let name: String
    let status: String
    let last_error: String?
    let video_count: Int
    let unreadable_count: Int?
}

struct UnreadableVideoDTO: Codable, Identifiable, Sendable {
    let id: Int
    let filename: String
    let path: String
    let probe_error: String?
}

struct UnreadableVideosResponse: Codable, Sendable {
    let items: [UnreadableVideoDTO]
}

struct SourcesResponse: Codable, Sendable {
    let sources: [SourceFolderDTO]
}

struct CollectionDTO: Codable, Identifiable, Sendable {
    let id: Int
    let name: String
    let filters: [String: JSONValue]?
}

struct CollectionsResponse: Codable, Sendable {
    let collections: [CollectionDTO]
}

/// Resume point used by vHotpot 1.0.7: under 5s, or the last 12s / 96% of duration, starts over.
func resumableWatchFraction(position: Double?, duration: Double?) -> Double? {
    let pos = position ?? 0
    let dur = duration ?? 0
    guard pos >= 5, dur > 0 else { return nil }
    if pos >= max(0, dur - 12) || pos / dur >= 0.96 { return nil }
    return min(1, pos / dur)
}

struct CompanionVideoFilters: Equatable {
    var q: String = ""
    var sourceId: Int? = nil
    var keyword: String = ""
    var ext: String = ""
    var resolution: String = ""
    var actressId: Int? = nil
    var uncredited: Bool = false
    var watched: String = ""
    var rating: String = ""
    var sortBy: String = "recent"
    var sortDir: String = "desc"
    var groupByActress: Bool = false
    var continueWatching: Bool = false
    var durationMin: String = ""
    var durationMax: String = ""

    func toFilterDictionary() -> [String: Any] {
        var d: [String: Any] = [
            "q": q,
            "keyword": keyword,
            "ext": ext,
            "resolution": resolution,
            "uncredited": uncredited,
            "watched": watched,
            "rating": rating,
            "sort_by": sortBy,
            "sort_dir": sortDir,
            "group_by_actress": groupByActress,
            "continue_watching": continueWatching || sortBy == "continue_watching",
            "duration_min": durationMin,
            "duration_max": durationMax
        ]
        d["source_id"] = sourceId.map { $0 as Any } ?? NSNull()
        d["actress_id"] = actressId.map { $0 as Any } ?? NSNull()
        return d
    }

    static func from(raw: [String: JSONValue]?) -> CompanionVideoFilters {
        var f = CompanionVideoFilters()
        guard let raw else { return f }
        f.q = raw["q"]?.stringValue ?? ""
        f.sourceId = raw["source_id"]?.intValue
        f.keyword = raw["keyword"]?.stringValue ?? ""
        f.ext = raw["ext"]?.stringValue ?? ""
        f.resolution = raw["resolution"]?.stringValue ?? ""
        f.actressId = raw["actress_id"]?.intValue
        f.uncredited = raw["uncredited"]?.boolValue ?? false
        f.watched = raw["watched"]?.stringValue ?? ""
        f.rating = raw["rating"]?.stringValue ?? ""
        f.sortBy = raw["sort_by"]?.stringValue ?? "recent"
        f.sortDir = raw["sort_dir"]?.stringValue ?? "desc"
        f.groupByActress = raw["group_by_actress"]?.boolValue ?? false
        f.continueWatching = raw["continue_watching"]?.boolValue ?? (f.sortBy == "continue_watching")
        f.durationMin = raw["duration_min"]?.stringValue ?? ""
        f.durationMax = raw["duration_max"]?.stringValue ?? ""
        return f
    }
}

struct AISettingsValuesDTO: Codable, Sendable {
    let model_folder: String
    let selected_tagger: String
    let combine_adult_with_clip: Bool?
    let review_mode: String
    let use_vision_for_faces: Bool
    let prefer_gpu: Bool?
    let auto_check_model_updates: Bool?
    let model_update_check_interval_hours: Int?
    let last_model_update_check_at: Double?
    let face_ensemble_enabled: Bool?
    let filter_male_costars: Bool?
    let hide_male_costar_groups: Bool?
    let enable_rotated_face_detection: Bool?
    let enable_temporal_tracklets: Bool?
    let enable_asnorm_graph_clustering: Bool?
}

struct FaceEnsembleStackDTO: Codable, Sendable {
    let detector: String
    let scrfd_ready: Bool
    let w600k_ready: Bool
    let adaface_ready: Bool
    let occluder_ready: Bool
    let role_filter_ready: Bool
    let backbones: [String]
    let active_provider: String
}

struct GPUInfoDTO: Codable, Sendable {
    let name: String
    let vram_total_mb: Int?
    let vram_free_mb: Int?
}

struct HardwareSummaryDTO: Codable, Sendable {
    let gpus: [GPUInfoDTO]?
    let system_ram_total_mb: Int?
    let model_disk_free_mb: Int?
    let recommended_pack: String?
    let recommended_review_mode: String?
    let recommended_use_vision_for_faces: Bool?
    let recommendation_note: String?
}

struct ModelPackDTO: Codable, Identifiable, Sendable {
    let id: String
    let name: String
    let version: String
    let family: String
    let tagger_category: String?
    let purpose: String
    let best_use_case: String
    let ready: Bool
    let state: String
    let source_location: String?
    let is_included: Bool?
    let deprecated: Bool?
    let installed_bytes: Int64?
    let can_uninstall: Bool?
    let update_available: Bool
    let update_reason: String?
    let remote_available: Bool?
    let remote_status: String?
    let remote_checked_at: Double?
    let remote_size_bytes: Int64?
    let total_download_bytes: Int64
}

struct DownloadStatusDTO: Codable, Sendable {
    let pack_id: String
    let state: String
    let current_file: String?
    let bytes_received: Int64
    let bytes_total: Int64
    let percent: Double
    let speed_bps: Double?
    let error: String?
}

struct ActiveReadinessDTO: Codable, Sendable {
    let ready: Bool
    let model_name: String?
    let review_mode: String?
    let reasons: [String]?
}

struct AISettingsFullResponse: Codable, Sendable {
    let settings: AISettingsValuesDTO
    let face_ensemble_stack: FaceEnsembleStackDTO?
    let vision_runtime_available: Bool?
    let installed_models_bytes: Int64?
    let default_model_folder: String?
    let hardware: HardwareSummaryDTO?
    let packs: [ModelPackDTO]
    let downloads: [String: DownloadStatusDTO]
    let active_readiness: ActiveReadinessDTO?
    let updates_available_count: Int?
    let auto_check_due: Bool?
}

struct ModelUpdatesCheckResponse: Codable, Sendable {
    let checked_at: Double
    let checked_count: Int
    let updates_available_count: Int
    let updated_pack_ids: [String]
    let errors: [String: String]?
    let packs: [ModelPackDTO]
}

struct ModelUpdatesApplyResponse: Codable, Sendable {
    let started: [String]
    let skipped: [String]
    let count: Int
}

struct AnalysisPreviewDTO: Codable, Sendable {
    let scope: String
    let video_count: Int
    let previously_analyzed_count: Int
    let include_previously_analyzed: Bool
    let model_name: String
    let review_mode: String
    let ready: Bool
    let reasons: [String]?
}

struct DuplicateSuggestionDTO: Codable, Sendable {
    let suggested_video_id: Int?
    let is_tie: Bool
    let reason: String
}

struct DuplicateGroupDTO: Codable, Identifiable, Sendable {
    var id: String { group_id }
    let group_id: String
    let kind: String
    let label: String
    let suggestion: DuplicateSuggestionDTO
    let items: [VideoDTO]
}

struct DuplicatesResponse: Codable, Sendable {
    let groups: [DuplicateGroupDTO]
    let exact_count: Int
    let reencode_count: Int
}

struct JobDTO: Codable, Identifiable, Sendable {
    let id: String
    let job_type: String
    let status: String
    let stage: String
    let progress: Double
    let summary: [String: JSONValue]?
    let error: String?
    let started_at: Double?
    let finished_at: Double?
}

struct JobsResponse: Codable, Sendable {
    let jobs: [JobDTO]
}

struct JobsClearResponse: Codable, Sendable {
    let cleared: Int
    let remaining_active: Int
}

struct AICoverResponse: Codable, Sendable {
    let video_id: Int
    let still_path: String
    let still_kind: String
    let timestamp_sec: Double
    let score: Double
    let model_used: String
    let reason: String
}

struct StreamHandoffDTO: Codable, Sendable {
    let hls_url: String
    let vlc_url: String
    let infuse_url: String
    let external_url: String
    let title: String
}

struct StreamQualityOptionDTO: Codable, Hashable, Identifiable, Sendable {
    let id: String
    let width: Int?
    let height: Int?
    let bandwidth: Int?
}

struct StreamURLResponse: Codable, Sendable {
    let stream_token: String
    let expires_at: Double
    let quality: String
    let codec: String?
    let container: String?
    let direct_play_url: String?
    let available_qualities: [StreamQualityOptionDTO]?
    let encrypted: Bool
    let master_m3u8_url: String
    let share_original_url: String
    let handoff: StreamHandoffDTO
    let size_bytes: Int64

    private enum CodingKeys: String, CodingKey {
        case stream_token, expires_at, quality, codec, container, direct_play_url
        case available_qualities, encrypted, master_m3u8_url, share_original_url, handoff, size_bytes
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.stream_token = try c.decode(String.self, forKey: .stream_token)
        self.expires_at = try c.decode(Double.self, forKey: .expires_at)
        self.quality = try c.decode(String.self, forKey: .quality)
        self.codec = try c.decodeIfPresent(String.self, forKey: .codec)
        self.container = try c.decodeIfPresent(String.self, forKey: .container)
        self.direct_play_url = try c.decodeIfPresent(String.self, forKey: .direct_play_url)
        self.encrypted = try c.decode(Bool.self, forKey: .encrypted)
        self.master_m3u8_url = try c.decode(String.self, forKey: .master_m3u8_url)
        self.share_original_url = try c.decode(String.self, forKey: .share_original_url)
        self.handoff = try c.decode(StreamHandoffDTO.self, forKey: .handoff)
        self.size_bytes = try c.decode(Int64.self, forKey: .size_bytes)

        if let objs = try? c.decode([StreamQualityOptionDTO].self, forKey: .available_qualities) {
            self.available_qualities = objs
        } else if let strs = try? c.decode([String].self, forKey: .available_qualities) {
            self.available_qualities = strs.map { StreamQualityOptionDTO(id: $0, width: nil, height: nil, bandwidth: nil) }
        } else {
            self.available_qualities = nil
        }
    }
}

struct LoginResponse: Codable, Sendable {
    let token: String
    let session_id: String
    let profile: String
    let epoch: Int
    let superuser_initialized: Bool
    let superuser_unlocked: Bool
}

struct SessionStatusResponse: Codable, Sendable {
    let valid: Bool
    let session_id: String
    let device_id: String
    let profile: String
    let epoch: Int
    let superuser_unlocked: Bool
    let superuser_initialized: Bool
}
