import Combine
import CryptoKit
import Foundation
import ImageIO
import UIKit

// MARK: - Profile-Isolated Two-Tier Image Cache (RAM NSCache + LRU Disk, AES-256-GCM for Super User)

private actor InFlightImageCoordinator {
    private var inFlight: [String: Task<Data, Error>] = [:]

    func run(key: String, work: @Sendable @escaping () async throws -> Data) async throws -> Data {
        if let existing = inFlight[key] {
            return try await existing.value
        }
        let task = Task<Data, Error> { try await work() }
        inFlight[key] = task
        defer { inFlight.removeValue(forKey: key) }
        return try await task.value
    }
}

private actor ConcurrencyGate {
    private let limit: Int
    private var active: Int = 0
    private var waiters: [CheckedContinuation<Void, Never>] = []

    init(limit: Int) { self.limit = max(1, limit) }

    func acquire() async {
        if active < limit {
            active += 1
            return
        }
        await withCheckedContinuation { cont in
            waiters.append(cont)
        }
    }

    func release() {
        if !waiters.isEmpty {
            let next = waiters.removeFirst()
            next.resume()
        } else {
            active = max(0, active - 1)
        }
    }
}

final class CompanionImageCache: @unchecked Sendable {
    static let shared = CompanionImageCache()

    private let memoryCache = NSCache<NSString, UIImage>()
    private let memoryKeysLock = NSLock()
    private var memoryKeysByProfile: [String: Set<String>] = [:]
    private let coordinator = InFlightImageCoordinator()
    private let netGate = ConcurrencyGate(limit: 8)
    private let ioQueue = DispatchQueue(label: "com.vhotpot.imagecache.io", qos: .utility)
    private let cacheGenLock = NSLock()
    private var cacheGeneration: Int = 0
    private var writesSinceBudgetCheck: Int = 0
    private let maxDiskBytes: Int64 = 400 * 1024 * 1024  // 400 MB

    private func currentGeneration() -> Int {
        cacheGenLock.lock()
        defer { cacheGenLock.unlock() }
        return cacheGeneration
    }

    private func bumpGeneration() {
        cacheGenLock.lock()
        cacheGeneration &+= 1
        cacheGenLock.unlock()
    }

    private init() {
        memoryCache.countLimit = 600
        memoryCache.totalCostLimit = 80 * 1024 * 1024  // 80 MB
    }

    private func cacheRootURL(serverKey: String, profile: CompanionProfile) -> URL {
        let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return base
            .appendingPathComponent("vHotpotCache", isDirectory: true)
            .appendingPathComponent(serverKey, isDirectory: true)
            .appendingPathComponent(profile.rawValue, isDirectory: true)
            .appendingPathComponent("images", isDirectory: true)
    }

    private static func hashKey(_ input: String) -> String {
        let digest = SHA256.hash(data: Data(input.utf8))
        return digest.prefix(16).map { String(format: "%02x", $0) }.joined()
    }

    private func memKey(serverKey: String, profile: CompanionProfile, path: String, maxPixelSize: CGFloat?, cacheVersion: Double? = nil) -> String {
        let sz = maxPixelSize.map { Int($0.rounded()) } ?? 0
        let ver = cacheVersion.map { String(Int64(($0 * 1000).rounded())) } ?? "0"
        return "\(serverKey)|\(profile.rawValue)|\(sz)|\(ver)|\(path)"
    }

    private static func isImmutableAssetPath(_ path: String) -> Bool {
        let clean = path.lowercased()
        // Regenerated screenshot sheets and stills reuse filenames, so revalidate them via ETag
        if clean.contains("/sheet_previews/") || clean.contains("/stills/") {
            return false
        }
        return clean.hasPrefix("/api/assets/") || clean.contains("/api/assets/")
    }

    /// Synchronous Tier-1 RAM lookup so SwiftUI renders cached images on frame 0 with zero placeholder flash.
    func cachedMemoryImage(serverKey: String, profile: CompanionProfile, path: String, maxPixelSize: CGFloat?, cacheVersion: Double? = nil) -> UIImage? {
        let k = memKey(serverKey: serverKey, profile: profile, path: path, maxPixelSize: maxPixelSize, cacheVersion: cacheVersion)
        return memoryCache.object(forKey: k as NSString)
    }

    private func storeMemoryImage(_ img: UIImage, key: String, profile: CompanionProfile, generation: Int) {
        guard generation == currentGeneration() else { return }
        let cost = Int(img.size.width * img.size.height * max(1, img.scale) * max(1, img.scale) * 4)
        memoryCache.setObject(img, forKey: key as NSString, cost: max(1, cost))
        memoryKeysLock.lock()
        memoryKeysByProfile[profile.rawValue, default: []].insert(key)
        memoryKeysLock.unlock()
    }

    private func fileURLs(serverKey: String, profile: CompanionProfile, path: String) -> (data: URL, etag: URL) {
        let dir = cacheRootURL(serverKey: serverKey, profile: profile)
        let h = Self.hashKey(path)
        let ext = (profile == .superuser) ? "gkenc" : "img"
        return (
            dir.appendingPathComponent("\(h).\(ext)"),
            dir.appendingPathComponent("\(h).etag")
        )
    }

    private func readDiskBytes(serverKey: String, profile: CompanionProfile, path: String) -> (bytes: Data, etag: String?)? {
        let urls = fileURLs(serverKey: serverKey, profile: profile, path: path)
        guard let raw = try? Data(contentsOf: urls.data), !raw.isEmpty else { return nil }
        let etag = (try? String(contentsOf: urls.etag, encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines)
        if profile == .superuser {
            guard let keyData = KeychainStore.shared.loadSuperUserCacheKey() else { return nil }
            let symKey = SymmetricKey(data: keyData)
            guard let box = try? AES.GCM.SealedBox(combined: raw),
                  let dec = try? AES.GCM.open(box, using: symKey) else {
                return nil
            }
            touchFile(urls.data)
            return (dec, etag)
        }
        touchFile(urls.data)
        return (raw, etag)
    }

    private func writeDiskBytes(_ bytes: Data, etag: String?, serverKey: String, profile: CompanionProfile, path: String) {
        let gen = currentGeneration()
        let dir = cacheRootURL(serverKey: serverKey, profile: profile)
        let urls = fileURLs(serverKey: serverKey, profile: profile, path: path)
        ioQueue.async { [weak self] in
            guard let self, self.currentGeneration() == gen else { return }
            do {
                try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
                let toWrite: Data
                if profile == .superuser {
                    guard self.currentGeneration() == gen,
                          let keyData = KeychainStore.shared.loadOrCreateSuperUserCacheKey() else { return }
                    let symKey = SymmetricKey(data: keyData)
                    let sealed = try AES.GCM.seal(bytes, using: symKey)
                    guard let combined = sealed.combined else { return }
                    toWrite = combined
                } else {
                    toWrite = bytes
                }
                guard self.currentGeneration() == gen else { return }
                try toWrite.write(to: urls.data, options: .atomic)
                if let etag, !etag.isEmpty {
                    try etag.write(to: urls.etag, atomically: true, encoding: .utf8)
                }
                self.writesSinceBudgetCheck += 1
                if self.writesSinceBudgetCheck >= 30 {
                    self.writesSinceBudgetCheck = 0
                    self.enforceDiskBudgetIfNeeded(dir: dir)
                }
            } catch {
                // Non-fatal cache write error
            }
        }
    }

    private func touchFile(_ url: URL) {
        if let rv = try? url.resourceValues(forKeys: [.contentModificationDateKey]),
           let mtime = rv.contentModificationDate,
           Date().timeIntervalSince(mtime) < 3600 {
            return
        }
        try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: url.path)
    }

    private func enforceDiskBudgetIfNeeded(dir: URL) {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(
            at: dir,
            includingPropertiesForKeys: [.fileSizeKey, .contentModificationDateKey],
            options: .skipsHiddenFiles
        ) else { return }

        var total: Int64 = 0
        var records: [(url: URL, size: Int64, date: Date)] = []
        for url in entries {
            let rv = try? url.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
            let sz = Int64(rv?.fileSize ?? 0)
            let dt = rv?.contentModificationDate ?? .distantPast
            total += sz
            records.append((url, sz, dt))
        }
        guard total > maxDiskBytes else { return }
        let target = Int64(Double(maxDiskBytes) * 0.80)
        for rec in records.sorted(by: { $0.date < $1.date }) {
            if total <= target { break }
            try? fm.removeItem(at: rec.url)
            total -= rec.size
        }
    }

    static func decodeImage(data: Data, maxPixelSize: CGFloat?) -> UIImage? {
        guard let maxPx = maxPixelSize, maxPx > 0 else {
            return UIImage(data: data)
        }
        guard let src = CGImageSourceCreateWithData(data as CFData, nil) else {
            return UIImage(data: data)
        }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: Int(maxPx.rounded()),
            kCGImageSourceShouldCacheImmediately: true
        ]
        if let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) {
            return UIImage(cgImage: cg)
        }
        return UIImage(data: data)
    }

    /// Loads an image using RAM -> Disk -> conditional ETag HTTP (with request coalescing & bounded concurrency).
    func loadImage(
        client: vHotpotAPIClient,
        path: String,
        sessionToken: String,
        profile: CompanionProfile,
        epoch: Int,
        maxPixelSize: CGFloat?,
        cacheVersion: Double? = nil
    ) async -> UIImage? {
        let serverKey = client.serverCacheKey
        let mk = memKey(serverKey: serverKey, profile: profile, path: path, maxPixelSize: maxPixelSize, cacheVersion: cacheVersion)
        let generation = currentGeneration()
        if let mem = memoryCache.object(forKey: mk as NSString) {
            return mem
        }

        let isImmutable = Self.isImmutableAssetPath(path)
        let diskHit: (bytes: Data, etag: String?)? = await withCheckedContinuation { cont in
            ioQueue.async { [weak self] in
                cont.resume(returning: self?.readDiskBytes(serverKey: serverKey, profile: profile, path: path))
            }
        }

        if let hit = diskHit, isImmutable {
            let decoded: UIImage? = await withCheckedContinuation { cont in
                ioQueue.async {
                    cont.resume(returning: Self.decodeImage(data: hit.bytes, maxPixelSize: maxPixelSize))
                }
            }
            if let img = decoded {
                storeMemoryImage(img, key: mk, profile: profile, generation: generation)
                return img
            }
        }

        let fetchKey = "\(serverKey)|\(profile.rawValue)|\(path)"
        do {
            let data = try await coordinator.run(key: fetchKey) { [weak self] in
                guard let self else { throw CompanionAPIError.invalidURL }
                await self.netGate.acquire()
                defer { Task { await self.netGate.release() } }
                let resp = try await client.fetchImageDataConditional(
                    path: path,
                    etag: diskHit?.etag,
                    sessionToken: sessionToken,
                    profile: profile,
                    epoch: epoch
                )
                if resp.notModified, let cachedBytes = diskHit?.bytes {
                    return cachedBytes
                }
                guard let fresh = resp.data else {
                    if let cachedBytes = diskHit?.bytes { return cachedBytes }
                    throw CompanionAPIError.serverError(0, "Empty image payload")
                }
                self.writeDiskBytes(fresh, etag: resp.etag, serverKey: serverKey, profile: profile, path: path)
                return fresh
            }
            let decoded: UIImage? = await withCheckedContinuation { cont in
                ioQueue.async {
                    cont.resume(returning: Self.decodeImage(data: data, maxPixelSize: maxPixelSize))
                }
            }
            if let img = decoded {
                storeMemoryImage(img, key: mk, profile: profile, generation: generation)
                return img
            }
        } catch {
            if let hit = diskHit {
                let decoded: UIImage? = await withCheckedContinuation { cont in
                    ioQueue.async {
                        cont.resume(returning: Self.decodeImage(data: hit.bytes, maxPixelSize: maxPixelSize))
                    }
                }
                if let img = decoded {
                    storeMemoryImage(img, key: mk, profile: profile, generation: generation)
                    return img
                }
            }
        }
        return nil
    }

    func evict(serverKey: String, profile: CompanionProfile, path: String) {
        let urls = fileURLs(serverKey: serverKey, profile: profile, path: path)
        ioQueue.async {
            try? FileManager.default.removeItem(at: urls.data)
            try? FileManager.default.removeItem(at: urls.etag)
        }
        memoryKeysLock.lock()
        let keys = memoryKeysByProfile[profile.rawValue] ?? []
        let suffix = "|\(path)"
        let toRemove = keys.filter { $0.hasSuffix(suffix) }
        for k in toRemove {
            memoryCache.removeObject(forKey: k as NSString)
            memoryKeysByProfile[profile.rawValue]?.remove(k)
        }
        memoryKeysLock.unlock()
    }

    func prefetch(
        client: vHotpotAPIClient,
        items: [(path: String, cacheVersion: Double?)],
        sessionToken: String,
        profile: CompanionProfile,
        epoch: Int,
        maxPixelSize: CGFloat = 420
    ) {
        var seen: Set<String> = []
        var unique: [(path: String, cacheVersion: Double?)] = []
        for item in items where !item.path.isEmpty {
            let dedupKey = "\(item.path)|\(item.cacheVersion.map { String(Int64(($0 * 1000.0).rounded())) } ?? "0")"
            if seen.insert(dedupKey).inserted {
                unique.append(item)
                if unique.count >= 48 { break }
            }
        }
        for item in unique {
            let mk = memKey(
                serverKey: client.serverCacheKey,
                profile: profile,
                path: item.path,
                maxPixelSize: maxPixelSize,
                cacheVersion: item.cacheVersion
            )
            if memoryCache.object(forKey: mk as NSString) != nil { continue }
            Task.detached(priority: .utility) {
                _ = await CompanionImageCache.shared.loadImage(
                    client: client,
                    path: item.path,
                    sessionToken: sessionToken,
                    profile: profile,
                    epoch: epoch,
                    maxPixelSize: maxPixelSize,
                    cacheVersion: item.cacheVersion
                )
            }
        }
    }

    func prefetch(
        client: vHotpotAPIClient,
        paths: [String],
        sessionToken: String,
        profile: CompanionProfile,
        epoch: Int,
        maxPixelSize: CGFloat = 420
    ) {
        prefetch(
            client: client,
            items: paths.map { ($0, nil) },
            sessionToken: sessionToken,
            profile: profile,
            epoch: epoch,
            maxPixelSize: maxPixelSize
        )
    }

    func purgeMemory(for profile: CompanionProfile) {
        memoryKeysLock.lock()
        let keys = memoryKeysByProfile.removeValue(forKey: profile.rawValue) ?? []
        memoryKeysLock.unlock()
        for k in keys {
            memoryCache.removeObject(forKey: k as NSString)
        }
    }

    func purgeAllMemory() {
        memoryCache.removeAllObjects()
        memoryKeysLock.lock()
        memoryKeysByProfile.removeAll()
        memoryKeysLock.unlock()
    }

    func clearDiskCache(serverKey: String, profile: CompanionProfile) {
        bumpGeneration()
        purgeMemory(for: profile)
        let dir = cacheRootURL(serverKey: serverKey, profile: profile)
        ioQueue.sync {
            try? FileManager.default.removeItem(at: dir)
        }
    }

    func diskUsageBytes(serverKey: String, profile: CompanionProfile) -> Int64 {
        let dir = cacheRootURL(serverKey: serverKey, profile: profile)
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: dir,
            includingPropertiesForKeys: [.fileSizeKey],
            options: .skipsHiddenFiles
        ) else { return 0 }
        return entries.reduce(Int64(0)) { acc, url in
            acc + Int64((try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        }
    }
}

// MARK: - Persistent Profile-Isolated Delta Sync Catalogue Store

private struct CachedCatalogueSnapshot: Codable, Sendable {
    var syncEpoch: String
    var lastRev: Int
    var lastSyncedAt: Double
    var videos: [VideoDTO]
    var actresses: [ActressDTO]
    var sources: [SourceFolderDTO]
    var facets: VideoFacetsDTO?
    var snapshotFormat: Int?

    init(
        syncEpoch: String,
        lastRev: Int,
        lastSyncedAt: Double,
        videos: [VideoDTO],
        actresses: [ActressDTO],
        sources: [SourceFolderDTO],
        facets: VideoFacetsDTO?,
        snapshotFormat: Int? = 2
    ) {
        self.syncEpoch = syncEpoch
        self.lastRev = lastRev
        self.lastSyncedAt = lastSyncedAt
        self.videos = videos
        self.actresses = actresses
        self.sources = sources
        self.facets = facets
        self.snapshotFormat = snapshotFormat
    }
}

@MainActor
final class CompanionSyncStore: ObservableObject {
    @Published private(set) var isHydrated: Bool = false
    @Published private(set) var isSyncing: Bool = false
    @Published private(set) var syncEpoch: String = ""
    @Published private(set) var lastRev: Int = 0
    @Published private(set) var lastSyncedAt: Date?
    @Published private(set) var syncedVideoCount: Int = 0
    @Published private(set) var syncedActressCount: Int = 0
    @Published private(set) var dataVersion: Int = 0
    @Published private(set) var lastSyncError: String?
    @Published private(set) var catalogueProfile: CompanionProfile = .default
    private var needsFullActressResync = false

    private var activeServerKey: String = ""
    private var activeProfile: CompanionProfile = .default
    private var syncGeneration: Int = 0
    private var syncingGeneration: Int?
    private var videosById: [Int: VideoDTO] = [:]
    private var actressesById: [Int: ActressDTO] = [:]
    private var sourcesList: [SourceFolderDTO] = []
    private var cachedFacets: VideoFacetsDTO?

    var sources: [SourceFolderDTO] { sourcesList }
    var facets: VideoFacetsDTO? { cachedFacets }

    private static func snapshotURL(serverKey: String, profile: CompanionProfile) -> URL {
        let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        let ext = (profile == .superuser) ? "gkenc" : "json"
        return base
            .appendingPathComponent("vHotpotCache", isDirectory: true)
            .appendingPathComponent(serverKey, isDirectory: true)
            .appendingPathComponent(profile.rawValue, isDirectory: true)
            .appendingPathComponent("catalogue.\(ext)")
    }

    func resetInMemory(for serverKey: String, profile: CompanionProfile) {
        syncGeneration &+= 1
        activeServerKey = serverKey
        activeProfile = profile
        catalogueProfile = profile
        videosById.removeAll()
        actressesById.removeAll()
        sourcesList.removeAll()
        cachedFacets = nil
        syncEpoch = ""
        lastRev = 0
        lastSyncedAt = nil
        syncedVideoCount = 0
        syncedActressCount = 0
        isHydrated = false
        lastSyncError = nil
        needsFullActressResync = false
        dataVersion &+= 1
    }

    func clearInMemorySuperUserState() {
        resetInMemory(for: activeServerKey, profile: .default)
        CompanionImageCache.shared.purgeMemory(for: .superuser)
    }

    func hydrateFromDisk(serverKey: String, profile: CompanionProfile) async {
        resetInMemory(for: serverKey, profile: profile)
        let generation = syncGeneration
        let url = Self.snapshotURL(serverKey: serverKey, profile: profile)
        let decoded: CachedCatalogueSnapshot? = await Task.detached(priority: .userInitiated) {
            guard let raw = try? Data(contentsOf: url), !raw.isEmpty else { return nil }
            let jsonData: Data
            if profile == .superuser {
                guard let keyData = KeychainStore.shared.loadSuperUserCacheKey() else { return nil }
                let symKey = SymmetricKey(data: keyData)
                guard let box = try? AES.GCM.SealedBox(combined: raw),
                      let dec = try? AES.GCM.open(box, using: symKey) else { return nil }
                jsonData = dec
            } else {
                jsonData = raw
            }
            return try? JSONDecoder().decode(CachedCatalogueSnapshot.self, from: jsonData)
        }.value

        guard activeServerKey == serverKey, activeProfile == profile, syncGeneration == generation else { return }
        if let snap = decoded {
            applySnapshot(snap)
            needsFullActressResync = (snap.snapshotFormat ?? 0) < 2
        }
    }

    private func applySnapshot(_ snap: CachedCatalogueSnapshot) {
        self.syncEpoch = snap.syncEpoch
        self.lastRev = snap.lastRev
        self.lastSyncedAt = snap.lastSyncedAt > 0 ? Date(timeIntervalSince1970: snap.lastSyncedAt) : nil
        self.videosById = Dictionary(uniqueKeysWithValues: snap.videos.map { ($0.id, $0) })
        self.actressesById = Dictionary(uniqueKeysWithValues: snap.actresses.map { ($0.id, $0) })
        self.sourcesList = snap.sources
        self.cachedFacets = snap.facets
        self.syncedVideoCount = self.videosById.count
        self.syncedActressCount = self.actressesById.count
        self.isHydrated = true
        self.dataVersion &+= 1
    }

    private func persistToDisk(serverKey: String, profile: CompanionProfile) {
        let expectedGen = syncGeneration
        let snap = CachedCatalogueSnapshot(
            syncEpoch: syncEpoch,
            lastRev: lastRev,
            lastSyncedAt: lastSyncedAt?.timeIntervalSince1970 ?? Date().timeIntervalSince1970,
            videos: Array(videosById.values),
            actresses: Array(actressesById.values),
            sources: sourcesList,
            facets: cachedFacets,
            snapshotFormat: 2
        )
        let url = Self.snapshotURL(serverKey: serverKey, profile: profile)
        Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            let stillValid = await MainActor.run { self.syncGeneration == expectedGen }
            guard stillValid else { return }
            do {
                try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                let encoded = try JSONEncoder().encode(snap)
                let payload: Data
                if profile == .superuser {
                    let stillValidKey = await MainActor.run { self.syncGeneration == expectedGen }
                    guard stillValidKey, let keyData = KeychainStore.shared.loadOrCreateSuperUserCacheKey() else { return }
                    let symKey = SymmetricKey(data: keyData)
                    let sealed = try AES.GCM.seal(encoded, using: symKey)
                    guard let combined = sealed.combined else { return }
                    payload = combined
                } else {
                    payload = encoded
                }
                let stillValidWrite = await MainActor.run { self.syncGeneration == expectedGen }
                guard stillValidWrite else { return }
                try payload.write(to: url, options: .atomic)
            } catch {
                // Non-fatal persistence error
            }
        }
    }

    private var pendingResync: Bool = false
    private var pendingResyncForceFull: Bool = false

    /// Incrementally syncs only new/changed/deleted records since `(syncEpoch, lastRev)`.
    /// When the PC has no changes, finishes in ONE tiny ~180B request with zero media re-downloads!
    /// Returns an auth error (`.deviceRevoked` / `.sessionExpired`) so callers immediately sign out or unpair.
    @discardableResult
    func syncDelta(
        client: vHotpotAPIClient,
        token: String,
        profile: CompanionProfile,
        epoch: Int,
        forceFull: Bool = false
    ) async -> CompanionAPIError? {
        let serverKey = client.serverCacheKey
        if activeServerKey != serverKey || activeProfile != profile {
            await hydrateFromDisk(serverKey: serverKey, profile: profile)
        }
        let myGen = syncGeneration
        if isSyncing && syncingGeneration == myGen {
            pendingResync = true
            if forceFull { pendingResyncForceFull = true }
            return nil
        }
        isSyncing = true
        syncingGeneration = myGen
        lastSyncError = nil
        defer {
            if syncingGeneration == myGen {
                isSyncing = false
                syncingGeneration = nil
            }
        }

        let shouldForceFull = forceFull || needsFullActressResync
        var curEpoch = shouldForceFull ? "" : syncEpoch
        var sinceRev = shouldForceFull ? 0 : lastRev
        var cursorType = "videos"
        var cursorId = 0
        var snapshotStartRev = 0
        var didMutate = false
        var incompleteReset = false
        var rollbackVideos: [Int: VideoDTO]?
        var rollbackActresses: [Int: ActressDTO]?
        var rollbackSources: [SourceFolderDTO]?
        var rollbackFacets: VideoFacetsDTO?
        var rollbackEpoch = ""
        var rollbackRev = 0
        var rollbackSyncedAt: Date?
        var rollbackHydrated = false

        do {
            repeat {
                if pendingResyncForceFull {
                    curEpoch = ""
                    sinceRev = 0
                    pendingResyncForceFull = false
                }
                pendingResync = false
                while !Task.isCancelled {
                    var comps = URLComponents()
                    comps.path = "/api/sync/delta"
                    comps.queryItems = [
                        URLQueryItem(name: "since_rev", value: "\(sinceRev)"),
                        URLQueryItem(name: "sync_epoch", value: curEpoch),
                        URLQueryItem(name: "cursor_type", value: cursorType),
                        URLQueryItem(name: "cursor_id", value: "\(cursorId)"),
                        URLQueryItem(name: "snapshot_start_rev", value: "\(snapshotStartRev)"),
                        URLQueryItem(name: "limit", value: "500")
                    ]
                    guard let path = comps.string else { break }

                    let chunk: SyncDeltaResponse = try await client.request(
                        path: path,
                        sessionToken: token,
                        profile: profile,
                        epoch: epoch
                    )
                    // Guard against profile switch mid-flight without dropping the new profile's sync
                    guard syncGeneration == myGen, activeServerKey == serverKey, activeProfile == profile else { return nil }

                    if chunk.up_to_date {
                        self.lastSyncedAt = Date()
                        self.isHydrated = true
                        break
                    }

                    if chunk.reset_required {
                        if rollbackVideos == nil {
                            rollbackVideos = videosById
                            rollbackActresses = actressesById
                            rollbackSources = sourcesList
                            rollbackFacets = cachedFacets
                            rollbackEpoch = syncEpoch
                            rollbackRev = lastRev
                            rollbackSyncedAt = lastSyncedAt
                            rollbackHydrated = isHydrated
                        }
                        videosById.removeAll()
                        actressesById.removeAll()
                        sinceRev = 0
                        self.lastRev = 0
                        snapshotStartRev = chunk.snapshot_start_rev ?? chunk.latest_rev
                        didMutate = true
                        incompleteReset = true
                    } else if let ssr = chunk.snapshot_start_rev, ssr > 0 {
                        snapshotStartRev = ssr
                    }

                    // Evict cached mutable images for changed/deleted videos
                    for vid in chunk.videos_deleted {
                        videosById.removeValue(forKey: vid)
                        CompanionImageCache.shared.evict(serverKey: serverKey, profile: profile, path: "/api/videos/\(vid)/still-image")
                        CompanionImageCache.shared.evict(serverKey: serverKey, profile: profile, path: "/api/videos/\(vid)/sheet-image")
                        CompanionImageCache.shared.evict(serverKey: serverKey, profile: profile, path: "/api/videos/\(vid)/sheet-image?preview=1")
                        didMutate = true
                    }
                    for v in chunk.videos_upserted {
                        if let prev = videosById[v.id] {
                            if prev.still_path != v.still_path {
                                CompanionImageCache.shared.evict(serverKey: serverKey, profile: profile, path: "/api/videos/\(v.id)/still-image")
                            }
                            if prev.sheet_path != v.sheet_path || prev.sheet_preview_rel != v.sheet_preview_rel || prev.updated_at != v.updated_at {
                                CompanionImageCache.shared.evict(serverKey: serverKey, profile: profile, path: "/api/videos/\(v.id)/sheet-image")
                                CompanionImageCache.shared.evict(serverKey: serverKey, profile: profile, path: "/api/videos/\(v.id)/sheet-image?preview=1")
                                if let oldPrev = prev.sheet_preview_rel, !oldPrev.isEmpty {
                                    CompanionImageCache.shared.evict(serverKey: serverKey, profile: profile, path: "/api/assets/\(profile.rawValue)/\(oldPrev)")
                                }
                                if let newPrev = v.sheet_preview_rel, !newPrev.isEmpty {
                                    CompanionImageCache.shared.evict(serverKey: serverKey, profile: profile, path: "/api/assets/\(profile.rawValue)/\(newPrev)")
                                }
                            }
                        }
                        videosById[v.id] = v
                        didMutate = true
                    }
                    for aid in chunk.actresses_deleted {
                        actressesById.removeValue(forKey: aid)
                        didMutate = true
                    }
                    for a in chunk.actresses_upserted {
                        if let prev = actressesById[a.id],
                           let oldCover = prev.cover_asset_rel,
                           !oldCover.isEmpty,
                           oldCover != a.cover_asset_rel {
                            CompanionImageCache.shared.evict(
                                serverKey: serverKey,
                                profile: profile,
                                path: "/api/assets/\(profile.rawValue)/\(oldCover)"
                            )
                        }
                        actressesById[a.id] = a
                        didMutate = true
                    }
                    if let srcs = chunk.sources {
                        sourcesList = srcs
                        didMutate = true
                    }
                    if let fac = chunk.facets {
                        cachedFacets = fac
                        didMutate = true
                    }

                    curEpoch = chunk.sync_epoch
                    self.syncEpoch = chunk.sync_epoch
                    if chunk.next_rev > 0 || !chunk.has_more {
                        sinceRev = chunk.next_rev
                        self.lastRev = chunk.next_rev
                    }

                    self.syncedVideoCount = videosById.count
                    self.syncedActressCount = actressesById.count

                    // Publish progressively after chunk 1 so first connect feels immediate!
                    if !videosById.isEmpty {
                        self.isHydrated = true
                    }
                    self.dataVersion &+= 1

                    if !chunk.has_more {
                        self.lastSyncedAt = Date()
                        self.isHydrated = true
                        incompleteReset = false
                        break
                    }
                    cursorType = chunk.next_cursor_type
                    cursorId = chunk.next_cursor_id
                }
                cursorType = "videos"
                cursorId = 0
                snapshotStartRev = 0
            } while pendingResync && !Task.isCancelled

            if incompleteReset {
                restoreResetRollback(
                    videos: rollbackVideos,
                    actresses: rollbackActresses,
                    sources: rollbackSources,
                    facets: rollbackFacets,
                    epoch: rollbackEpoch,
                    rev: rollbackRev,
                    syncedAt: rollbackSyncedAt,
                    hydrated: rollbackHydrated
                )
                lastSyncError = "Catalogue reset was interrupted."
                return nil
            }
            if didMutate || shouldForceFull {
                needsFullActressResync = false
                persistToDisk(serverKey: serverKey, profile: profile)
            }
            return nil
        } catch let apiErr as CompanionAPIError {
            if incompleteReset {
                restoreResetRollback(
                    videos: rollbackVideos,
                    actresses: rollbackActresses,
                    sources: rollbackSources,
                    facets: rollbackFacets,
                    epoch: rollbackEpoch,
                    rev: rollbackRev,
                    syncedAt: rollbackSyncedAt,
                    hydrated: rollbackHydrated
                )
            }
            lastSyncError = apiErr.localizedDescription
            switch apiErr {
            case .deviceRevoked, .sessionExpired:
                return apiErr
            default:
                return nil
            }
        } catch {
            if incompleteReset {
                restoreResetRollback(
                    videos: rollbackVideos,
                    actresses: rollbackActresses,
                    sources: rollbackSources,
                    facets: rollbackFacets,
                    epoch: rollbackEpoch,
                    rev: rollbackRev,
                    syncedAt: rollbackSyncedAt,
                    hydrated: rollbackHydrated
                )
            }
            lastSyncError = error.localizedDescription
            return nil
        }
    }

    private func restoreResetRollback(
        videos: [Int: VideoDTO]?,
        actresses: [Int: ActressDTO]?,
        sources: [SourceFolderDTO]?,
        facets: VideoFacetsDTO?,
        epoch: String,
        rev: Int,
        syncedAt: Date?,
        hydrated: Bool
    ) {
        guard let videos, let actresses else {
            isHydrated = false
            return
        }
        videosById = videos
        actressesById = actresses
        sourcesList = sources ?? []
        cachedFacets = facets
        syncEpoch = epoch
        lastRev = rev
        lastSyncedAt = syncedAt
        syncedVideoCount = videosById.count
        syncedActressCount = actressesById.count
        isHydrated = hydrated || !videosById.isEmpty
        dataVersion &+= 1
    }

    func clearCacheOnDisk(serverKey: String, profile: CompanionProfile) {
        let url = Self.snapshotURL(serverKey: serverKey, profile: profile)
        if activeServerKey == serverKey && activeProfile == profile {
            resetInMemory(for: serverKey, profile: profile)
        }
        try? FileManager.default.removeItem(at: url)
        CompanionImageCache.shared.clearDiskCache(serverKey: serverKey, profile: profile)
    }

    func clearCacheOnDiskAsync(serverKey: String, profile: CompanionProfile) async {
        let url = Self.snapshotURL(serverKey: serverKey, profile: profile)
        if activeServerKey == serverKey && activeProfile == profile {
            resetInMemory(for: serverKey, profile: profile)
        }
        await Task.detached(priority: .utility) {
            try? FileManager.default.removeItem(at: url)
            CompanionImageCache.shared.clearDiskCache(serverKey: serverKey, profile: profile)
        }.value
    }

    func totalCacheBytes(serverKey: String, profile: CompanionProfile) -> Int64 {
        let snapUrl = Self.snapshotURL(serverKey: serverKey, profile: profile)
        let snapSz = Int64((try? FileManager.default.attributesOfItem(atPath: snapUrl.path)[.size] as? Int64) ?? 0)
        return snapSz + CompanionImageCache.shared.diskUsageBytes(serverKey: serverKey, profile: profile)
    }

    func totalCacheBytesAsync(serverKey: String, profile: CompanionProfile) async -> Int64 {
        let snapUrl = Self.snapshotURL(serverKey: serverKey, profile: profile)
        return await Task.detached(priority: .utility) {
            let snapSz = Int64((try? FileManager.default.attributesOfItem(atPath: snapUrl.path)[.size] as? Int64) ?? 0)
            return snapSz + CompanionImageCache.shared.diskUsageBytes(serverKey: serverKey, profile: profile)
        }.value
    }

    // MARK: - Local Fast Query Engine (Exact Backend Parity)

    private static func ratingRank(_ r: String?) -> Int {
        switch r {
        case "Best": return 4
        case "Pretty Good": return 3
        case "Decent": return 2
        case "Kinda Bad": return 1
        default: return 0
        }
    }

    func queryVideos(filters f: CompanionVideoFilters, page: Int, pageSize: Int) -> (items: [VideoDTO], total: Int, totalPages: Int) {
        let qLower = f.q.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let kwLower = f.keyword.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let extLower = f.ext.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().replacingOccurrences(of: ".", with: "")
        let resLower = f.resolution.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

        // Build alias index once if searching
        var matchingActressIds: Set<Int> = []
        if !qLower.isEmpty {
            for a in actressesById.values {
                if (a.name?.lowercased().contains(qLower) == true)
                    || a.aliases.contains(where: { $0.lowercased().contains(qLower) }) {
                    matchingActressIds.insert(a.id)
                }
            }
        }

        var filtered = videosById.values.filter { v in
            if !qLower.isEmpty {
                let hitFile = v.filename.lowercased().contains(qLower)
                let hitTitle = v.title.lowercased().contains(qLower)
                let hitActressName = v.primary_actress_name?.lowercased().contains(qLower) == true
                let hitAlias = v.primary_actress_id.map { matchingActressIds.contains($0) } ?? false
                if !(hitFile || hitTitle || hitActressName || hitAlias) { return false }
            }
            if let sid = f.sourceId, v.source_id != sid { return false }
            if !kwLower.isEmpty {
                if !v.tags.contains(where: { $0.status == "applied" && $0.tag.lowercased() == kwLower }) { return false }
            }
            if !extLower.isEmpty, v.ext.lowercased() != extLower { return false }
            if !resLower.isEmpty, v.res_bucket.lowercased() != resLower { return false }
            if f.uncredited {
                if v.primary_actress_id != nil { return false }
            } else if let aid = f.actressId, v.primary_actress_id != aid {
                return false
            }
            if f.watched == "watched", !v.watched { return false }
            if f.watched == "unwatched", v.watched { return false }
            if f.continueWatching || f.sortBy == "continue_watching" {
                if resumableWatchFraction(position: v.playback_position_sec, duration: v.duration) == nil { return false }
            }
            if !f.rating.isEmpty {
                if f.rating.lowercased() == "unrated" {
                    if v.rating != nil { return false }
                } else if v.rating != f.rating {
                    return false
                }
            }
            if let minDur = Double(f.durationMin), (v.duration ?? 0) < minDur { return false }
            if let maxDur = Double(f.durationMax), (v.duration ?? 0) > maxDur { return false }
            return true
        }

        let asc = f.sortDir.lowercased() == "asc"
        func actSortLabel(_ v: VideoDTO) -> String {
            if let n = v.primary_actress_name, !n.isEmpty { return n.lowercased() }
            if let aid = v.primary_actress_id { return "unidentified #\(aid)" }
            return "zzzzzz"
        }

        filtered.sort { a, b in
            if f.groupByActress {
                let aNull = (a.primary_actress_id == nil)
                let bNull = (b.primary_actress_id == nil)
                if aNull != bNull { return !aNull }
                let la = actSortLabel(a)
                let lb = actSortLabel(b)
                if la != lb { return la < lb }
            }
            let sortKey = (f.continueWatching || f.sortBy == "continue_watching") ? "continue_watching" : f.sortBy
            switch sortKey {
            case "name":
                let cmp = a.title.localizedCaseInsensitiveCompare(b.title)
                if cmp != .orderedSame { return asc ? (cmp == .orderedAscending) : (cmp == .orderedDescending) }
                return a.id < b.id
            case "duration":
                let da = a.duration ?? 0
                let db = b.duration ?? 0
                if da != db { return asc ? (da < db) : (da > db) }
                return a.id < b.id
            case "actress":
                let la = actSortLabel(a)
                let lb = actSortLabel(b)
                if la != lb { return asc ? (la < lb) : (la > lb) }
                return a.title.localizedCaseInsensitiveCompare(b.title) == .orderedAscending
            case "rating":
                let ra = Self.ratingRank(a.rating)
                let rb = Self.ratingRank(b.rating)
                if ra != rb { return asc ? (ra < rb) : (ra > rb) }
                return (a.added_at ?? 0) > (b.added_at ?? 0)
            case "watched_first":
                if a.watched != b.watched { return a.watched && !b.watched }
                return (a.added_at ?? 0) > (b.added_at ?? 0)
            case "unwatched_first":
                if a.watched != b.watched { return !a.watched && b.watched }
                return (a.added_at ?? 0) > (b.added_at ?? 0)
            case "continue_watching":
                let ua = a.playback_updated_at ?? 0
                let ub = b.playback_updated_at ?? 0
                if ua != ub { return asc ? (ua < ub) : (ua > ub) }
                return asc ? (a.id < b.id) : (a.id > b.id)
            default: // "recent"
                let aa = a.added_at ?? Double(a.id)
                let ab = b.added_at ?? Double(b.id)
                if aa != ab { return asc ? (aa < ab) : (aa > ab) }
                return asc ? (a.id < b.id) : (a.id > b.id)
            }
        }

        let total = filtered.count
        let safeSize = max(1, pageSize)
        let totalPages = max(1, (total + safeSize - 1) / safeSize)
        let safePage = min(max(1, page), totalPages)
        let start = (safePage - 1) * safeSize
        let end = min(total, start + safeSize)
        let slice = start < end ? Array(filtered[start..<end]) : []
        return (slice, total, totalPages)
    }

    func queryActresses(
        q: String,
        favoritesOnly: Bool,
        namedFilter: String = "all",
        sortBy: String = "videos",
        page: Int,
        pageSize: Int,
        hideMaleCostars: Bool = false
    ) -> (items: [ActressDTO], total: Int, totalPages: Int) {
        let qLower = q.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        var filtered = actressesById.values.filter { a in
            if favoritesOnly && !a.is_favorite { return false }
            if namedFilter == "named" && !a.is_named { return false }
            if namedFilter == "unnamed" && a.is_named { return false }
            if hideMaleCostars && !a.is_named && !a.is_favorite && a.video_count == 0 && (a.reference_asset_rel ?? "").isEmpty {
                if let fp = a.female_prob, fp <= 0.25 { return false }
            }
            if !qLower.isEmpty {
                let hitName = a.display_name.lowercased().contains(qLower)
                let hitAlias = a.aliases.contains(where: { $0.lowercased().contains(qLower) })
                if !(hitName || hitAlias) { return false }
            }
            return true
        }
        filtered.sort { a, b in
            if a.is_favorite != b.is_favorite { return a.is_favorite && !b.is_favorite }
            switch sortBy {
            case "name":
                if a.is_named != b.is_named { return a.is_named && !b.is_named }
                let na = a.name ?? ""
                let nb = b.name ?? ""
                let cmp = na.localizedCaseInsensitiveCompare(nb)
                if cmp != .orderedSame { return cmp == .orderedAscending }
                if a.video_count != b.video_count { return a.video_count > b.video_count }
                return a.id < b.id
            case "recent":
                let ua = a.updated_at ?? 0
                let ub = b.updated_at ?? 0
                if ua != ub { return ua > ub }
                if a.video_count != b.video_count { return a.video_count > b.video_count }
                return a.id < b.id
            default:
                if a.video_count != b.video_count { return a.video_count > b.video_count }
                if a.is_named != b.is_named { return a.is_named && !b.is_named }
                let na = a.name ?? ""
                let nb = b.name ?? ""
                let cmp = na.localizedCaseInsensitiveCompare(nb)
                if cmp != .orderedSame { return cmp == .orderedAscending }
                return a.id < b.id
            }
        }
        let total = filtered.count
        let safeSize = max(1, pageSize)
        let totalPages = max(1, (total + safeSize - 1) / safeSize)
        let safePage = min(max(1, page), totalPages)
        let start = (safePage - 1) * safeSize
        let end = min(total, start + safeSize)
        let slice = start < end ? Array(filtered[start..<end]) : []
        return (slice, total, totalPages)
    }
}
