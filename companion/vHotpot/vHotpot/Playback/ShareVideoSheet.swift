import Foundation
import SwiftUI
import UIKit

enum ShareTempCleaner {
    static var shareDir: URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("vHotpotShare", isDirectory: true)
    }

    static func cleanupFile(_ url: URL?) {
        guard let url else { return }
        let parent = url.deletingLastPathComponent()
        try? FileManager.default.removeItem(at: url)
        if parent.deletingLastPathComponent().standardizedFileURL == shareDir.standardizedFileURL {
            try? FileManager.default.removeItem(at: parent)
        }
    }

    static func cleanupAllTemporaryShareFiles() {
        try? FileManager.default.removeItem(at: shareDir)
    }
}

/// High-speed pinned TLS downloader backed by `URLSessionDownloadTask` (streams directly to disk
/// at full LAN Wi-Fi speed with 1-hour timeout and zero byte-by-byte async iteration overhead).
private final class PinnedShareDownloader: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private let certPin: String
    private let spkiPin: String
    private let destination: URL
    private let expectedBytes: Int64
    private let onProgress: @MainActor (Int64, Int64) -> Void
    private var session: URLSession!
    private var activeTask: URLSessionDownloadTask?
    private let lock = NSLock()
    private var continuation: CheckedContinuation<URL, Error>?
    private var finished = false

    init(
        certSha256: String,
        spkiSha256: String,
        destination: URL,
        expectedBytes: Int64,
        onProgress: @escaping @MainActor (Int64, Int64) -> Void
    ) {
        self.certPin = certSha256
        self.spkiPin = spkiSha256
        self.destination = destination
        self.expectedBytes = expectedBytes
        self.onProgress = onProgress
        super.init()
        let config = URLSessionConfiguration.ephemeral
        config.waitsForConnectivity = false
        config.timeoutIntervalForRequest = 120
        config.timeoutIntervalForResource = 3600
        self.session = URLSession(configuration: config, delegate: self, delegateQueue: nil)
    }

    func download(from url: URL) async throws -> URL {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { cont in
                lock.lock()
                if finished {
                    lock.unlock()
                    cont.resume(throwing: CancellationError())
                    return
                }
                self.continuation = cont
                let task = self.session.downloadTask(with: URLRequest(url: url))
                self.activeTask = task
                lock.unlock()
                task.resume()
            }
        } onCancel: {
            self.cancel()
        }
    }

    func cancel() {
        lock.lock()
        let task = activeTask
        activeTask = nil
        let alreadyDone = finished
        finished = true
        let cont = alreadyDone ? nil : continuation
        continuation = nil
        lock.unlock()
        task?.cancel()
        session?.invalidateAndCancel()
        cont?.resume(throwing: CancellationError())
    }

    private func complete(_ result: Result<URL, Error>) {
        lock.lock()
        if finished {
            lock.unlock()
            return
        }
        finished = true
        let cont = continuation
        continuation = nil
        activeTask = nil
        lock.unlock()

        session?.finishTasksAndInvalidate()
        switch result {
        case .success(let url): cont?.resume(returning: url)
        case .failure(let err): cont?.resume(throwing: err)
        }
    }

    func urlSession(
        _ session: URLSession,
        didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        let pinner = PinnedTLSDelegate(pinnedCertSha256: certPin, pinnedSpkiSha256: spkiPin)
        pinner.urlSession(session, didReceive: challenge, completionHandler: completionHandler)
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let total = totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : max(expectedBytes, 1)
        Task { @MainActor in
            self.onProgress(totalBytesWritten, total)
        }
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        if let http = downloadTask.response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            complete(.failure(CompanionAPIError.serverError(http.statusCode, "Failed to download original file (HTTP \(http.statusCode)).")))
            return
        }
        do {
            try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            if FileManager.default.fileExists(atPath: destination.path) {
                try FileManager.default.removeItem(at: destination)
            }
            try FileManager.default.moveItem(at: location, to: destination)
            complete(.success(destination))
        } catch {
            complete(.failure(error))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error {
            let ns = error as NSError
            if ns.code == NSURLErrorCancelled {
                complete(.failure(CancellationError()))
            } else {
                complete(.failure(error))
            }
        }
    }
}

struct ActivitySharePresenter: UIViewControllerRepresentable {
    let fileURL: URL
    let onFinish: @MainActor () -> Void

    func makeUIViewController(context: Context) -> UIActivityViewController {
        let vc = UIActivityViewController(activityItems: [fileURL], applicationActivities: nil)
        let urlCopy = fileURL
        let done = onFinish
        vc.completionWithItemsHandler = { _, _, _, _ in
            // Guarantee temporary local copy is deleted on completion, cancellation, or error!
            ShareTempCleaner.cleanupFile(urlCopy)
            Task { @MainActor in
                done()
            }
        }
        return vc
    }

    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}

/// Streams a temporary local copy of the ORIGINAL video file (distinct from HLS streaming)
/// at full LAN speed via `URLSessionDownloadTask`, presents the iOS Share sheet, and guarantees cleanup.
struct ShareOriginalVideoView: View {
    @EnvironmentObject private var appState: AppState
    @Environment(\.dismiss) private var dismiss

    let video: VideoDTO
    @State private var downloadedURL: URL?
    @State private var statusText: String = "Preparing original file copy from PC…"
    @State private var progressFraction: Double = 0
    @State private var errorMessage: String?
    @State private var downloadTask: Task<Void, Never>?
    @State private var streamToken: String?

    var body: some View {
        NavigationStack {
            VStack(spacing: 18) {
                if let fileURL = downloadedURL {
                    ActivitySharePresenter(fileURL: fileURL) {
                        downloadedURL = nil
                        dismiss()
                    }
                    .ignoresSafeArea()
                } else if let err = errorMessage {
                    VStack(spacing: 14) {
                        Image(systemName: "exclamationmark.triangle")
                            .font(.largeTitle)
                            .foregroundStyle(VHotpotTheme.danger)
                        Text(err)
                            .multilineTextAlignment(.center)
                            .foregroundStyle(VHotpotTheme.primaryText)
                        Button("Close") { dismiss() }
                            .buttonStyle(.borderedProminent)
                            .buttonBorderShape(.capsule)
                            .tint(VHotpotTheme.accent)
                    }
                    .padding(24)
                    .frame(maxWidth: 360)
                    .liquidGlassCard(cornerRadius: 22)
                    .padding(24)
                } else {
                    ScrollView {
                        VStack(spacing: 16) {
                            vHotpotBrandEmblem(size: 52, iconName: "square.and.arrow.up.fill")
                            if progressFraction > 0 {
                                ProgressView(value: progressFraction)
                                    .tint(VHotpotTheme.accent)
                                    .frame(maxWidth: 260)
                            } else {
                                ProgressView()
                                    .scaleEffect(1.2)
                                    .tint(VHotpotTheme.accent)
                            }
                            Text(statusText)
                                .font(.subheadline.weight(.medium))
                                .foregroundStyle(VHotpotTheme.primaryText)
                                .multilineTextAlignment(.center)
                            Text("Original file: \(video.filename)")
                                .font(.caption)
                                .foregroundStyle(VHotpotTheme.mutedSage)
                                .multilineTextAlignment(.center)
                                .lineLimit(3)
                                .truncationMode(.middle)
                            Button("Cancel", role: .cancel) {
                                downloadTask?.cancel()
                                ShareTempCleaner.cleanupFile(downloadedURL)
                                dismiss()
                            }
                            .buttonStyle(.bordered)
                            .buttonBorderShape(.capsule)
                            .tint(VHotpotTheme.accent)
                        }
                        .padding(26)
                        .frame(maxWidth: 380)
                        .liquidGlassCard(cornerRadius: 24)
                        .padding(24)
                        .frame(maxWidth: .infinity)
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(LiquidGlassAmbientBackground())
            .navigationTitle("Share Original Video")
            .navigationBarTitleDisplayMode(.inline)
        }
        .onAppear {
            downloadTask = Task { await fetchOriginalTempCopy() }
        }
        .onChange(of: appState.lockManager.isLocked) { _, isNowLocked in
            // Once the share sheet is open, another app may be reading the file, so leave it alone.
            guard isNowLocked, downloadedURL == nil, errorMessage == nil else { return }
            downloadTask?.cancel()
            errorMessage = "The download stopped because vHotpot was locked. Close this and share again."
        }
        .onDisappear {
            downloadTask?.cancel()
            ShareTempCleaner.cleanupFile(downloadedURL)
            downloadedURL = nil
            if let oldTok = streamToken {
                streamToken = nil
                revokeShareToken(oldTok)
            }
        }
    }

    private func revokeShareToken(_ token: String) {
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

    private func fetchOriginalTempCopy() async {
        guard let client = appState.apiClient, let tok = appState.sessionToken else {
            errorMessage = "Not signed in to PC."
            return
        }
        var tempDest: URL?
        do {
            let payload: [String: Any] = [
                "quality": "native",
                "use_insecure_http": false,
                "for_share": true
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
            self.streamToken = resp.stream_token
            guard let url = (resp.encrypted
                ? (URL(string: "\(client.baseURL)/api/stream/\(resp.stream_token)/original") ?? URL(string: resp.share_original_url))
                : URL(string: resp.share_original_url)) else {
                throw CompanionAPIError.invalidURL
            }
            let totalFormatted = ByteCountFormatter.string(fromByteCount: resp.size_bytes, countStyle: .file)
            statusText = "Downloading original video (\(totalFormatted))…"

            let batchDir = ShareTempCleaner.shareDir.appendingPathComponent(UUID().uuidString, isDirectory: true)
            try FileManager.default.createDirectory(at: batchDir, withIntermediateDirectories: true)
            let dest = batchDir.appendingPathComponent(video.filename)
            tempDest = dest

            let downloader = PinnedShareDownloader(
                certSha256: client.tlsCertPin,
                spkiSha256: client.tlsSpkiPin,
                destination: dest,
                expectedBytes: resp.size_bytes
            ) { written, total in
                let pct = min(1.0, Double(written) / Double(max(Int64(1), total)))
                let recStr = ByteCountFormatter.string(fromByteCount: written, countStyle: .file)
                self.progressFraction = pct
                self.statusText = "Downloading \(recStr) of \(totalFormatted) (\(Int(pct * 100))%)…"
            }

            let savedURL = try await downloader.download(from: url)
            if let oldTok = streamToken {
                streamToken = nil
                revokeShareToken(oldTok)
            }
            if Task.isCancelled {
                ShareTempCleaner.cleanupFile(savedURL)
                return
            }
            self.progressFraction = 1.0
            self.downloadedURL = savedURL
        } catch is CancellationError {
            ShareTempCleaner.cleanupFile(tempDest)
        } catch {
            ShareTempCleaner.cleanupFile(tempDest)
            if !Task.isCancelled {
                errorMessage = error.localizedDescription
                appState.handleAPIError(error)
            }
        }
    }
}
