import AVFoundation
import LocalAuthentication
import SwiftUI
import UIKit

/// Auto-resizing preview container view backed by `AVCaptureVideoPreviewLayer`.
final class QRPreviewUIView: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
}

/// Camera QR code scanner for one-time PC pairing with authorization handling and torch toggle.
struct QRScannerView: UIViewRepresentable {
    let isTorchOn: Bool
    let onScanned: (String) -> Void

    func makeCoordinator() -> Coordinator { Coordinator(onScanned: onScanned) }

    func makeUIView(context: Context) -> QRPreviewUIView {
        let view = QRPreviewUIView()
        let session = AVCaptureSession()
        guard let device = AVCaptureDevice.default(for: .video),
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else {
            return view
        }
        session.addInput(input)
        let output = AVCaptureMetadataOutput()
        if session.canAddOutput(output) {
            session.addOutput(output)
            output.setMetadataObjectsDelegate(context.coordinator, queue: .main)
            output.metadataObjectTypes = [.qr]
        }
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        context.coordinator.session = session
        context.coordinator.videoDevice = device
        context.coordinator.startSession()
        return view
    }

    func updateUIView(_ uiView: QRPreviewUIView, context: Context) {
        guard let device = context.coordinator.videoDevice, device.hasTorch else { return }
        if (try? device.lockForConfiguration()) != nil {
            device.torchMode = isTorchOn ? .on : .off
            device.unlockForConfiguration()
        }
    }

    static func dismantleUIView(_ uiView: QRPreviewUIView, coordinator: Coordinator) {
        if let device = coordinator.videoDevice, device.hasTorch, (try? device.lockForConfiguration()) != nil {
            device.torchMode = .off
            device.unlockForConfiguration()
        }
        coordinator.stopSession()
    }

    @MainActor
    final class Coordinator: NSObject, AVCaptureMetadataOutputObjectsDelegate {
        let onScanned: @MainActor (String) -> Void
        var session: AVCaptureSession?
        var videoDevice: AVCaptureDevice?
        private let sessionQueue = DispatchQueue(label: "com.vhotpot.qr.session", qos: .userInitiated)
        private var didScan = false

        init(onScanned: @escaping @MainActor (String) -> Void) { self.onScanned = onScanned }

        func startSession() {
            guard let session else { return }
            nonisolated(unsafe) let captureSession = session
            sessionQueue.async {
                if !captureSession.isRunning {
                    captureSession.startRunning()
                }
            }
        }

        func stopSession() {
            guard let session else { return }
            nonisolated(unsafe) let captureSession = session
            sessionQueue.async {
                if captureSession.isRunning {
                    captureSession.stopRunning()
                }
            }
        }

        nonisolated func metadataOutput(_ output: AVCaptureMetadataOutput, didOutput metadataObjects: [AVMetadataObject], from connection: AVCaptureConnection) {
            guard let obj = metadataObjects.first as? AVMetadataMachineReadableCodeObject,
                  let str = obj.stringValue else { return }
            Task { @MainActor [weak self] in
                guard let self, !self.didScan else { return }
                self.didScan = true
                self.stopSession()
                self.onScanned(str)
            }
        }
    }
}

private struct QRScannerSheetView: View {
    @Environment(\.dismiss) private var dismiss
    let onScanned: (String) -> Void

    @State private var authStatus: AVAuthorizationStatus = AVCaptureDevice.authorizationStatus(for: .video)
    @State private var torchOn = false

    var body: some View {
        NavigationStack {
            ZStack {
                Color.black.ignoresSafeArea()
                if authStatus == .authorized {
                    QRScannerView(isTorchOn: torchOn) { code in
                        onScanned(code)
                    }
                    .ignoresSafeArea()

                    // Clean Apple-style adaptive viewfinder frame overlay
                    GeometryReader { geo in
                        let boxSize = min(240, max(140, min(geo.size.width, geo.size.height) * 0.56))
                        VStack(spacing: 16) {
                            Spacer()
                            RoundedRectangle(cornerRadius: 24, style: .continuous)
                                .strokeBorder(Color.white.opacity(0.85), lineWidth: 2.5)
                                .frame(width: boxSize, height: boxSize)
                                .background(Color.clear)
                            Text("Point the camera at the QR code under Companion Devices on your PC.")
                                .font(.footnote.weight(.medium))
                                .foregroundStyle(.white.opacity(0.92))
                                .multilineTextAlignment(.center)
                                .padding(.horizontal, 18)
                                .padding(.vertical, 10)
                                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                            Spacer()
                        }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .padding(.horizontal, 24)
                    }
                } else if authStatus == .notDetermined {
                    VStack(spacing: 14) {
                        ProgressView().tint(.white)
                        Text("Requesting camera access…")
                            .font(.subheadline)
                            .foregroundStyle(.white.opacity(0.8))
                    }
                } else {
                    VStack(spacing: 16) {
                        Image(systemName: "camera.fill")
                            .font(.largeTitle)
                            .foregroundStyle(.white.opacity(0.75))
                        Text("Camera Access Required")
                            .font(.title3.weight(.semibold))
                            .foregroundStyle(.white)
                        Text("Enable Camera access for vHotpot in Settings to scan your PC's pairing QR code, or paste the pairing link instead.")
                            .font(.subheadline)
                            .foregroundStyle(.white.opacity(0.72))
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 28)
                        Button {
                            if let url = URL(string: UIApplication.openSettingsURLString) {
                                UIApplication.shared.open(url)
                            }
                        } label: {
                            Text("Open Settings")
                                .fontWeight(.semibold)
                                .padding(.horizontal, 20)
                        }
                        .buttonStyle(.borderedProminent)
                        .buttonBorderShape(.capsule)
                        .tint(VHotpotTheme.accent)
                    }
                }
            }
            .navigationTitle("Scan Pairing QR")
            .navigationBarTitleDisplayMode(.inline)
            .toolbarColorScheme(.dark, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                if authStatus == .authorized {
                    ToolbarItem(placement: .topBarTrailing) {
                        Button {
                            torchOn.toggle()
                        } label: {
                            Image(systemName: torchOn ? "flashlight.on.fill" : "flashlight.off.fill")
                        }
                        .accessibilityLabel(torchOn ? "Turn off flashlight" : "Turn on flashlight")
                    }
                }
            }
            .task {
                if authStatus == .notDetermined {
                    let granted = await AVCaptureDevice.requestAccess(for: .video)
                    authStatus = granted ? .authorized : .denied
                }
            }
        }
    }
}

struct EditPCAddressSheet: View {
    @EnvironmentObject private var appState: AppState
    @Environment(\.dismiss) private var dismiss
    @State private var host: String = ""
    @State private var portText: String = "8443"
    @State private var errorMessage: String?

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("Host or LAN IP (e.g. 192.168.1.25)", text: $host)
                        .keyboardType(.URL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    TextField("HTTPS Port (e.g. 8443)", text: $portText)
                        .keyboardType(.numberPad)
                } header: {
                    Text("PC Network Address")
                } footer: {
                    Text("Use this if your router blocks Bonjour or your PC's local IP changed. Your pinned TLS certificate stays verified.")
                }

                if let err = errorMessage {
                    Section {
                        Text(err).font(.footnote).foregroundStyle(VHotpotTheme.danger)
                    }
                }
            }
            .navigationTitle("Edit PC Address")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        let cleanHost = host.trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !cleanHost.isEmpty else {
                            errorMessage = "Enter a valid IP address or hostname."
                            return
                        }
                        guard let port = Int(portText.trimmingCharacters(in: .whitespacesAndNewlines)),
                              (1...65534).contains(port) else {
                            errorMessage = "Enter a valid port between 1 and 65534."
                            return
                        }
                        appState.updateManualHost(host: cleanHost, port: port)
                        dismiss()
                    }
                    .fontWeight(.semibold)
                }
            }
            .onAppear {
                if let r = appState.pairingReceipt {
                    host = r.host
                    portText = String(r.port)
                }
            }
        }
    }
}

struct PairingView: View {
    @EnvironmentObject private var appState: AppState
    @State private var pairingLink: String = ""
    @State private var showScanner = false
    @State private var busy = false
    @State private var errorMessage: String?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 22) {
                    // Clean Apple onboarding hero
                    VStack(spacing: 12) {
                        vHotpotBrandEmblem(size: 64)
                        Text("vHotpot")
                            .font(VHotpotTheme.heroTitleFont)
                            .foregroundStyle(VHotpotTheme.primaryText)
                        Text("Local Video Catalogue Companion")
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(VHotpotTheme.mutedSage)
                        Text("Pair this device once with your Windows PC over local Wi-Fi. Your PC's TLS certificate is pinned securely in Keychain.")
                            .font(.footnote)
                            .foregroundStyle(VHotpotTheme.mutedSage)
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 12)
                    }
                    .padding(.top, 12)

                    if let banner = appState.bannerError {
                        HStack(spacing: 10) {
                            Image(systemName: "exclamationmark.triangle.fill")
                                .foregroundStyle(VHotpotTheme.danger)
                            Text(banner)
                                .font(.footnote)
                                .foregroundStyle(VHotpotTheme.danger)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .padding(14)
                        .background(VHotpotTheme.danger.opacity(0.10), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    }

                    Button {
                        showScanner = true
                    } label: {
                        Label("Scan PC Pairing QR Code", systemImage: "qrcode.viewfinder")
                            .fontWeight(.semibold)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 4)
                    }
                    .buttonStyle(.borderedProminent)
                    .buttonBorderShape(.capsule)
                    .tint(VHotpotTheme.accent)
                    .controlSize(.large)

                    // Paste link card (Apple inset grouped style)
                    VStack(alignment: .leading, spacing: 12) {
                        HStack {
                            Text("Or Use a Pairing Link")
                                .font(.footnote.weight(.semibold))
                                .foregroundStyle(VHotpotTheme.primaryText)
                            Spacer()
                            Button {
                                if let pasted = UIPasteboard.general.string {
                                    pairingLink = pasted.trimmingCharacters(in: .whitespacesAndNewlines)
                                }
                            } label: {
                                Label("Paste", systemImage: "doc.on.clipboard")
                                    .font(.caption.weight(.semibold))
                            }
                            .buttonStyle(.bordered)
                            .buttonBorderShape(.capsule)
                            .controlSize(.small)
                        }

                        TextField("vhotpot://pair?host=...", text: $pairingLink, axis: .vertical)
                            .lineLimit(2...4)
                            .font(.caption.monospaced())
                            .padding(12)
                            .background(Color(uiColor: .tertiarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                            .autocorrectionDisabled()
                            .textInputAutocapitalization(.never)

                        if let err = errorMessage {
                            Text(err)
                                .font(.footnote)
                                .foregroundStyle(VHotpotTheme.danger)
                        }

                        Button {
                            Task { await pair(rawLink: pairingLink) }
                        } label: {
                            HStack(spacing: 8) {
                                if busy { ProgressView().controlSize(.small) }
                                Text(busy ? "Pairing & Pinning TLS…" : "Pair with Link")
                                    .fontWeight(.semibold)
                            }
                            .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                        .buttonBorderShape(.capsule)
                        .tint(VHotpotTheme.accent)
                        .controlSize(.regular)
                        .disabled(busy || pairingLink.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                    .padding(16)
                    .background(VHotpotTheme.cardSurface, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 18, style: .continuous)
                            .strokeBorder(VHotpotTheme.outerStroke, lineWidth: 0.5)
                    )

                    // Local Discovery card
                    VStack(alignment: .leading, spacing: 8) {
                        Label("Nearby vHotpot PCs", systemImage: "dot.radiowaves.left.and.right")
                            .font(.footnote.weight(.semibold))
                            .foregroundStyle(VHotpotTheme.primaryText)
                        if appState.bonjour.discovered.isEmpty {
                            Text("Enable Remote Access under Companion Devices on your Windows PC, then tap \"Pair another device\" to show the QR code.")
                                .font(.caption)
                                .foregroundStyle(VHotpotTheme.mutedSage)
                        } else {
                            ForEach(appState.bonjour.discovered) { pc in
                                HStack(spacing: 10) {
                                    Circle()
                                        .fill(VHotpotTheme.success)
                                        .frame(width: 8, height: 8)
                                    VStack(alignment: .leading, spacing: 1) {
                                        Text(pc.name)
                                            .font(.footnote.weight(.semibold))
                                            .foregroundStyle(VHotpotTheme.primaryText)
                                        Text("\(pc.host):\(pc.port) · Ready — scan QR code on PC to pair")
                                            .font(.caption2.monospacedDigit())
                                            .foregroundStyle(VHotpotTheme.mutedSage)
                                    }
                                    Spacer()
                                }
                                .padding(.vertical, 2)
                            }
                        }
                    }
                    .padding(16)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(VHotpotTheme.cardSurface, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 18, style: .continuous)
                            .strokeBorder(VHotpotTheme.outerStroke, lineWidth: 0.5)
                    )
                }
                .padding(.horizontal, 22)
                .padding(.bottom, 28)
                .frame(maxWidth: 480)
                .frame(maxWidth: .infinity)
            }
            .background(LiquidGlassAmbientBackground())
            .onAppear { appState.bonjour.start() }
            .onDisappear { appState.bonjour.stop() }
            .sheet(isPresented: $showScanner) {
                QRScannerSheetView { scanned in
                    showScanner = false
                    pairingLink = scanned
                    Task {
                        try? await Task.sleep(for: .milliseconds(250))
                        await pair(rawLink: scanned)
                    }
                }
            }
        }
    }

    private func pair(rawLink: String) async {
        guard let offer = PairingOfferParsed.parse(from: rawLink) else {
            errorMessage = "Invalid pairing link. Copy or scan a fresh pairing offer from Companion Devices on your PC."
            return
        }
        busy = true
        errorMessage = nil
        do {
            try await appState.pairWithOffer(offer)
        } catch {
            errorMessage = CompanionAPIError.friendlyMessage(for: error)
        }
        busy = false
    }
}

struct LoginView: View {
    @EnvironmentObject private var appState: AppState
    @State private var username = ""
    @State private var password = ""
    @State private var showPassword = false
    @State private var rememberForBiometrics = true
    @State private var busy = false
    @State private var errorMessage: String?
    @State private var routeUpdatedNote: String?
    @State private var showEditAddress = false
    @State private var showUnpairConfirm = false
    @FocusState private var focusedField: Field?

    private enum Field { case username, password }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 18) {
                    VStack(spacing: 10) {
                        vHotpotBrandEmblem(size: 56)
                        Text("Sign In")
                            .font(VHotpotTheme.heroTitleFont)
                            .foregroundStyle(VHotpotTheme.primaryText)
                        if let receipt = appState.pairingReceipt {
                            Text(receipt.bonjourName)
                                .font(.subheadline.weight(.medium))
                                .foregroundStyle(VHotpotTheme.mutedSage)
                        }
                    }
                    .padding(.top, 10)

                    // Trusted PC Status Card
                    if let receipt = appState.pairingReceipt {
                        VStack(alignment: .leading, spacing: 10) {
                            HStack(spacing: 8) {
                                reachabilityBadge
                                Spacer()
                                Button("Edit Address") {
                                    showEditAddress = true
                                }
                                .font(.caption.weight(.semibold))
                            }
                            VStack(alignment: .leading, spacing: 3) {
                                HStack(spacing: 6) {
                                    Image(systemName: "checkmark.shield.fill")
                                        .foregroundStyle(VHotpotTheme.success)
                                        .font(.caption)
                                    Text("https://\(receipt.host):\(receipt.port)")
                                        .font(.caption.monospacedDigit())
                                        .foregroundStyle(VHotpotTheme.primaryText)
                                        .lineLimit(1)
                                        .truncationMode(.middle)
                                }
                                Text("Pinned \(receipt.certSha256.prefix(12))…")
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(VHotpotTheme.mutedSage)
                                    .padding(.leading, 20)
                            }
                            if let note = routeUpdatedNote {
                                Label(note, systemImage: "arrow.triangle.2.circlepath")
                                    .font(.caption2.weight(.medium))
                                    .foregroundStyle(VHotpotTheme.accent)
                            }
                        }
                        .padding(14)
                        .background(VHotpotTheme.cardSurface, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 16, style: .continuous)
                                .strokeBorder(VHotpotTheme.outerStroke, lineWidth: 0.5)
                        )
                    }

                    // Calm informational notice (e.g. session ended after PC restart)
                    if let info = appState.loginInfoNotice, errorMessage == nil {
                        HStack(spacing: 8) {
                            Image(systemName: "info.circle.fill")
                                .foregroundStyle(VHotpotTheme.accent)
                            Text(info)
                                .font(.footnote)
                                .foregroundStyle(VHotpotTheme.primaryText)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .padding(12)
                        .background(VHotpotTheme.accent.opacity(0.09), in: RoundedRectangle(cornerRadius: 13, style: .continuous))
                    }

                    // Deduplicated single error banner
                    if let shownError = errorMessage ?? appState.bannerError {
                        HStack(alignment: .top, spacing: 8) {
                            Image(systemName: "exclamationmark.triangle.fill")
                                .foregroundStyle(VHotpotTheme.danger)
                            Text(shownError)
                                .font(.footnote)
                                .foregroundStyle(VHotpotTheme.danger)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .padding(12)
                        .background(VHotpotTheme.danger.opacity(0.10), in: RoundedRectangle(cornerRadius: 13, style: .continuous))
                    }

                    // Primary 1-tap Biometric Quick Sign-In when previously saved
                    if appState.hasQuickLoginSaved, BiometricAuthHelper.canUseBiometricsOrPasscode {
                        Button {
                            Task { await doBiometricLogin() }
                        } label: {
                            HStack(spacing: 8) {
                                if busy {
                                    ProgressView().controlSize(.small).tint(.white)
                                } else {
                                    Image(systemName: BiometricAuthHelper.biometrySystemImage)
                                }
                                Text("Sign In with \(BiometricAuthHelper.biometryDisplayName)")
                                    .fontWeight(.semibold)
                            }
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 4)
                        }
                        .buttonStyle(.borderedProminent)
                        .buttonBorderShape(.capsule)
                        .tint(VHotpotTheme.accent)
                        .controlSize(.large)
                        .disabled(busy)
                    }

                    // Apple Inset-Grouped Sign-In Form
                    VStack(spacing: 0) {
                        HStack(spacing: 10) {
                            Image(systemName: "person.fill")
                                .foregroundStyle(VHotpotTheme.mutedSage)
                                .frame(width: 20)
                            TextField("Username", text: $username)
                                .textContentType(.username)
                                .textInputAutocapitalization(.never)
                                .autocorrectionDisabled()
                                .submitLabel(.next)
                                .focused($focusedField, equals: .username)
                                .onSubmit { focusedField = .password }
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 13)

                        Divider().padding(.leading, 44)

                        HStack(spacing: 10) {
                            Image(systemName: "key.fill")
                                .foregroundStyle(VHotpotTheme.mutedSage)
                                .frame(width: 20)
                            Group {
                                if showPassword {
                                    TextField("Password", text: $password)
                                        .textInputAutocapitalization(.never)
                                        .autocorrectionDisabled()
                                } else {
                                    SecureField("Password", text: $password)
                                }
                            }
                            .textContentType(.password)
                            .submitLabel(.go)
                            .focused($focusedField, equals: .password)
                            .onSubmit { Task { await doLogin() } }

                            Button {
                                showPassword.toggle()
                            } label: {
                                Image(systemName: showPassword ? "eye.slash" : "eye")
                                    .foregroundStyle(VHotpotTheme.mutedSage)
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel(showPassword ? "Hide password" : "Show password")
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 13)

                        if BiometricAuthHelper.canUseBiometricsOrPasscode {
                            Divider().padding(.leading, 44)
                            Toggle(isOn: $rememberForBiometrics) {
                                Text("Save for \(BiometricAuthHelper.biometryDisplayName) sign-in")
                                    .font(.footnote)
                                    .foregroundStyle(VHotpotTheme.primaryText)
                            }
                            .tint(VHotpotTheme.success)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 10)
                        }
                    }
                    .background(VHotpotTheme.cardSurface, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 16, style: .continuous)
                            .strokeBorder(VHotpotTheme.outerStroke, lineWidth: 0.5)
                    )

                    if appState.hasQuickLoginSaved {
                        Button {
                            Task { await doLogin() }
                        } label: {
                            HStack(spacing: 8) {
                                if busy { ProgressView().controlSize(.small) }
                                Text(busy ? "Signing In…" : "Sign In")
                                    .fontWeight(.semibold)
                            }
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 4)
                        }
                        .buttonStyle(.bordered)
                        .buttonBorderShape(.capsule)
                        .tint(VHotpotTheme.accent)
                        .controlSize(.large)
                        .disabled(busy || username.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || password.isEmpty)
                    } else {
                        Button {
                            Task { await doLogin() }
                        } label: {
                            HStack(spacing: 8) {
                                if busy { ProgressView().controlSize(.small) }
                                Text(busy ? "Signing In…" : "Sign In")
                                    .fontWeight(.semibold)
                            }
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 4)
                        }
                        .buttonStyle(.borderedProminent)
                        .buttonBorderShape(.capsule)
                        .tint(VHotpotTheme.accent)
                        .controlSize(.large)
                        .disabled(busy || username.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || password.isEmpty)
                    }

                    // Unpair with confirmation dialog so accidental taps never wipe Keychain
                    Button("Unpair This Device", role: .destructive) {
                        showUnpairConfirm = true
                    }
                    .font(.footnote.weight(.medium))
                    .padding(.top, 6)
                }
                .padding(.horizontal, 22)
                .padding(.bottom, 28)
                .frame(maxWidth: 440)
                .frame(maxWidth: .infinity)
            }
            .background(LiquidGlassAmbientBackground())
            .onAppear {
                username = appState.pairingReceipt?.username ?? ""
                rememberForBiometrics = appState.hasQuickLoginSaved || BiometricAuthHelper.canUseBiometricsOrPasscode
                appState.bonjour.start()
                Task { await appState.probePCReachability() }
            }
            .onDisappear { appState.bonjour.stop() }
            .onChange(of: appState.bonjour.discovered) { _, list in
                if appState.autoHealRouteFromBonjourIfMatched(candidates: list) {
                    routeUpdatedNote = "PC address updated automatically via Bonjour."
                    Task { await appState.probePCReachability() }
                }
            }
            .sheet(isPresented: $showEditAddress) {
                EditPCAddressSheet()
            }
            .confirmationDialog(
                "Unpair This Device?",
                isPresented: $showUnpairConfirm,
                titleVisibility: .visible
            ) {
                Button("Unpair and Clear Local Cache", role: .destructive) {
                    appState.unpairDevice()
                }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text("This removes the trusted pairing receipt, saved quick sign-in, and cached thumbnails from this device. You can pair again later from Companion Devices on your PC.")
            }
        }
    }

    @ViewBuilder
    private var reachabilityBadge: some View {
        Button {
            Task { await appState.probePCReachability() }
        } label: {
            HStack(spacing: 6) {
                switch appState.pcReachability {
                case .checking:
                    ProgressView().controlSize(.mini)
                    Text("Checking PC…")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(VHotpotTheme.mutedSage)
                case .online:
                    Circle().fill(VHotpotTheme.success).frame(width: 8, height: 8)
                    Text("PC Online")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(VHotpotTheme.success)
                case .unreachable:
                    Circle().fill(VHotpotTheme.warning).frame(width: 8, height: 8)
                    Text("PC Unreachable · Tap to Retry")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(VHotpotTheme.warning)
                }
            }
        }
        .buttonStyle(.plain)
    }

    private func doLogin() async {
        busy = true
        errorMessage = nil
        appState.bannerError = nil
        do {
            try await appState.login(
                username: username,
                password: password,
                rememberForBiometrics: rememberForBiometrics && BiometricAuthHelper.canUseBiometricsOrPasscode
            )
            password = ""
        } catch let apiErr as CompanionAPIError {
            if case .deviceRevoked = apiErr {
                appState.handleAPIError(apiErr)
            } else {
                errorMessage = apiErr.localizedDescription
            }
        } catch {
            errorMessage = CompanionAPIError.friendlyMessage(for: error)
        }
        busy = false
    }

    private func doBiometricLogin() async {
        busy = true
        errorMessage = nil
        appState.bannerError = nil
        do {
            try await appState.loginWithBiometrics()
        } catch let apiErr as CompanionAPIError {
            if case .deviceRevoked = apiErr {
                appState.handleAPIError(apiErr)
            } else if case .invalidCredentials = apiErr {
                appState.clearQuickLoginPassword()
                errorMessage = "Saved password no longer matched the PC. Enter your current password to sign in."
            } else {
                errorMessage = apiErr.localizedDescription
            }
        } catch {
            let nsErr = error as NSError
            // Silently ignore user-cancelled Face ID / Touch ID / passcode prompts
            let isLACancel = nsErr.domain == LAError.errorDomain && (
                nsErr.code == LAError.userCancel.rawValue
                || nsErr.code == LAError.systemCancel.rawValue
                || nsErr.code == LAError.appCancel.rawValue
                || nsErr.code == LAError.userFallback.rawValue
            )
            if !isLACancel {
                errorMessage = CompanionAPIError.friendlyMessage(for: error)
            }
        }
        busy = false
    }
}

struct SuperUserUnlockSheet: View {
    @EnvironmentObject private var appState: AppState
    @Environment(\.dismiss) private var dismiss
    @State private var password = ""
    @State private var showPassword = false
    @State private var saveForBiometrics = false
    @State private var busy = false
    @State private var errorMessage: String?
    @FocusState private var isPasswordFocused: Bool

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 18) {
                    vHotpotBrandEmblem(size: 58, iconName: "lock.shield.fill", useVaultGradient: true)
                        .padding(.top, 14)

                    VStack(spacing: 6) {
                        Text("Super User")
                            .font(VHotpotTheme.detailTitleFont)
                            .foregroundStyle(VHotpotTheme.primaryText)
                        Text(
                            appState.superuserInitialized
                                ? "Unlock your encrypted Super User vault on this device without changing your PC's open profile."
                                : "Set up your Super User password on your Windows PC first before unlocking it here."
                        )
                        .font(.footnote)
                        .foregroundStyle(VHotpotTheme.mutedSage)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 12)
                    }

                    if !appState.superuserInitialized {
                        HStack(spacing: 10) {
                            Image(systemName: "desktopcomputer")
                                .foregroundStyle(VHotpotTheme.accent)
                            Text("Open vHotpot on Windows, click Switch next to Default in the sidebar, and create your Super User password.")
                                .font(.footnote)
                                .foregroundStyle(VHotpotTheme.primaryText)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .padding(14)
                        .background(VHotpotTheme.cardSurface, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 16, style: .continuous)
                                .strokeBorder(VHotpotTheme.outerStroke, lineWidth: 0.5)
                        )
                    } else {
                        if appState.hasSuperUserQuickUnlockSaved, BiometricAuthHelper.canUseBiometricsOrPasscode {
                            Button {
                                Task { await unlockWithBiometrics() }
                            } label: {
                                HStack(spacing: 8) {
                                    if busy {
                                        ProgressView().controlSize(.small).tint(.white)
                                    } else {
                                        Image(systemName: BiometricAuthHelper.biometrySystemImage)
                                    }
                                    Text("Unlock with \(BiometricAuthHelper.biometryDisplayName)")
                                        .fontWeight(.semibold)
                                }
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 4)
                            }
                            .buttonStyle(.borderedProminent)
                            .buttonBorderShape(.capsule)
                            .tint(VHotpotTheme.accent)
                            .controlSize(.large)
                            .disabled(busy)
                        }

                        VStack(spacing: 0) {
                            HStack(spacing: 10) {
                                Image(systemName: "lock.fill")
                                    .foregroundStyle(VHotpotTheme.mutedSage)
                                    .frame(width: 20)
                                Group {
                                    if showPassword {
                                        TextField("Super User password", text: $password)
                                            .textInputAutocapitalization(.never)
                                            .autocorrectionDisabled()
                                    } else {
                                        SecureField("Super User password", text: $password)
                                    }
                                }
                                .submitLabel(.go)
                                .focused($isPasswordFocused)
                                .onSubmit { Task { await unlock() } }

                                Button {
                                    showPassword.toggle()
                                } label: {
                                    Image(systemName: showPassword ? "eye.slash" : "eye")
                                        .foregroundStyle(VHotpotTheme.mutedSage)
                                }
                                .buttonStyle(.plain)
                                .accessibilityLabel(showPassword ? "Hide password" : "Show password")
                            }
                            .padding(.horizontal, 14)
                            .padding(.vertical, 13)

                            if BiometricAuthHelper.canUseBiometricsOrPasscode {
                                Divider().padding(.leading, 44)
                                Toggle(isOn: $saveForBiometrics) {
                                    Text("Unlock with \(BiometricAuthHelper.biometryDisplayName) next time")
                                        .font(.footnote)
                                        .foregroundStyle(VHotpotTheme.primaryText)
                                }
                                .tint(VHotpotTheme.success)
                                .padding(.horizontal, 14)
                                .padding(.vertical, 10)
                            }
                        }
                        .background(VHotpotTheme.cardSurface, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 16, style: .continuous)
                                .strokeBorder(VHotpotTheme.outerStroke, lineWidth: 0.5)
                        )

                        if let err = errorMessage {
                            Text(err)
                                .font(.footnote)
                                .foregroundStyle(VHotpotTheme.danger)
                                .multilineTextAlignment(.center)
                        }

                        if appState.hasSuperUserQuickUnlockSaved {
                            Button {
                                Task { await unlock() }
                            } label: {
                                HStack(spacing: 8) {
                                    if busy { ProgressView().controlSize(.small) }
                                    Text(busy ? "Unlocking…" : "Unlock Super User")
                                        .fontWeight(.semibold)
                                }
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 4)
                            }
                            .buttonStyle(.bordered)
                            .buttonBorderShape(.capsule)
                            .tint(VHotpotTheme.accent)
                            .controlSize(.large)
                            .disabled(busy || password.isEmpty)
                        } else {
                            Button {
                                Task { await unlock() }
                            } label: {
                                HStack(spacing: 8) {
                                    if busy { ProgressView().controlSize(.small) }
                                    Text(busy ? "Unlocking…" : "Unlock Super User")
                                        .fontWeight(.semibold)
                                }
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 4)
                            }
                            .buttonStyle(.borderedProminent)
                            .buttonBorderShape(.capsule)
                            .tint(VHotpotTheme.accent)
                            .controlSize(.large)
                            .disabled(busy || password.isEmpty)
                        }
                    }
                }
                .padding(.horizontal, 22)
                .padding(.bottom, 24)
                .frame(maxWidth: 440)
                .frame(maxWidth: .infinity)
            }
            .scrollDismissesKeyboard(.interactively)
            .background(LiquidGlassAmbientBackground())
            .navigationTitle("Unlock Super User")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
            }
            .onAppear {
                if appState.superuserInitialized && !appState.hasSuperUserQuickUnlockSaved {
                    isPasswordFocused = true
                }
            }
        }
    }

    private func unlock() async {
        busy = true
        errorMessage = nil
        do {
            try await appState.switchProfile(
                to: .superuser,
                password: password,
                saveForBiometrics: saveForBiometrics && BiometricAuthHelper.canUseBiometricsOrPasscode
            )
            password = ""
            dismiss()
        } catch let apiErr as CompanionAPIError {
            if case .deviceRevoked = apiErr {
                appState.handleAPIError(apiErr)
                dismiss()
            } else if case .sessionExpired = apiErr {
                appState.handleAPIError(apiErr)
                dismiss()
            } else if case .invalidCredentials = apiErr {
                errorMessage = apiErr.localizedDescription
            } else {
                errorMessage = apiErr.localizedDescription
            }
        } catch {
            errorMessage = CompanionAPIError.friendlyMessage(for: error)
        }
        busy = false
    }

    private func unlockWithBiometrics() async {
        busy = true
        errorMessage = nil
        do {
            try await appState.unlockSuperUserWithBiometrics()
            if appState.activeProfile == .superuser {
                dismiss()
            }
        } catch let apiErr as CompanionAPIError {
            if case .deviceRevoked = apiErr {
                appState.handleAPIError(apiErr)
                dismiss()
            } else if case .sessionExpired = apiErr {
                appState.handleAPIError(apiErr)
                dismiss()
            } else if case .invalidCredentials = apiErr {
                appState.clearSuperUserQuickUnlock()
                errorMessage = "Saved Super User password is no longer valid. Enter your password manually to unlock."
            } else {
                errorMessage = apiErr.localizedDescription
            }
        } catch {
            let nsErr = error as NSError
            let isLACancel = nsErr.domain == LAError.errorDomain && (
                nsErr.code == LAError.userCancel.rawValue
                || nsErr.code == LAError.systemCancel.rawValue
                || nsErr.code == LAError.appCancel.rawValue
                || nsErr.code == LAError.userFallback.rawValue
            )
            if !isLACancel {
                errorMessage = CompanionAPIError.friendlyMessage(for: error)
            }
        }
        busy = false
    }
}
