import AppKit
import AVFoundation

final class PreviewView: NSView {
    override func makeBackingLayer() -> CALayer { AVCaptureVideoPreviewLayer() }
    var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        previewLayer.videoGravity = .resizeAspect
        previewLayer.backgroundColor = NSColor.black.cgColor
    }

    required init?(coder: NSCoder) { nil }
}

final class Viewer: NSObject, NSApplicationDelegate {
    let window: NSWindow
    let preview = PreviewView(frame: .zero)
    let popup = NSPopUpButton()
    let status = NSTextField(labelWithString: "Requesting camera access…")
    var session: AVCaptureSession?

    override init() {
        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1100, height: 700),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Azure Kinect"
        window.minSize = NSSize(width: 640, height: 420)
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let content = NSView()
        window.contentView = content

        preview.translatesAutoresizingMaskIntoConstraints = false
        popup.translatesAutoresizingMaskIntoConstraints = false
        status.translatesAutoresizingMaskIntoConstraints = false
        status.lineBreakMode = .byTruncatingTail
        content.addSubview(preview)
        content.addSubview(popup)
        content.addSubview(status)

        NSLayoutConstraint.activate([
            popup.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 12),
            popup.bottomAnchor.constraint(equalTo: content.bottomAnchor, constant: -10),
            popup.widthAnchor.constraint(equalToConstant: 320),
            status.leadingAnchor.constraint(equalTo: popup.trailingAnchor, constant: 12),
            status.centerYAnchor.constraint(equalTo: popup.centerYAnchor),
            status.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -12),
            preview.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            preview.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            preview.topAnchor.constraint(equalTo: content.topAnchor),
            preview.bottomAnchor.constraint(equalTo: popup.topAnchor, constant: -8),
        ])

        popup.target = self
        popup.action = #selector(deviceChanged)
        reloadDevices(selectPreferred: true)

        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            startSelected()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                DispatchQueue.main.async {
                    if granted { self.startSelected() }
                    else { self.showDenied() }
                }
            }
        default:
            showDenied()
        }
    }

    func cameras() -> [AVCaptureDevice] {
        AVCaptureDevice.DiscoverySession(
            deviceTypes: [.external, .builtInWideAngleCamera, .continuityCamera],
            mediaType: .video,
            position: .unspecified
        ).devices
    }

    func reloadDevices(selectPreferred: Bool) {
        let previous = popup.titleOfSelectedItem
        popup.removeAllItems()
        let devices = cameras()
        for device in devices { popup.addItem(withTitle: device.localizedName) }
        if selectPreferred, let idx = devices.firstIndex(where: { $0.localizedName.contains("4K") }) {
            popup.selectItem(at: idx)
        } else if let previous, devices.contains(where: { $0.localizedName == previous }) {
            popup.selectItem(withTitle: previous)
        }
    }

    func showDenied() {
        status.stringValue = "Camera access denied. System Settings → Privacy & Security → Camera → Azure Kinect Viewer."
    }

    @objc func deviceChanged() { startSelected() }

    func startSelected() {
        guard let name = popup.titleOfSelectedItem,
              let device = cameras().first(where: { $0.localizedName == name }) else {
            status.stringValue = "Camera not found. Replug the Kinect and reopen this window."
            return
        }
        start(device)
    }

    func start(_ device: AVCaptureDevice) {
        session?.stopRunning()
        let session = AVCaptureSession()
        session.beginConfiguration()
        if session.canSetSessionPreset(.hd1920x1080) {
            session.sessionPreset = .hd1920x1080
        } else if session.canSetSessionPreset(.hd1280x720) {
            session.sessionPreset = .hd1280x720
        } else {
            session.sessionPreset = .high
        }
        do {
            let input = try AVCaptureDeviceInput(device: device)
            guard session.canAddInput(input) else {
                status.stringValue = "Cannot add \(device.localizedName)"
                return
            }
            session.addInput(input)
        } catch {
            status.stringValue = error.localizedDescription
            return
        }
        session.commitConfiguration()
        preview.previewLayer.session = session
        self.session = session
        status.stringValue = "Starting \(device.localizedName)…"
        DispatchQueue.global(qos: .userInitiated).async {
            session.startRunning()
            let preset = session.sessionPreset.rawValue
            DispatchQueue.main.async {
                self.status.stringValue = session.isRunning
                    ? "Live: \(device.localizedName)  (\(preset))"
                    : "Failed to start \(device.localizedName)"
            }
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

@main
struct KinectApp {
    static func main() {
        let app = NSApplication.shared
        let delegate = Viewer()
        app.delegate = delegate
        app.setActivationPolicy(.regular)
        app.run()
    }
}
