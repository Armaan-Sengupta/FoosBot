import AppKit
import AVFoundation
import CoreMedia
import CoreVideo
import os

private let fpsLog = Logger(subsystem: "local.foosball.azure-kinect-viewer", category: "fps")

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

final class FrameCounter: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    var onSample: ((Double, Int, Int) -> Void)?
    private var windowStart = CACurrentMediaTime()
    private var frames = 0

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        frames += 1
        let now = CACurrentMediaTime()
        let elapsed = now - windowStart
        guard elapsed >= 1.0, let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let fps = Double(frames) / elapsed
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        frames = 0
        windowStart = now
        DispatchQueue.main.async { self.onSample?(fps, width, height) }
    }
}

final class Viewer: NSObject, NSApplicationDelegate {
    let window: NSWindow
    let preview = PreviewView(frame: .zero)
    let popup = NSPopUpButton()
    let status = NSTextField(labelWithString: "Requesting camera access…")
    let frameCounter = FrameCounter()
    var session: AVCaptureSession?
    var modeLabel = ""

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

    /// Highest advertised rate, then the largest frame at that rate.
    func fastestFormat(_ device: AVCaptureDevice) -> (format: AVCaptureDevice.Format, range: AVFrameRateRange)? {
        var best: (format: AVCaptureDevice.Format, range: AVFrameRateRange)?
        for format in device.formats {
            for range in format.videoSupportedFrameRateRanges {
                guard let current = best else {
                    best = (format, range)
                    continue
                }
                let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
                let currentDims = CMVideoFormatDescriptionGetDimensions(current.format.formatDescription)
                let pixels = Int(dims.width) * Int(dims.height)
                let currentPixels = Int(currentDims.width) * Int(currentDims.height)
                if range.maxFrameRate > current.range.maxFrameRate
                    || (range.maxFrameRate == current.range.maxFrameRate && pixels > currentPixels) {
                    best = (format, range)
                }
            }
        }
        return best
    }

    func start(_ device: AVCaptureDevice) {
        session?.stopRunning()
        let session = AVCaptureSession()
        session.beginConfiguration()
        do {
            let input = try AVCaptureDeviceInput(device: device)
            guard session.canAddInput(input) else {
                status.stringValue = "Cannot add \(device.localizedName)"
                return
            }
            session.addInput(input)
            if let choice = fastestFormat(device) {
                try applyMaxRate(device, choice: choice)
                let dims = CMVideoFormatDescriptionGetDimensions(choice.format.formatDescription)
                modeLabel = "\(dims.width)x\(dims.height) @ \(Int(choice.range.maxFrameRate.rounded())) fps"
            }
        } catch {
            status.stringValue = error.localizedDescription
            return
        }
        let videoOutput = AVCaptureVideoDataOutput()
        videoOutput.alwaysDiscardsLateVideoFrames = false
        videoOutput.setSampleBufferDelegate(frameCounter, queue: DispatchQueue(label: "kinect.frames"))
        if session.canAddOutput(videoOutput) { session.addOutput(videoOutput) }
        session.commitConfiguration()
        // Committing the session can drop the device back to 15 fps. Pin the rate again.
        if let choice = fastestFormat(device) {
            try? applyMaxRate(device, choice: choice)
        }
        frameCounter.onSample = { [weak self] fps, width, height in
            guard let self else { return }
            let line = String(format: "Live: %@  %dx%d  measured %.1f fps", device.localizedName, width, height, fps)
            self.status.stringValue = line
            fpsLog.info("\(line, privacy: .public)")
        }
        preview.previewLayer.session = session
        self.session = session
        status.stringValue = "Starting \(device.localizedName) \(modeLabel)…"
        DispatchQueue.global(qos: .userInitiated).async {
            session.startRunning()
            if let choice = self.fastestFormat(device) {
                try? self.applyMaxRate(device, choice: choice)
            }
            let dur = device.activeVideoMinFrameDuration.seconds
            let locked = dur > 0 ? 1.0 / dur : 0
            fpsLog.info("locked \(self.modeLabel, privacy: .public) duration \(dur, privacy: .public) implied \(locked, privacy: .public)")
            DispatchQueue.main.async {
                if !session.isRunning {
                    self.status.stringValue = "Failed to start \(device.localizedName)"
                }
            }
        }
    }

    func applyMaxRate(_ device: AVCaptureDevice, choice: (format: AVCaptureDevice.Format, range: AVFrameRateRange)) throws {
        try device.lockForConfiguration()
        device.activeFormat = choice.format
        let frameDuration = choice.range.minFrameDuration
        device.activeVideoMinFrameDuration = frameDuration
        device.activeVideoMaxFrameDuration = frameDuration
        device.unlockForConfiguration()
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
