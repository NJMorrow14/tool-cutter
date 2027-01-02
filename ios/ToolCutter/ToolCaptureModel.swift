import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import Vision
import Combine
import simd

/// One tool at a time (docs/tool-library.md, "Phone"): shutter -> automatic outline -> finger corrections ->
/// name -> saved into the toolset -> next tool. The thickness is measured by LiDAR and can be corrected.
///
/// Degrade, don't block: no LiDAR -> type the longest side; no SAM -> corrections are geometric (+ edge snap);
/// no Vision result -> SAM centre point, then "tap the tool", then "draw around it"; no network -> queued on disk.
@MainActor
final class ToolCaptureModel: ObservableObject {
    enum Phase: Equatable { case aiming, processing, editing, details, saving }

    @Published var phase: Phase = .aiming
    @Published private(set) var still: CaptureController.StillCapture?
    /// The photo everything is outlined on: the upright still, longest side <= `workSide` px.
    @Published private(set) var workImage: CGImage?
    private(set) var workIntrinsics: CameraIntrinsics?
    @Published private(set) var outline: OutlineState?
    @Published private(set) var findingOutline = false
    /// A correction or tap is being recalculated.
    @Published private(set) var busy = false
    /// One line telling the person what to do next / what just happened.
    @Published var hint: String?
    @Published private(set) var plane: Plane?
    @Published private(set) var scaleStatus = ""
    @Published private(set) var hasLidarScale = false
    @Published private(set) var encodedForCurrentPhoto = false
    @Published private(set) var samStatus = "loading"          // loading | ready | unavailable
    @Published private(set) var canUndo = false
    /// Tools in the toolset (the server's count plus what is still queued on the phone).
    @Published var toolCount = 0

    /// The camera must be at least this far above the surface. Closer, a tool that stands up off the table looks
    /// bigger than it is (its top is nearer the lens than the table the scale is measured on) and the pocket comes
    /// out the wrong size. Enforced only when LiDAR is actually reporting a height — no reading never blocks.
    static let minCameraHeightMm: Double = 500
    /// How far the tool stands above the surface, from the LiDAR depth (nil = not measurable); prefills "Thickness".
    @Published private(set) var measuredThicknessMm: Double?
    @Published private(set) var lastMethod: OutlineCorrection.Method?

    /// Keep the original instance map so a different object can be picked without running Vision again.
    private struct Foreground {
        let observation: VNInstanceMaskObservation
        let handler: VNImageRequestHandler
    }
    private var foreground: Foreground?
    @Published private(set) var subjectID: UUID?
    private var automaticOutline: OutlineState?
    /// Rings before each edit (an empty ring = "no outline"); masks are re-rasterised on undo to keep memory small.
    private struct Edit {
        var ring: [CGPoint]
        var prompts: [SAM2Engine.Prompt]
        var subjectID: UUID?
    }
    private var undoStack: [Edit] = []
    private var redoStack: [Edit] = []
    private var prompts: [SAM2Engine.Prompt] = []
    @Published private(set) var canRedo = false
    @Published private(set) var measuring = false
    @Published private(set) var saveError: String?
    private(set) var savingDetails = false
    private var measurementID = 0
    private let maxUndo = 20
    private var gradient: [Float]?
    private var photoToken = 0
    private var encodeTask: Task<Bool, Never>?
    private var capturedAt = Date()
    private var engine: SAM2Engine?

    nonisolated static let workSide = 2048

    init() {
        Task { [weak self] in
            let e = await Self.sharedSAM().value
            guard let self else { return }
            self.engine = e
            self.samStatus = e == nil ? "unavailable" : "ready"
        }
    }

    var edited: Bool { outline?.ring != automaticOutline?.ring }
    var imageSize: CGSize { workImage.map { CGSize(width: $0.width, height: $0.height) } ?? .zero }
    private var minAreaPx: Int { max(400, Int(imageSize.width * imageSize.height) / 500) }

    // MARK: - SAM (one engine for the app, one serial queue for everything that touches it)

    private static var samLoad: Task<SAM2Engine?, Never>?
    private static let samQueue = DispatchQueue(label: "toolcutter.sam2", qos: .userInitiated)

    /// The three Core ML models are compiled by Xcode into `<Name>.mlmodelc` at the bundle root, which is the
    /// directory SAM2Engine expects (it appends `SAM2_1Small<Part>FLOAT16.mlmodelc`).
    static func sharedSAM() -> Task<SAM2Engine?, Never> {
        if let t = samLoad { return t }
        let t = Task.detached(priority: .utility) { () -> SAM2Engine? in
            guard let dir = Bundle.main.resourceURL else { return nil }
            do { return try await SAM2Engine.load(modelsDirectory: dir) }
            catch { print("SAM2 unavailable: \(error)"); return nil }
        }
        samLoad = t
        return t
    }

    private static func onSAMQueue<T>(_ work: @escaping () -> T) async -> T {
        await withCheckedContinuation { c in samQueue.async { c.resume(returning: work()) } }
    }

    private static func offMain<T>(_ work: @escaping () -> T) async -> T {
        await withCheckedContinuation { c in DispatchQueue.global(qos: .userInitiated).async { c.resume(returning: work()) } }
    }

    // MARK: - Shutter -> automatic outline

    func shutter(controller: CaptureController) async {
        guard phase == .aiming else { return }
        phase = .processing
        clearPhoto()
        photoToken += 1
        let token = photoToken
        let s: CaptureController.StillCapture
        do { s = try await controller.captureStillWithDepth() }
        catch {
            hint = "Could not take the photo: \(error.localizedDescription)"
            phase = .aiming
            return
        }
        guard token == photoToken else { return }
        still = s
        capturedAt = Date()
        findingOutline = true
        let (img, K) = await Self.offMain { Self.makeWorkImage(s) }
        guard token == photoToken else { return }
        guard let img else { hint = "Could not read the photo"; phase = .aiming; findingOutline = false; return }
        workImage = img
        workIntrinsics = K
        phase = .editing
        startEncode(img, token: token)
        Task { [weak self] in
            let g = await Self.offMain { Self.gradient(of: img) }
            if let self, self.photoToken == token { self.gradient = g }
        }

        // Use the exact centre of the upright image, matching the fixed preview target.
        // A neighbouring object should never win just because it covers more pixels.
        let minArea = minAreaPx
        let target = CGPoint(x: Double(img.width) / 2, y: Double(img.height) / 2)
        let (instances, detected) = await Self.offMain {
            let instances = Self.foregroundInstances(img)
            let detected = instances.flatMap { Self.visionOutline(img, instances: $0, at: target, minArea: minArea) }
            return (instances, detected)
        }
        guard token == photoToken else { return }
        foreground = instances
        var first = detected
        if first == nil {
            first = await samOutline(at: target, token: token)
            guard token == photoToken else { return }
        }
        // A wrench or a pair of open pliers can have bare table in its centre.
        // Only look nearby if neither model could outline the exact target.
        if first == nil, let instances {
            first = await Self.offMain {
                Self.visionOutline(img, instances: instances, at: nil, minArea: minArea)
            }
            guard token == photoToken else { return }
        }
        automaticOutline = first
        outline = first
        findingOutline = false
        hint = nil
        measureOutline()
    }

    private func clearPhoto() {
        still = nil; workImage = nil; workIntrinsics = nil; outline = nil; automaticOutline = nil; foreground = nil
        subjectID = nil
        undoStack = []; redoStack = []; canUndo = false; canRedo = false; gradient = nil; prompts = []
        measurementID += 1; measuring = false; saveError = nil; hint = nil
        plane = nil; hasLidarScale = false; scaleStatus = ""; encodedForCurrentPhoto = false; lastMethod = nil
        measuredThicknessMm = nil
        busy = false; findingOutline = false
        encodeTask = nil
    }

    private func startEncode(_ img: CGImage, token: Int) {
        encodeTask = Task { [weak self] in
            guard let engine = await Self.sharedSAM().value, self?.photoToken == token else { return false }
            let ok = await Self.onSAMQueue { (try? engine.encode(img)) != nil }
            guard let self, self.photoToken == token else { return false }
            if ok { self.encodedForCurrentPhoto = true }
            return ok
        }
    }

    // MARK: - Corrections

    /// One finger stroke, in work-image pixels. Never waits for SAM: it is used only once the photo is encoded.
    func applyStroke(_ stroke: [CGPoint], snap: Bool) {
        guard phase == .editing, !busy, !findingOutline, stroke.count >= 2 else { return }
        let (w, h) = (Int(imageSize.width), Int(imageSize.height))
        guard let state = outline else {
            // nothing to correct: a loop drawn around the tool IS the outline
            let token = photoToken, area = minAreaPx
            busy = true
            Task {
                let loop = await Self.offMain {
                    OutlineCorrection.outlineFromLoop(stroke, imageWidth: w, imageHeight: h, minAreaPx: area)
                }
                guard token == photoToken else { return }
                busy = false
                if let loop { commit(loop) }
                else { hint = "Draw a closed loop around the whole tool." }
            }
            return
        }
        busy = true
        let token = photoToken
        let grad = snap ? gradient : nil
        let samEngine = snap && encodedForCurrentPhoto ? engine : nil
        Task { [weak self] in
            let work: () -> (state: OutlineState, method: OutlineCorrection.Method) = {
                let sam: (([SAM2Engine.Prompt]) throws -> BitMask)? = samEngine.map { e in { try e.predictMask(prompts: $0) } }
                return OutlineCorrection.applyStrokeDetailed(state: state, stroke: stroke, imageWidth: w, imageHeight: h,
                                                             gradient: grad, sam: sam)
            }
            let res = samEngine != nil ? await Self.onSAMQueue(work) : await Self.offMain(work)
            guard let self, self.photoToken == token else { return }
            self.busy = false
            guard res.state.ring != state.ring else {
                self.hint = "Start and end your stroke on the orange outline."
                return
            }
            self.commit(res.state)
            self.lastMethod = res.method
        }
    }

    private func samOutline(at p: CGPoint, token: Int) async -> OutlineState? {
        guard await encodeTask?.value == true, token == photoToken, let engine, let img = workImage else { return nil }
        let minA = minAreaPx
        return await Self.onSAMQueue {
            OutlineCorrection.pick(at: p, width: img.width, height: img.height, minArea: minA) { prompts in
                try engine.predictMask(prompts: prompts, preferWhole: true)
            }
        }
    }

    /// A new subject never inherits anchors or exclusions from the previous one.
    /// Keep the existing edit intact until a mask actually contains the tapped pixel.
    func pickTool(at p: CGPoint) {
        guard phase == .editing, !busy, !findingOutline, let img = workImage,
              p.x >= 0, p.y >= 0, p.x < CGFloat(img.width), p.y < CGFloat(img.height) else { return }
        let token = photoToken, minA = minAreaPx, instances = foreground
        let old = outline
        busy = true
        hint = nil
        Task {
            // Prefer the full-resolution instance. If the old outline surrounds
            // the target, use a fresh point prompt to separate overlapping objects.
            if let instances, old?.mask[Int(p.x), Int(p.y)] != 1 || samStatus == "unavailable" {
                let selected = await Self.offMain {
                    Self.visionOutline(img, instances: instances, at: p, minArea: minA)
                }
                guard token == photoToken else { return }
                if let selected, selected.ring != old?.ring {
                    busy = false
                    commit(selected, newSubject: true)
                    return
                }
            }
            let point = SAM2Engine.Prompt(x: p.x, y: p.y, label: 1)
            let selected = await samOutline(at: p, token: token)
            guard token == photoToken else { return }
            busy = false
            if let selected, selected.ring != old?.ring {
                commit(selected, points: [point], newSubject: true)
            } else {
                hint = "Try the middle of the tool, or drag to trace its edge."
            }
        }
    }

    /// Keep interior anchors when adding or excluding a part. A single positive
    /// point on a handle often segments just the handle, losing the tool head.
    func tap(at p: CGPoint, include: Bool) {
        guard phase == .editing, !busy, !findingOutline, include || outline != nil else { return }
        let token = photoToken, old = outline, previous = prompts, minA = minAreaPx
        busy = true
        hint = nil
        Task {
            guard await encodeTask?.value == true, let engine, token == photoToken else {
                if token == photoToken { busy = false; hint = "Trace the edge with your finger." }
                return
            }
            let result = await Self.onSAMQueue { () -> (OutlineState, [SAM2Engine.Prompt])? in
                var points = previous
                if points.isEmpty, let old {
                    points = OutlineCorrection.deepAnchors(mask: old.mask, avoid: nil, count: 2).map {
                        .init(x: $0.x, y: $0.y, label: 1)
                    }
                }
                points.removeAll { hypot($0.x - p.x, $0.y - p.y) < 6 }
                if points.count >= SAM2Engine.maxPrompts { points.remove(at: 2) }
                points.append(.init(x: p.x, y: p.y, label: include ? 1 : 0))
                guard points.contains(where: { $0.label == 1 }),
                      let mask = try? engine.predictMask(prompts: points),
                      let next = OutlineCorrection.initialOutline(mask: mask, minAreaPx: minA) else { return nil }
                return (next, points)
            }
            guard token == photoToken else { return }
            busy = false
            if let (next, points) = result { commit(next, points: points) }
            else { hint = "Try a point closer to the middle of the part, or trace its edge." }
        }
    }

    private var current: Edit { Edit(ring: outline?.ring ?? [], prompts: prompts, subjectID: subjectID) }

    private func commit(_ next: OutlineState?, points: [SAM2Engine.Prompt] = [], newSubject: Bool = false) {
        undoStack.append(current)
        if undoStack.count > maxUndo { undoStack.removeFirst() }
        redoStack.removeAll()
        if newSubject { subjectID = UUID() }
        install(next, points: points)
    }

    private func install(_ next: OutlineState?, points: [SAM2Engine.Prompt]) {
        outline = next
        prompts = points
        canUndo = !undoStack.isEmpty
        canRedo = !redoStack.isEmpty
        lastMethod = nil
        hint = nil
        measureOutline()
    }

    private func restore(_ edit: Edit) {
        guard let img = workImage else { return }
        let ring = edit.ring
        let state = ring.isEmpty ? nil : OutlineState(ring: ring, mask: OutlineEngine.rasterize(ring, width: img.width, height: img.height))
        subjectID = edit.subjectID
        install(state, points: edit.prompts)
    }

    func undo() {
        guard !busy, let edit = undoStack.popLast() else { return }
        redoStack.append(current)
        restore(edit)
    }

    func redo() {
        guard !busy, let edit = redoStack.popLast() else { return }
        undoStack.append(current)
        restore(edit)
    }

    func reset() {
        if edited {
            commit(automaticOutline)
            subjectID = nil
        }
    }
    func clearOutline() { if outline != nil { commit(nil) } }

    func retake() {
        photoToken += 1
        clearPhoto()
        phase = .aiming
    }

    // MARK: - Scale

    /// Refit after every mask change, even if the first fit succeeded. An older
    /// measurement must never overwrite the result of a new stroke or retake.
    private func measureOutline() {
        measurementID += 1
        let id = measurementID
        measuredThicknessMm = nil
        measuring = false
        guard let s = still, let k = workIntrinsics, let mask = outline?.mask else {
            plane = nil; hasLidarScale = false; scaleStatus = ""
            return
        }
        measuring = true
        Task {
            let result = await Self.offMain { () -> (Plane?, Double?) in
                let fit = Self.fitScalePlane(s, workK: k, toolMask: mask)
                let height = fit.flatMap { Self.measureThickness(s, workK: k, toolMask: mask, plane: $0) }
                return (fit, height)
            }
            guard id == measurementID else { return }
            setScale(result.0, still: s)
            measuredThicknessMm = hasLidarScale ? result.1 : nil
            measuring = false
        }
    }

    private func setScale(_ p: Plane?, still s: CaptureController.StillCapture) {
        if let p, p.inlierFraction >= 0.3, p.tiltDeg <= 25 {
            plane = p
            hasLidarScale = true
            scaleStatus = String(format: "Scale from LiDAR · %.0f mm · tilt %.0f°", p.distanceM * 1000, p.tiltDeg)
        } else {
            plane = nil
            hasLidarScale = false
            if s.depth == nil {
                scaleStatus = "No LiDAR depth — enter the tool's longest side in mm"
            } else if let p {
                scaleStatus = String(format: "Surface too tilted (%.0f°) or uneven for LiDAR scale — enter the longest side in mm", p.tiltDeg)
            } else {
                scaleStatus = "LiDAR could not find the surface — enter the tool's longest side in mm"
            }
        }
    }

    /// A measured length overrides scale, retaining the tilt correction and the
    /// point order used by the browser's photo-to-mm mapping.
    func polygonMm(thicknessMm: Double?, longestSideMm: Double?) -> (ring: [CGPoint], scale: [String: Any])? {
        guard !measuring, let ring = outline?.ring, ring.count >= 3, let k = workIntrinsics else { return nil }
        var mm: [CGPoint], mmPerPx: Double
        var scale: [String: Any]
        if let plane, hasLidarScale {
            (mm, mmPerPx) = OutlineEngine.projectToPlane(ring, intrinsics: k, plane: plane, raisedByMm: thicknessMm ?? 0)
            guard mm.count == ring.count, mmPerPx > 0 else { return nil }
            scale = ["method": "lidar_plane", "distance_mm": round1(plane.distanceM * 1000),
                     "tilt_deg": round1(plane.tiltDeg), "plane_inliers": round4(plane.inlierFraction)]
        } else {
            let bb = OutlineEngine.boundingBox(ring)
            mmPerPx = 400 / k.fx
            mm = ring.map { CGPoint(x: ($0.x - bb.minX) * mmPerPx, y: ($0.y - bb.minY) * mmPerPx) }
            scale = ["method": "assumed_distance", "distance_mm": 400.0]
        }
        if let length = longestSideMm {
            let span = OutlineEngine.toolSize(mm).width
            guard span > 0, length.isFinite, length > 0 else { return nil }
            let factor = length / span
            mm = mm.map { CGPoint(x: $0.x * factor, y: $0.y * factor) }
            mmPerPx *= factor
            if !hasLidarScale { scale.removeValue(forKey: "distance_mm") }
            scale["method"] = "manual_length"
            scale["longest_side_mm"] = length
        }
        scale["mm_per_px"] = round4(mmPerPx)
        return (mm, scale)
    }

    func sizeMm(thicknessMm: Double?, longestSideMm: Double?) -> CGSize? {
        guard hasLidarScale || longestSideMm != nil, let result = polygonMm(thicknessMm: thicknessMm, longestSideMm: longestSideMm) else { return nil }
        return OutlineEngine.toolSize(result.ring)
    }

    // MARK: - Save

    /// Builds the ToolRecord + photo, queues it (disk first), and kicks an upload. Returns the saved name.
    func save(name rawName: String, thicknessMm: Double?, longestSideMm: Double?,
              uploads: PendingUploads, settings: AppSettings) async -> String? {
        guard (phase == .editing || phase == .details), !busy, !measuring else { return nil }
        saveError = nil
        guard let poly = polygonMm(thicknessMm: thicknessMm, longestSideMm: longestSideMm), let s = still else {
            saveError = "Check the outline and thickness before saving."
            phase = .details
            return nil
        }
        guard OutlineEngine.area(poly.ring) >= 25 else {
            saveError = "This outline is smaller than 25 mm². Check the length or retrace the tool."
            phase = .details
            return nil
        }
        savingDetails = phase == .details
        phase = .saving
        let name = rawName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "Tool \(toolCount + 1)" : String(rawName.prefix(80))
        let id = Self.newToolId()
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime]
        iso.timeZone = TimeZone(identifier: "UTC")
        // The same outline in the UPLOADED photo's pixels (the photo goes up at <= 2000 px, the outline was drawn on
        // the <= 2048 px working copy): the server pairs it with polygon_mm, point for point, to learn how this photo
        // maps to millimetres, so the outline can be redrawn on the website later.
        let uploadLong = Double(min(2000, max(s.image.width, s.image.height)))
        let resize = uploadLong / Double(max(s.image.width, s.image.height))
        let sx = (Double(s.image.width) * resize).rounded() / imageSize.width
        let sy = (Double(s.image.height) * resize).rounded() / imageSize.height
        let outlinePx = (outline?.ring ?? []).map { [round2(Double($0.x) * sx), round2(Double($0.y) * sy)] }
        let record: [String: Any] = [
            "id": id, "name": name,
            "outline_px": outlinePx,
            "thickness_mm": thicknessMm.map { $0 as Any } ?? NSNull(),
            "polygon_mm": poly.ring.map { [round2(Double($0.x)), round2(Double($0.y))] },
            "captured_at": iso.string(from: capturedAt),
            "source": "phone_photo",
            "scale": poly.scale,
            "edited": edited,
            "notes": "",
        ]
        let image = s.image
        let jpeg = await Self.offMain { Self.jpeg(image, longestSide: 2000, quality: 0.9) }
        guard let json = try? JSONSerialization.data(withJSONObject: record), let jpeg else {
            saveError = "Could not prepare the tool for upload."
            phase = .details
            return nil
        }
        do {
            try uploads.enqueue(toolId: id, toolJSON: json, photoJPEG: jpeg)
        } catch {
            saveError = "Could not save on the phone: \(error.localizedDescription)"
            phase = .details
            return nil
        }
        toolCount += 1
        uploads.flush(settings: settings)
        photoToken += 1
        clearPhoto()
        hint = nil
        phase = .aiming
        return name
    }

    /// "N tools in your toolset": the server's count plus what is still queued here; offline, the queue is a floor.
    func refreshCount(settings: AppSettings, uploads: PendingUploads) async {
        if let tools = try? await LibraryClient(base: settings.apiBase).toolset() {
            toolCount = tools.count + uploads.pendingCount
        } else {
            toolCount = max(toolCount, uploads.pendingCount)
        }
    }

    // MARK: - Pure helpers (off the main actor)

    nonisolated static func newToolId() -> String {
        var g = SystemRandomNumberGenerator()
        return String(format: "%012llx", g.next() & 0xFFFF_FFFF_FFFF)
    }

    nonisolated static func makeWorkImage(_ s: CaptureController.StillCapture) -> (CGImage?, CameraIntrinsics) {
        let img = s.image
        let long = max(img.width, img.height)
        guard long > workSide else { return (img, s.intrinsics) }
        let f = Double(workSide) / Double(long)
        let w = max(1, Int((Double(img.width) * f).rounded())), h = max(1, Int((Double(img.height) * f).rounded()))
        return (resized(img, width: w, height: h), s.intrinsics.scaled(toWidth: w, height: h))
    }

    nonisolated static func resized(_ img: CGImage, width w: Int, height h: Int) -> CGImage? {
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        ctx.interpolationQuality = .high
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        return ctx.makeImage()
    }

    nonisolated static func jpeg(_ img: CGImage, longestSide: Int, quality: Double) -> Data? {
        let long = max(img.width, img.height)
        var out = img
        if long > longestSide {
            let f = Double(longestSide) / Double(long)
            guard let r = resized(img, width: Int((Double(img.width) * f).rounded()), height: Int((Double(img.height) * f).rounded())) else { return nil }
            out = r
        }
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(dest, out, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        return CGImageDestinationFinalize(dest) ? data as Data : nil
    }

    nonisolated static func gradient(of img: CGImage) -> [Float]? {
        let w = img.width, h = img.height
        var gray = [UInt8](repeating: 0, count: w * h)
        let ok: Bool = gray.withUnsafeMutableBytes { buf in
            guard let ctx = CGContext(data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                                      space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return false }
            ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        return ok ? OutlineEngine.gradientMagnitude(gray: gray, width: w, height: h) : nil
    }

    nonisolated private static func foregroundInstances(_ img: CGImage) -> Foreground? {
        let req = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(cgImage: img, orientation: .up, options: [:])
        do { try handler.perform([req]) } catch { return nil }
        guard let obs = req.results?.first, !obs.allInstances.isEmpty else { return nil }
        return Foreground(observation: obs, handler: handler)
    }

    /// Vision's labels and the working image are upright. Use the pixel under the
    /// crosshair or finger. Only an automatic centre miss may look for a nearby label.
    nonisolated private static func visionOutline(_ img: CGImage, instances: Foreground,
                                                 at point: CGPoint?, minArea: Int) -> OutlineState? {
        let obs = instances.observation, handler = instances.handler
        let labels = obs.instanceMask
        let lw = CVPixelBufferGetWidth(labels), lh = CVPixelBufferGetHeight(labels), stride = CVPixelBufferGetBytesPerRow(labels)
        guard lw > 0, lh > 0, CVPixelBufferGetPixelFormatType(labels) == kCVPixelFormatType_OneComponent8,
              CVPixelBufferLockBaseAddress(labels, .readOnly) == kCVReturnSuccess else { return nil }
        let hit: (Int, CGPoint)? = {
            defer { CVPixelBufferUnlockBaseAddress(labels, .readOnly) }
            guard let base = CVPixelBufferGetBaseAddress(labels)?.assumingMemoryBound(to: UInt8.self) else { return nil }
            let sx = CGFloat(img.width) / CGFloat(lw), sy = CGFloat(img.height) / CGFloat(lh)
            let seed: CGPoint
            if let point {
                seed = point
            } else if let nearby = OutlineCorrection.nearCentre(width: lw, height: lh, label: { base[$1 * stride + $0] }) {
                seed = CGPoint(x: nearby.x * sx, y: nearby.y * sy)
            } else { return nil }
            let x = min(lw - 1, Int(seed.x / sx)), y = min(lh - 1, Int(seed.y / sy))
            let label = Int(base[y * stride + x])
            return label > 0 && obs.allInstances.contains(label) ? (label, seed) : nil
        }()
        guard let (inst, seed) = hit,
              let buf = try? obs.generateScaledMaskForImage(forInstances: IndexSet(integer: inst), from: handler) else { return nil }
        CVPixelBufferLockBaseAddress(buf, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buf, .readOnly) }
        let bw = CVPixelBufferGetWidth(buf), bh = CVPixelBufferGetHeight(buf), rb = CVPixelBufferGetBytesPerRow(buf)
        guard let base = CVPixelBufferGetBaseAddress(buf), CVPixelBufferGetPixelFormatType(buf) == kCVPixelFormatType_OneComponent32Float else { return nil }
        let W = img.width, H = img.height
        var m = BitMask(width: W, height: H)
        for y in 0..<H {
            let sy = bh == H ? y : min(bh - 1, y * bh / H)
            let row = base.advanced(by: sy * rb).assumingMemoryBound(to: Float.self)
            for x in 0..<W {
                let sx = bw == W ? x : min(bw - 1, x * bw / W)
                if row[sx] > 0.5 { m.data[y * W + x] = 1 }
            }
        }
        return OutlineCorrection.initialOutline(mask: m, minAreaPx: minArea, at: seed)
    }

    /// How far the tool stands above the surface it lies on, in mm: the 90th percentile height of the LiDAR samples
    /// whose ray lands on the tool in the photo (the same mapping as `fitScalePlane`). nil when there are too few
    /// samples or the tool is thinner than the sensor can tell from the table (~4 mm) — then the field stays empty.
    nonisolated static func measureThickness(_ s: CaptureController.StillCapture, workK: CameraIntrinsics?, toolMask: BitMask?, plane: Plane) -> Double? {
        guard let depth = s.depth, let dK = s.depthIntrinsics, let workK, let m = toolMask, s.depthWidth > 0, s.depthHeight > 0 else { return nil }
        let dw = s.depthWidth, dh = s.depthHeight
        var heights = [Double]()
        for y in 0..<dh {
            for x in 0..<dw {
                let z = Double(depth[y * dw + x])
                guard z.isFinite, z > 0 else { continue }
                let X = (Double(x) - dK.cx) / dK.fx, Y = (Double(y) - dK.cy) / dK.fy
                let u = Int(floor(workK.fx * X + workK.cx + 0.5)), v = Int(floor(workK.fy * Y + workK.cy + 0.5))
                guard u >= 0, v >= 0, u < m.width, v < m.height, m[u, v] != 0 else { continue }
                // the plane's normal points at the camera, so a point above the surface has dot(n, P) - d > 0
                let h = (simd_dot(plane.normal, SIMD3<Double>(X * z, Y * z, z)) - plane.d) * 1000
                if h > 0 { heights.append(h) }
            }
        }
        guard heights.count >= 30 else { return nil }
        heights.sort()
        let t = heights[min(heights.count - 1, Int(Double(heights.count) * 0.9))]
        return t >= 4 && t <= 300 ? t.rounded() : nil
    }

    /// Fit the surface the tool lies on: depth pixels whose RAY lands on the tool in the photo are excluded (mapped
    /// through both intrinsics — same camera centre — so a different photo / depth field of view does not matter),
    /// dilated by 2 depth pixels.
    nonisolated static func fitScalePlane(_ s: CaptureController.StillCapture, workK: CameraIntrinsics, toolMask: BitMask?) -> Plane? {
        guard let depth = s.depth, let dK = s.depthIntrinsics, s.depthWidth > 0, s.depthHeight > 0 else { return nil }
        let dw = s.depthWidth, dh = s.depthHeight
        var exclude: BitMask?
        if let m = toolMask {
            var ex = BitMask(width: dw, height: dh)
            for y in 0..<dh {
                for x in 0..<dw {
                    let z = Double(depth[y * dw + x])
                    guard z.isFinite, z > 0 else { continue }
                    let X = (Double(x) - dK.cx) / dK.fx, Y = (Double(y) - dK.cy) / dK.fy
                    // integer-centre photo coordinate -> mask pixel floor(u + 0.5)
                    let u = Int(floor(workK.fx * X + workK.cx + 0.5)), v = Int(floor(workK.fy * Y + workK.cy + 0.5))
                    if u >= 0, v >= 0, u < m.width, v < m.height, m[u, v] != 0 { ex[x, y] = 1 }
                }
            }
            var dil = ex
            for y in 0..<dh { for x in 0..<dw where ex[x, y] != 0 {
                for yy in max(0, y - 2)...min(dh - 1, y + 2) { for xx in max(0, x - 2)...min(dw - 1, x + 2) { dil[xx, yy] = 1 } }
            } }
            exclude = dil
        }
        return OutlineEngine.fitPlane(depth: depth, width: dw, height: dh, intrinsics: dK, exclude: exclude)
    }
}

private func round1(_ v: Double) -> Double { (v * 10).rounded() / 10 }
private func round2(_ v: Double) -> Double { (v * 100).rounded() / 100 }
private func round4(_ v: Double) -> Double { (v * 10000).rounded() / 10000 }
