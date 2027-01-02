import SwiftUI
import UIKit

/// "Add a tool" (Nolan, 2026-12-10: "simply take an overhead photo of a tool, then it will be outlined on their
/// phone, which they can adjust ... by just outlining with their finger. Then they can name the tool and add it to
/// their toolset"). One screen that loops: aim -> shutter -> automatic outline -> finger corrections -> name -> next.
struct ToolCaptureView: View {
    @EnvironmentObject var settings: AppSettings
    @EnvironmentObject var uploads: PendingUploads
    @StateObject private var controller = CaptureController()
    @StateObject private var model = ToolCaptureModel()
    private enum Mode: String, CaseIterable { case trace = "Trace", pick = "Pick tool", add = "Include", remove = "Exclude" }
    @State private var mode: Mode = .trace
    @State private var snap = true
    @State private var fitRequest = 0
    @State private var showOutline = true
    @State private var toast: String?
    @State private var toastRun = 0

    var body: some View {
        capture.navigationBarTitleDisplayMode(.inline)
    }

    private var capture: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            if model.phase == .aiming {
                aiming
            } else {
                editing
            }
            if let toast {
                VStack {
                    Text(toast)
                        .font(.subheadline.weight(.semibold)).foregroundStyle(.white)
                        .padding(.horizontal, 14).padding(.vertical, 10)
                        .background(.black.opacity(0.75), in: Capsule())
                        .padding(.top, 8)
                    Spacer()
                }
                .transition(.move(edge: .top).combined(with: .opacity))
            }
        }
        .navigationTitle(model.phase == .aiming ? "Add a tool" : "Review outline")
        .toolbar {
            if model.phase == .editing {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Retake") { model.retake() }
                }
            }
        }
        .toolbarBackground(.black, for: .navigationBar)
        .toolbarColorScheme(.dark, for: .navigationBar)
        .onAppear { if model.phase == .aiming { controller.start() } }
        .onDisappear { controller.stop() }
        .onChange(of: model.phase) { old, new in
            // the camera runs only while aiming; editing a photo does not need it
            // (it keeps running through .processing: the still is taken from the live session)
            if new == .aiming && old != .aiming {
                mode = .trace
                showOutline = true
                controller.start()
            }
            if old == .processing && new == .editing { controller.stop() }
        }
        .task { await model.refreshCount(settings: settings, uploads: uploads) }
        .sheet(isPresented: Binding(get: { model.phase == .details || (model.phase == .saving && model.savingDetails) },
                                    set: { if !$0 && model.phase == .details { model.phase = .editing } })) {
            ToolDetailsSheet(model: model) { name, thickness, longest in
                Task { await save(name: name, thickness: thickness, longest: longest) }
            }
            .environmentObject(settings)
            .presentationDetents([.large])
            .interactiveDismissDisabled(model.phase == .saving)
        }
    }

    // MARK: - aiming

    private var aiming: some View {
        ZStack {
            if CaptureController.isSupported {
                // Position the target in the actual preview, independently of the
                // toolbar, guidance, queued uploads and bottom safe area.
                ARPreview(session: controller.session)
                    .overlay { CameraTarget().allowsHitTesting(false) }
                    .ignoresSafeArea()
            } else {
                Text("This needs an iPhone with ARKit.").foregroundStyle(.white).padding()
            }
            VStack(spacing: 10) {
                HStack {
                    lidarLine
                    Spacer()
                    levelGuide
                }
                .padding(10)
                .background(.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 10))
                if let h = model.hint {
                    Text(h).font(.footnote).foregroundStyle(.orange).multilineTextAlignment(.center)
                        .padding(8).background(.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 8))
                }
                Spacer()
                VStack(spacing: 5) {
                    Text("Aim the crosshair at the tool’s center")
                        .font(.subheadline.weight(.semibold))
                    Text(tooClose
                         ? String(format: "Raise the phone another %.0f cm.", ceil((ToolCaptureModel.minCameraHeightMm - controller.cameraHeightMm) / 10))
                         : "Keep the whole tool in the photo.")
                        .font(.footnote).foregroundStyle(tooClose ? .orange : .white)
                }
                .multilineTextAlignment(.center).foregroundStyle(.white)
                .padding(.horizontal, 14).padding(.vertical, 10)
                .background(.black.opacity(0.65), in: RoundedRectangle(cornerRadius: 12))
                HStack(alignment: .center) {
                    counter.frame(maxWidth: .infinity, alignment: .leading)
                    shutterButton
                    Color.clear.frame(maxWidth: .infinity, maxHeight: 1)
                }
                uploadLine
            }
            .padding()
        }
    }

    /// The arrow guides tilt only. The aiming point never moves.
    private var levelGuide: some View {
        let offset = controller.tiltOffset
        let level = controller.tiltDegrees < 3
        return HStack(spacing: 5) {
            Image(systemName: level ? "checkmark.circle.fill" : "arrow.up")
                .rotationEffect(.radians(level ? 0 : atan2(Double(offset.width), -Double(offset.height))))
            Text(level ? "Level" : String(format: "Tilt %.0f°", controller.tiltDegrees))
        }
        .font(.footnote.weight(.semibold).monospacedDigit())
        .foregroundStyle(level ? .green : .orange)
        .accessibilityElement(children: .combine)
    }

    private var lidarLine: some View {
        let cm = controller.cameraHeightMm / 10
        let text: String
        let color: Color
        if !CaptureController.supportsDepth { text = "No LiDAR · type sizes"; color = .orange }
        else if !controller.hasDepth || cm == 0 { text = "LiDAR · looking…"; color = .white.opacity(0.7) }
        else if tooClose { text = String(format: "Too close · %.0f cm", cm); color = .orange }
        else { text = String(format: "LiDAR · %.0f cm", cm); color = .green }
        return Label(text, systemImage: "ruler").font(.footnote.weight(.semibold)).foregroundStyle(color)
    }

    /// LiDAR says the phone is nearer the surface than the minimum. No reading = not too close (never block on it).
    private var tooClose: Bool {
        CaptureController.supportsDepth && controller.hasDepth && controller.cameraHeightMm > 0
            && controller.cameraHeightMm < ToolCaptureModel.minCameraHeightMm
    }

    private var shutterButton: some View {
        Button {
            UIImpactFeedbackGenerator(style: .heavy).impactOccurred()
            Task { await model.shutter(controller: controller) }
        } label: {
            ZStack {
                Circle().fill(.white).frame(width: 66, height: 66)
                Circle().stroke(.white, lineWidth: 4).frame(width: 80, height: 80)
            }
            .opacity(tooClose ? 0.3 : 1)
        }
        .disabled(model.phase != .aiming || controller.isCapturing || !CaptureController.isSupported || tooClose)
        .accessibilityLabel("Take photo")
    }

    private var counter: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text("\(model.toolCount)").font(.title2.weight(.bold).monospacedDigit())
            Text("in your toolset").font(.caption2).lineLimit(2)
        }
        .foregroundStyle(.white)
    }

    @ViewBuilder private var uploadLine: some View {
        if uploads.pendingCount > 0 {
            Text(uploads.isUploading ? "uploading \(uploads.pendingCount)…"
                 : "\(uploads.pendingCount) queued" + (uploads.lastError.map { " · \($0)" } ?? ""))
                .font(.caption2).foregroundStyle(.white.opacity(0.7)).lineLimit(1)
        }
    }

    // MARK: - editing

    private var locked: Bool { model.busy || model.findingOutline || model.workImage == nil }

    private var instruction: String {
        if model.busy { return "Updating outline…" }
        if locked { return " " }
        if !showOutline { return "Tap the eye to resume editing." }
        if let hint = model.hint { return hint }
        if model.outline == nil {
            return "Tap the tool or draw a loop around it."
        }
        switch mode {
        case .trace: return "Tap another tool to select it. Drag along the edge to trace."
        case .pick: return "Tap the middle of the tool you want to outline."
        case .add: return "Tap a missing part to include it."
        case .remove: return "Tap an unwanted part to exclude it."
        }
    }

    private var editing: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                if model.busy { ProgressView().tint(.orange).controlSize(.small) }
                Text(instruction).font(.footnote).foregroundStyle(.white)
                    .multilineTextAlignment(.center).lineLimit(2, reservesSpace: true)
            }
            .padding(.horizontal, 10)
            ZStack {
                OutlineEditorView(image: model.workImage, ring: model.outline?.ring, busy: locked,
                                  fitRequest: fitRequest, showOutline: showOutline,
                                  picking: mode == .pick, subjectID: model.subjectID,
                                  onStroke: { model.applyStroke($0, snap: snap); mode = .trace },
                                  onTap: { point in
                                      if model.outline == nil || mode == .trace || mode == .pick {
                                          model.pickTool(at: point)
                                      } else {
                                          model.tap(at: point, include: mode == .add)
                                      }
                                  })
                if model.findingOutline || model.workImage == nil {
                    VStack(spacing: 10) {
                        ProgressView().tint(.white)
                        Text(model.workImage == nil ? "Taking photo…" : "Finding outline…").foregroundStyle(.white)
                    }.padding(16).background(.black.opacity(0.65), in: RoundedRectangle(cornerRadius: 12))
                }
            }
            editToolbar
        }
        .preferredColorScheme(.dark)
        .onChange(of: mode) { _, _ in model.hint = nil; showOutline = true }
        .onChange(of: model.subjectID) { _, _ in mode = .trace; showOutline = true }
        .onChange(of: model.outline == nil) { _, empty in if empty { mode = .trace; showOutline = true } }
    }

    private var dimensions: String {
        if model.measuring { return "Measuring…" }
        guard let size = model.sizeMm(thicknessMm: model.measuredThicknessMm, longestSideMm: nil) else {
            return model.outline == nil ? "No outline yet" : "Enter length to scale"
        }
        return String(format: "%.1f × %.1f mm", size.width, size.height)
    }

    private var editToolbar: some View {
        VStack(spacing: 4) {
            if model.outline != nil {
                Picker("Correction", selection: $mode) {
                    ForEach(Mode.allCases, id: \.self) { option in
                        if model.samStatus != "unavailable" || option == .pick || option == .trace {
                            Text(option.rawValue).tag(option)
                        }
                    }
                }
                .pickerStyle(.segmented)
                .disabled(locked)
            }
            HStack(spacing: 0) {
                icon("Undo", "arrow.uturn.backward") { model.undo(); showOutline = true }.disabled(!model.canUndo)
                icon("Redo", "arrow.uturn.forward") { model.redo(); showOutline = true }.disabled(!model.canRedo)
                icon("Fit photo or tool", "viewfinder") { fitRequest += 1 }
                icon(showOutline ? "Show photo only" : "Show outline", showOutline ? "eye" : "eye.slash") {
                    showOutline.toggle()
                }.disabled(model.outline == nil)
                Menu {
                    Toggle("Snap to edges", isOn: $snap)
                    Button("Restore automatic outline") { model.reset(); mode = .trace; showOutline = true }.disabled(!model.edited)
                    Button("Draw from scratch") { model.clearOutline() }.disabled(model.outline == nil)
                } label: {
                    Image(systemName: "ellipsis.circle").frame(maxWidth: .infinity, minHeight: 44)
                }.accessibilityLabel("Outline options")
            }
            .font(.title3).foregroundStyle(.white).disabled(locked)
            HStack {
                Button { model.phase = .details } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        Label("Name & size", systemImage: "pencil").font(.subheadline.weight(.medium))
                        Text(dimensions).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                    }.frame(maxWidth: .infinity, minHeight: 46, alignment: .leading).contentShape(Rectangle())
                }.foregroundStyle(.white)
                Button {
                    if model.hasLidarScale {
                        Task { await save(name: "", thickness: model.measuredThicknessMm, longest: nil) }
                    } else { model.phase = .details }
                } label: {
                    Text(model.hasLidarScale ? "Add tool" : "Set size").font(.headline)
                        .frame(maxWidth: .infinity, minHeight: 34)
                }
                .buttonStyle(.borderedProminent).tint(Color(red: 0.95, green: 0.42, blue: 0.11))
            }
            .disabled(locked || model.outline == nil || model.measuring || model.phase != .editing)
        }
        .padding(.horizontal, 16).padding(.vertical, 8)
        .background(Color(white: 0.1))
    }

    private func icon(_ label: String, _ name: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: name).frame(maxWidth: .infinity, minHeight: 44).contentShape(Rectangle())
        }.accessibilityLabel(label)
    }

    // MARK: - save

    private func save(name: String, thickness: Double?, longest: Double?) async {
        guard let saved = await model.save(name: name, thicknessMm: thickness, longestSideMm: longest,
                                           uploads: uploads, settings: settings) else { return }
        UINotificationFeedbackGenerator().notificationOccurred(.success)
        toastRun += 1
        let run = toastRun
        withAnimation { toast = "\(saved) added to your toolset" }
        try? await Task.sleep(nanoseconds: 2_500_000_000)
        if run == toastRun { withAnimation { toast = nil } }
    }
}

/// An open crosshair keeps the exact pixel being aimed at visible.
private struct CameraTarget: View {
    var body: some View {
        ZStack {
            ForEach(0..<4, id: \.self) { i in
                Path { path in
                    path.move(to: CGPoint(x: 7, y: 24))
                    path.addLine(to: CGPoint(x: 7, y: 7))
                    path.addLine(to: CGPoint(x: 24, y: 7))
                }
                .stroke(.white, style: StrokeStyle(lineWidth: 2.5, lineCap: .round, lineJoin: .round))
                .rotationEffect(.degrees(Double(i) * 90))
            }
            Circle().stroke(.white, lineWidth: 1.5).frame(width: 30, height: 30)
            ForEach(0..<4, id: \.self) { i in
                Capsule().fill(Color(red: 1, green: 0.47, blue: 0.08))
                    .frame(width: 3, height: 18).offset(y: -13)
                    .rotationEffect(.degrees(Double(i) * 90))
            }
        }
        .frame(width: 100, height: 100)
        .shadow(color: .black.opacity(0.95), radius: 1.5)
        .accessibilityHidden(true)
    }
}

/// Optional name, depth and caliper override. Keep Add reachable above the keyboard.
struct ToolDetailsSheet: View {
    @ObservedObject var model: ToolCaptureModel
    var onSave: (_ name: String, _ thicknessMm: Double?, _ longestSideMm: Double?) -> Void
    @State private var name = ""
    @State private var thickness = ""
    @State private var longest = ""
    private enum Field { case name, thickness, length }
    @FocusState private var focused: Field?
    @State private var confirmEstimate = false

    private var thicknessValue: Double? { Self.number(thickness).flatMap { $0 > 0 && $0 <= 300 ? $0 : nil } }
    private var longestValue: Double? { Self.number(longest).flatMap { $0.isFinite && $0 > 0 && $0 <= 10000 ? $0 : nil } }

    private var invalidThickness: Bool { !thickness.isEmpty && thicknessValue == nil }
    private var invalidLength: Bool { !longest.isEmpty && longestValue == nil }
    private var estimate: Bool { !model.hasLidarScale && longestValue == nil }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("Tool \(model.toolCount + 1)", text: $name).focused($focused, equals: .name)
                        .accessibilityLabel("Tool name").submitLabel(.done)
                    HStack {
                        Text("Thickness")
                        Spacer()
                        TextField("Optional", text: $thickness).focused($focused, equals: .thickness)
                            .keyboardType(.decimalPad).multilineTextAlignment(.trailing).frame(width: 100)
                        Text("mm").foregroundStyle(.secondary)
                    }
                    HStack {
                        Text("Measured length")
                        Spacer()
                        TextField(model.hasLidarScale ? "Optional" : "Length", text: $longest)
                            .focused($focused, equals: .length).keyboardType(.decimalPad)
                            .multilineTextAlignment(.trailing).frame(width: 100)
                        Text("mm").foregroundStyle(.secondary)
                    }
                } footer: {
                    VStack(alignment: .leading, spacing: 6) {
                        if invalidThickness { Text("Enter a thickness over 0 and up to 300 mm.").foregroundStyle(.orange) }
                        else if thicknessValue == nil { Text("With no thickness, the pocket defaults to 10 mm deep.") }
                        else if let m = model.measuredThicknessMm, thicknessValue == m { Text("LiDAR filled in the thickness. You can edit it.") }
                        if invalidLength { Text("Enter a length over 0 and up to 10,000 mm.").foregroundStyle(.orange) }
                        else if estimate { Text("Enter the length for a real-size pocket. Without it, size is only an estimate.").foregroundStyle(.orange) }
                        else if longestValue != nil { Text("The measured length sets the scale for the whole tool.") }
                        else { Text(model.scaleStatus) }
                        Text("Measure the long side of a snug rectangle around the tool, even if it sits diagonally in the photo.")
                    }
                }
                if let size = model.sizeMm(thicknessMm: thicknessValue, longestSideMm: longestValue) {
                    LabeledContent("Outline", value: String(format: "%.1f × %.1f mm", size.width, size.height))
                }
                if let error = model.saveError { Text(error).foregroundStyle(.orange) }
            }
            .scrollDismissesKeyboard(.interactively)
            .onAppear {
                if let m = model.measuredThicknessMm { thickness = String(Int(m)) }
                focused = model.hasLidarScale ? .name : .length
            }
            .navigationTitle("Name & size")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Back") { model.phase = .editing }.disabled(model.phase == .saving)
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Add tool") {
                        if estimate { confirmEstimate = true }
                        else { onSave(name, thicknessValue, longestValue) }
                    }.disabled(invalidLength || invalidThickness || model.phase == .saving || model.measuring)
                }
                ToolbarItemGroup(placement: .keyboard) {
                    Spacer()
                    Button("Done") { focused = nil }
                }
            }
            .alert("Save an estimated size?", isPresented: $confirmEstimate) {
                Button("Enter length", role: .cancel) { focused = .length }
                Button("Save estimate") { onSave(name, thicknessValue, nil) }
            } message: {
                Text("This assumes a 40 cm camera distance. Check the scale before printing.")
            }
        }
    }

    /// Accepts "28", "28.5" and "28,5" (decimal-pad comma locales).
    static func number(_ s: String) -> Double? {
        Double(s.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: ",", with: "."))
    }
}
