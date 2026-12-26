import SwiftUI

/// The whole app (Nolan, 2026-12-10: "simplify everything"): your toolset, and one button to add a tool to it.
/// Holders (toolboard / Gridfinity STL) are made on the website from the same toolset.
struct HomeView: View {
    @EnvironmentObject var settings: AppSettings
    @EnvironmentObject var uploads: PendingUploads
    @Environment(\.openURL) private var openURL
    @State private var tools: [LibraryToolRecord] = []
    @State private var serverOK: Bool?
    @State private var showSettings = false
    @State private var adding = false
    @State private var error: String?

    private let orange = Color(red: 0xf2 / 255, green: 0x6a / 255, blue: 0x1b / 255)

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Button { adding = true } label: {
                        Label("Add a tool", systemImage: "camera.fill")
                            .foregroundStyle(.white).font(.title3.weight(.semibold)).frame(maxWidth: .infinity).padding(.vertical, 10)
                    }
                    .buttonStyle(.borderedProminent).tint(orange)
                    .listRowInsets(EdgeInsets()).listRowBackground(Color.clear)
                } footer: {
                    Text("Lay one tool on a plain surface and take a photo from straight above. It is outlined for you — trace over any wrong part with your finger — then name it.")
                }

                Section {
                    if serverOK == false {
                        Label("Can’t reach your Mac at \(settings.serverHost). Tools you add are kept on the phone and sent when it is back.", systemImage: "wifi.exclamationmark")
                            .font(.footnote).foregroundStyle(.orange)
                    }
                    if uploads.pendingCount > 0 {
                        Label(uploads.isUploading ? "Sending \(uploads.pendingCount)…" : "\(uploads.pendingCount) waiting to send",
                              systemImage: "icloud.and.arrow.up")
                            .font(.footnote).foregroundStyle(.secondary)
                    }
                    if tools.isEmpty && serverOK == true {
                        Text("No tools yet.").foregroundStyle(.secondary)
                    }
                    ForEach(tools) { tool in
                        HStack(spacing: 12) {
                            AsyncImage(url: LibraryClient(base: settings.apiBase).thumbURL(tool)) { img in
                                img.resizable().scaledToFill()
                            } placeholder: { Color(white: 0.9) }
                            .frame(width: 52, height: 52).clipShape(RoundedRectangle(cornerRadius: 8))
                            VStack(alignment: .leading, spacing: 2) {
                                Text(tool.name).font(.headline)
                                Text(subtitle(tool)).font(.caption).foregroundStyle(.secondary)
                            }
                        }
                    }
                    .onDelete(perform: delete)
                } header: {
                    Text(tools.isEmpty ? "Your toolset" : "Your toolset · \(tools.count)")
                }

                if !tools.isEmpty {
                    Section {
                        Button { openURL(settings.webBase) } label: {
                            Label("Make a holder", systemImage: "square.grid.3x3.fill")
                        }
                    } footer: {
                        Text("Opens the website (\(settings.webBase.absoluteString)) — best on your computer. Pick tools, choose Toolboard or Gridfinity, download the STL.")
                    }
                }
            }
            .navigationTitle("ToolCutter")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button { showSettings = true } label: { Image(systemName: "gearshape") }.accessibilityLabel("Settings")
                }
            }
            .navigationDestination(isPresented: $adding) { ToolCaptureView() }
            .sheet(isPresented: $showSettings, onDismiss: { Task { await refresh() } }) { SettingsView().environmentObject(settings) }
            .alert("Couldn’t delete", isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) {
                Button("OK", role: .cancel) {}
            } message: { Text(error ?? "") }
            .task { await refresh() }
            .refreshable { await refresh() }
            .onChange(of: adding) { _, now in if !now { Task { await refresh() } } }
            .onChange(of: uploads.uploadedCount) { _, _ in Task { await refresh() } }
        }
    }

    private func subtitle(_ t: LibraryToolRecord) -> String {
        var parts: [String] = []
        if let b = t.bbox_mm, b.count == 2 { parts.append(String(format: "%.0f × %.0f mm", b[0], b[1])) }
        if let th = t.thickness_mm { parts.append(String(format: "%.0f mm thick", th)) }
        return parts.joined(separator: " · ")
    }

    private func refresh() async {
        uploads.flush(settings: settings)
        do {
            tools = try await LibraryClient(base: settings.apiBase).toolset()
            serverOK = true
        } catch {
            serverOK = false
        }
    }

    private func delete(_ offsets: IndexSet) {
        let doomed = offsets.map { tools[$0] }
        tools.remove(atOffsets: offsets)
        Task {
            for t in doomed {
                do { try await LibraryClient(base: settings.apiBase).deleteTool(id: t.id) }
                catch { self.error = error.localizedDescription }
            }
            await refresh()
        }
    }
}

struct SettingsView: View {
    @EnvironmentObject var settings: AppSettings
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("Host or IP", text: $settings.serverHost).textInputAutocapitalization(.never).autocorrectionDisabled()
                    Stepper("API port \(settings.apiPort)", value: $settings.apiPort, in: 1...65535)
                    Stepper("Web port \(settings.webPort)", value: $settings.webPort, in: 1...65535)
                } header: {
                    Text("Your Mac")
                } footer: {
                    Text("The computer running the ToolCutter server. The phone and the Mac must be on the same Wi-Fi.")
                }
            }
            .navigationTitle("Settings")
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
    }
}
