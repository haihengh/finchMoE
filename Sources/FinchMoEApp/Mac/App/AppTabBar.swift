import FinchMoEAppCore
import FinchMoEMacPresentation
import SwiftUI

/// The custom tab strip under the traffic lights.
///
/// The window uses a hidden title bar, so this strip also owns the drag region
/// and leaves the traffic-light area clear. A native `TabView` would put its
/// tabs inside the title-bar chrome and fight the existing sidebar/HUD layout.
struct AppTabBar: View {
    @Binding var selection: AppTab
    let model: AppModel
    var sidebarToggle: Binding<Bool>? = nil
    @Environment(\.finchAccentColor) private var accentColor

    var body: some View {
        ZStack(alignment: .leading) {
            #if canImport(AppKit)
            Color.clear
                .contentShape(Rectangle())
                .gesture(WindowDragGesture())
            #endif

            HStack(spacing: 4) {
                ForEach(AppTab.allCases) { tab in
                    tabButton(tab)
                }
                Spacer(minLength: 12)
                if let sidebarToggle {
                    Button {
                        sidebarToggle.wrappedValue.toggle()
                    } label: {
                        Image(systemName: "sidebar.left")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(sidebarToggle.wrappedValue
                                             ? accentColor : Color.secondary)
                            .frame(width: 26, height: 26)
                            .contentShape(Circle())
                            .background(.regularMaterial, in: Circle())
                            .overlay {
                                Circle().stroke(.separator.opacity(0.5),
                                                lineWidth: 0.5)
                            }
                    }
                    .buttonStyle(.plain)
                    .help(sidebarToggle.wrappedValue
                          ? "Hide sidebar" : "Show sidebar")
                    .accessibilityLabel(sidebarToggle.wrappedValue
                                        ? "Hide sidebar" : "Show sidebar")
                }
                ModelControlView(model: model)
            }
            .padding(.leading, 84)
            .padding(.trailing, 16)
        }
        .frame(height: 42)
        .background(FinchPlatformColors.windowBackground.opacity(0.55))
    }

    private func tabButton(_ tab: AppTab) -> some View {
        let selected = selection == tab
        return Button {
            selection = tab
        } label: {
            HStack(spacing: 6) {
                Image(systemName: tab.systemImage)
                    .font(.system(size: 11, weight: .semibold))
                Text(tab.title)
                    .font(.system(size: 12, weight: selected ? .semibold : .medium))
            }
            .foregroundStyle(selected ? accentColor : Color.secondary)
            .padding(.horizontal, 12)
            .padding(.vertical, 5)
            .background {
                if selected {
                    Capsule().fill(accentColor.opacity(0.14))
                }
            }
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .help("\(tab.title) tab")
        .accessibilityLabel("\(tab.title) tab")
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}
