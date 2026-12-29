import FinchMoEAppCore
import SwiftUI

public struct ModelStatusBadge: View {
    let model: AppModel

    public init(model: AppModel) {
        self.model = model
    }

    public var body: some View {
        HStack(spacing: 6) {
            statusDot
            Text(model.installDescriptor.shortName)
                .font(.callout.weight(.semibold))
                .lineLimit(1)
                .help(model.installDescriptor.repoID)
                .accessibilityLabel("Model")
                .accessibilityValue(model.installDescriptor.repoID)
        }
    }

    @ViewBuilder
    private var statusDot: some View {
        // Apple's engine has no load lifecycle: it is available whenever
        // the OS is, so the dot reads ready rather than "not loaded".
        if model.isAppleEngine {
            dot(.green)
        } else {
            switch model.presentation.severity {
            case .neutral: dot(.gray)
            case .active, .warning: dot(.orange)
            case .success: dot(.green)
            case .error: dot(.red)
            }
        }
    }

    private func dot(_ color: Color) -> some View {
        Circle().fill(color).frame(width: 8, height: 8).accessibilityHidden(true)
    }
}
