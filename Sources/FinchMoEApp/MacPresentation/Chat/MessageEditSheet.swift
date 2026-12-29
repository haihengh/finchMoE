import FinchMoEAppCore
import SwiftUI

/// Edit one turn in place.
///
/// A user message is re-sent from the edit: everything after it is dropped and
/// the model answers the edited question again. A reply is replaced by the new
/// text and the model continues from it. Both paths restore the session's
/// checkpoint behind the edit when the untouched prefix matches, so an edit
/// near the end only prefills the delta.
public struct MessageEditSheet: View {
    let message: ChatMessage
    let onSave: (String) -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var text: String

    public init(message: ChatMessage, onSave: @escaping (String) -> Void) {
        self.message = message
        self.onSave = onSave
        _text = State(initialValue: message.text)
    }

    private var isAssistant: Bool { message.role == .assistant }

    private var canSave: Bool {
        if isAssistant { return true }
        return !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    public var body: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: 12) {
                Text(isAssistant
                     ? "The edited text replaces this reply, and the model continues from it."
                     : "Everything after this message is dropped, and the model answers the edited question again.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)

                TextEditor(text: $text)
                    .font(.body)
                    .padding(8)
                    .frame(minHeight: 220)
                    .scrollContentBackground(.hidden)
                    .background(Color.secondary.opacity(0.06),
                                in: RoundedRectangle(cornerRadius: 8))
                    .overlay {
                        RoundedRectangle(cornerRadius: 8)
                            .stroke(.separator.opacity(0.6), lineWidth: 0.5)
                    }
            }
            .padding(20)
            .navigationTitle(isAssistant ? "Edit Reply" : "Edit Message")
            #if canImport(UIKit)
            .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        onSave(text)
                        dismiss()
                    }
                    .disabled(!canSave)
                }
            }
        }
        .frame(minWidth: 480, minHeight: 360)
    }
}
