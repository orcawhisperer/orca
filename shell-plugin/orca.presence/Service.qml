import QtQuick
import qs.Commons as Commons

// Service entry point for orca.presence.
// Mounted automatically at omarchy-shell startup; hosts the shared reactive
// StateStore and the always-ready floating Ambient Pill overlay.
Item {
  id: root
  visible: false

  property var shell: null
  property var manifest: null
  property string omarchyPath: ""

  readonly property alias stateStore: store

  Commons.Translations {
    id: strings
    directory: Qt.resolvedUrl("i18n")
  }

  StateStore {
    id: store
  }

  OverlayPill {
    store: store
    strings: strings
    shell: root.shell
  }

  AmbientGlow {
    store: store
    shell: root.shell
  }

  ApprovalOverlay {
    store: store
    strings: strings
    shell: root.shell
  }

  GlanceCard {
    store: store
    strings: strings
    shell: root.shell
  }
}
