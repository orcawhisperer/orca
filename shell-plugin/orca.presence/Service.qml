import QtQuick
import Quickshell.Io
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

  readonly property alias stateStore: presenceStore

  Commons.Translations {
    id: translations
    directory: Qt.resolvedUrl("i18n")
  }

  StateStore {
    id: presenceStore
    onPreviewRequested: pill.preview()
  }

  // Separate from the bar widget's per-monitor "orca.presence" panel IPC.
  // No text, surfaces or user actions are accepted or returned.
  IpcHandler {
    target: "orca.voice"
    function preview(): string { return pill.preview() }
    function status(): string {
      return JSON.stringify({
        loaded: presenceStore.stateLoaded, seq: presenceStore.seq,
        bundle: String(Qt.resolvedUrl(".")).split("/").slice(-2, -1).join(""),
        mode: presenceStore.glowMode, preview: pill.previewing,
        visible: pill.visualShown, screen: pill.activeScreenName, guideVisible: guide.shown,
        glowWidth: pill.glowWidth, glowHeight: pill.glowHeight
      })
    }
  }

  OverlayPill {
    id: pill
    store: presenceStore
    strings: translations
    shell: root.shell
  }

  ControlGuide { id: guide; store: presenceStore }

  ApprovalOverlay {
    store: presenceStore
    strings: translations
    shell: root.shell
  }

  GlanceCard {
    store: presenceStore
    strings: translations
    shell: root.shell
  }
}
