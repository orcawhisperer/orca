import QtQuick
import Quickshell
import Quickshell.Wayland

// A small input-transparent layer. Only the compositor can position it.
// The marker expires here even if the daemon stops publishing snapshots.
Item {
  id: root
  required property var store
  readonly property var hint: store.controlGuide
  readonly property var target: {
    if (!hint || !Quickshell.screens) return null
    for (const output of Quickshell.screens) {
      if (output.name === hint.screen
          && Math.abs(output.width - hint.screen_width) <= 1
          && Math.abs(output.height - hint.screen_height) <= 1) return output
    }
    return null
  }
  readonly property double validUntil: hint ? hint.expires_at_ms : 0
  readonly property bool shown: markerWindow.visible && markerWindow.backingWindowVisible
  readonly property int inset: 7
  readonly property int layerLeft: hint ? Math.max(0, Math.min(
    hint.x - inset, hint.screen_width - markerWindow.implicitWidth)) : 0
  readonly property int layerTop: hint ? Math.max(0, hint.y - inset) : 0

  Timer { id: expiry }
  function arm() {
    expiry.stop()
    const ms = validUntil - Date.now()
    if (ms > 0 && ms <= 8000) {
      expiry.interval = ms
      expiry.start()
    }
  }
  Component.onCompleted: arm()
  onValidUntilChanged: arm()

  PanelWindow {
    id: markerWindow
    screen: root.target || null
    visible: !!root.target && expiry.running && !store.activeOverlay
    anchors { left: true; top: true }
    margins.left: root.layerLeft
    margins.top: root.layerTop
    implicitWidth: root.hint ? Math.min(root.hint.screen_width,
      root.hint.width + 2 * root.inset) : 1
    implicitHeight: root.hint ? Math.min(root.hint.screen_height - root.layerTop,
      root.hint.height + 2 * root.inset) : 1
    color: "transparent"
    exclusionMode: ExclusionMode.Ignore
    WlrLayershell.layer: WlrLayer.Overlay
    WlrLayershell.keyboardFocus: WlrKeyboardFocus.None
    WlrLayershell.namespace: "orca-control-guide"
    mask: Region {}

    Rectangle {
      id: frame
      x: root.hint ? root.hint.x - root.layerLeft - root.inset : 0
      y: root.hint ? root.hint.y - root.layerTop - root.inset : 0
      width: root.hint ? root.hint.width + 2 * root.inset : 0
      height: root.hint ? root.hint.height + 2 * root.inset : 0
      radius: 12
      color: "transparent"
      border.width: 2
      border.color: "#102923"

      Rectangle {
        anchors.fill: parent
        anchors.margins: 2
        radius: 10
        color: "transparent"
        border.width: 3
        border.color: "#41efcb"
      }
    }
  }
}
