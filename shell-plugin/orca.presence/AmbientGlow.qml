import QtQuick
import QtQuick.Shapes
import Quickshell
import Quickshell.Wayland
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui

// Opt-in screen perimeter ambient glow ("edge" mode only).
// Uses Ui.OverlayWindow on WlrLayer.Overlay with WlrKeyboardFocus.None and an
// empty input mask so it NEVER steals keyboard focus or intercepts clicks.
// Completely unmapped whenever inactive -> 0% idle GPU/CPU.
Item {
  id: root
  visible: false

  required property var store
  property var shell: null

  readonly property bool glowActive: !!store && store.edgeGlowActive
  readonly property bool visualShown: glowActive && overlay.contentRevealed
  readonly property bool isListeningGlow: glowActive && !!store && (store.state === "listening" || store.awaitingFollowup)
  readonly property real audioLevel: isListeningGlow && store ? store.audioLevel : 0.0

  readonly property color accentColor: Commons.Color.accent
  readonly property color accentMid: Util.alpha(accentColor, 0.42)
  readonly property color accentClear: Util.alpha(accentColor, 0.0)

  readonly property int topDepth: Style.space(14)
  readonly property int sideDepth: Style.space(10)
  readonly property int bottomDepth: Style.space(8)
  readonly property int hairlineHeight: Math.max(2, Style.space(2))

  readonly property real auraTargetOpacity: {
    if (!glowActive) {
      return 0.10
    }
    if (isListeningGlow) {
      return 0.09 + Math.min(0.09, Math.max(0.0, audioLevel) * 0.14)
    }
    return 0.10
  }

  Ui.OverlayWindow {
    id: overlay
    shown: root.glowActive || glowRoot.opacity > 0.005
    shownLayer: WlrLayer.Overlay
    shownKeyboardFocus: WlrKeyboardFocus.None
    WlrLayershell.namespace: "orca-presence-glow"
    // Visual-only surface: empty input region so clicks pass straight through.
    mask: Region {}

    Item {
      id: glowRoot
      anchors.fill: parent
      opacity: root.visualShown ? 1.0 : 0.0

      Behavior on opacity {
        enabled: !Style.reduceMotion
        NumberAnimation {
          duration: Style.duration(180)
          easing.type: Easing.OutCubic
        }
      }

      // Normal motion: whisper-soft top-weighted screen perimeter aura.
      // Four mitered trapezoid ShapePaths meet seamlessly at the corners
      // with zero overlap and zero double-blending.
      Shape {
        id: perimeterAura
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        visible: !Style.reduceMotion
          && width >= root.sideDepth * 2
          && height >= root.topDepth + root.bottomDepth
        opacity: root.auraTargetOpacity

        Behavior on opacity {
          enabled: !Style.reduceMotion && overlay.shown
          NumberAnimation {
            duration: Style.duration(90)
            easing.type: Easing.OutCubic
          }
        }

        // Top edge (14 px) — primary visual weight
        ShapePath {
          strokeWidth: 0
          strokeColor: "transparent"
          fillGradient: LinearGradient {
            x1: 0
            y1: 0
            x2: 0
            y2: root.topDepth
            GradientStop { position: 0.0; color: root.accentColor }
            GradientStop { position: 0.38; color: root.accentMid }
            GradientStop { position: 1.0; color: root.accentClear }
          }
          startX: 0
          startY: 0
          PathLine { x: perimeterAura.width; y: 0 }
          PathLine { x: perimeterAura.width - root.sideDepth; y: root.topDepth }
          PathLine { x: root.sideDepth; y: root.topDepth }
          PathLine { x: 0; y: 0 }
        }

        // Left edge (10 px)
        ShapePath {
          strokeWidth: 0
          strokeColor: "transparent"
          fillGradient: LinearGradient {
            x1: 0
            y1: 0
            x2: root.sideDepth
            y2: 0
            GradientStop { position: 0.0; color: root.accentColor }
            GradientStop { position: 0.38; color: root.accentMid }
            GradientStop { position: 1.0; color: root.accentClear }
          }
          startX: 0
          startY: 0
          PathLine { x: root.sideDepth; y: root.topDepth }
          PathLine { x: root.sideDepth; y: perimeterAura.height - root.bottomDepth }
          PathLine { x: 0; y: perimeterAura.height }
          PathLine { x: 0; y: 0 }
        }

        // Right edge (10 px)
        ShapePath {
          strokeWidth: 0
          strokeColor: "transparent"
          fillGradient: LinearGradient {
            x1: perimeterAura.width
            y1: 0
            x2: perimeterAura.width - root.sideDepth
            y2: 0
            GradientStop { position: 0.0; color: root.accentColor }
            GradientStop { position: 0.38; color: root.accentMid }
            GradientStop { position: 1.0; color: root.accentClear }
          }
          startX: perimeterAura.width
          startY: 0
          PathLine { x: perimeterAura.width; y: perimeterAura.height }
          PathLine { x: perimeterAura.width - root.sideDepth; y: perimeterAura.height - root.bottomDepth }
          PathLine { x: perimeterAura.width - root.sideDepth; y: root.topDepth }
          PathLine { x: perimeterAura.width; y: 0 }
        }

        // Bottom edge (8 px) — lightest visual weight
        ShapePath {
          strokeWidth: 0
          strokeColor: "transparent"
          fillGradient: LinearGradient {
            x1: 0
            y1: perimeterAura.height
            x2: 0
            y2: perimeterAura.height - root.bottomDepth
            GradientStop { position: 0.0; color: root.accentColor }
            GradientStop { position: 0.38; color: root.accentMid }
            GradientStop { position: 1.0; color: root.accentClear }
          }
          startX: 0
          startY: perimeterAura.height
          PathLine { x: root.sideDepth; y: perimeterAura.height - root.bottomDepth }
          PathLine { x: perimeterAura.width - root.sideDepth; y: perimeterAura.height - root.bottomDepth }
          PathLine { x: perimeterAura.width; y: perimeterAura.height }
          PathLine { x: 0; y: perimeterAura.height }
        }
      }

      // Reduced-motion fallback: crisp static 2 px top accent hairline, zero animation.
      Rectangle {
        id: reduceMotionHairline
        visible: Style.reduceMotion
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        height: root.hairlineHeight
        color: root.accentColor
        opacity: 0.35
      }
    }
  }
}
