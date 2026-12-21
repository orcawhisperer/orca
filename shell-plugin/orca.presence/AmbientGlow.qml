import QtQuick
import QtQuick.Shapes
import qs.Commons
import qs.Commons as Commons

// Draw inside the voice overlay. A second fullscreen layer would duplicate
// buffers on high-DPI monitors and could land on a different output.
Item {
  id: root

  required property var store
  required property bool revealed
  property bool previewing: false
  readonly property bool expanded: !!store && (store.edgeGlowActive || (previewing && store.glowMode === "edge"))
  readonly property bool glowActive: revealed && !!store
    && (expanded || (store.glowMode === "pill" && (store.pillGlowActive || previewing)))
  readonly property bool waiting: glowActive && store.awaitingFollowup
  readonly property bool isListeningGlow: glowActive && store.state === "listening" && !waiting
  readonly property bool working: glowActive && (previewing || store.browserActive || store.state === "thinking"
    || store.state === "transcribing" || store.state === "tool_running")
  readonly property bool animated: glowActive && !Style.reduceMotion && !waiting
    && (working || isListeningGlow || store.state === "speaking")
  readonly property real audioLevel: isListeningGlow && !Style.reduceMotion
    ? Math.sqrt(Math.max(0, Math.min(1, store.audioLevel))) : 0
  readonly property color accent: store && store.state === "error" ? Commons.Color.urgent : Commons.Color.accent
  readonly property color shimmer: Qt.tint(accent, Util.alpha(Commons.Color.foreground, 0.52))
  readonly property color adjacent: Qt.hsla(
    (Math.max(0, accent.hslHue) + (working ? 0.078 : 0.928)) % 1,
    accent.hslSaturation, accent.hslLightness, 1
  )
  property real progress: 0.5
  readonly property real phase: animated ? progress : 0.5
  property real energy: audioLevel

  implicitHeight: Style.space(94)
  opacity: glowActive ? 1 : 0
  visible: opacity > 0.001
  clip: true

  Behavior on opacity {
    enabled: !Style.reduceMotion
    NumberAnimation { duration: Style.duration(160); easing.type: Easing.OutCubic }
  }
  Behavior on energy {
    enabled: root.animated
    NumberAnimation { duration: Style.duration(100); easing.type: Easing.OutCubic }
  }
  SequentialAnimation on progress {
    running: root.animated
    loops: Animation.Infinite
    NumberAnimation { from: 0; to: 1; duration: Style.duration(root.working ? 1050 : 2000); easing.type: Easing.InOutSine }
    NumberAnimation { from: 1; to: 0; duration: Style.duration(root.working ? 1050 : 2000); easing.type: Easing.InOutSine }
  }

  // Transform static gradient geometry. No animated blur, shader rebuild or
  // per-frame canvas upload. Adjacent tints come from the system accent.
  component Bloom: Shape {
    id: bloom
    required property color tint
    required property real spread
    required property real depth
    width: 128
    height: 64
    anchors.bottom: parent.bottom
    transform: Scale {
      origin.x: 64
      origin.y: 64
      xScale: bloom.spread / 128
      yScale: bloom.depth / 64
    }
    ShapePath {
      strokeWidth: 0
      strokeColor: "transparent"
      fillGradient: RadialGradient {
        centerX: 64; centerY: 64; centerRadius: 64
        focalX: 64; focalY: 64
        GradientStop { position: 0; color: bloom.tint }
        GradientStop { position: 0.42; color: Util.alpha(bloom.tint, 0.55) }
        GradientStop { position: 1; color: Util.alpha(bloom.tint, 0) }
      }
      startX: 0; startY: 0
      PathLine { x: 128; y: 0 }
      PathLine { x: 128; y: 64 }
      PathLine { x: 0; y: 64 }
      PathLine { x: 0; y: 0 }
    }
  }

  Bloom {
    tint: root.accent
    spread: root.width * 0.74
    depth: root.height * (0.63 + root.phase * 0.16 + root.energy * 0.21)
    opacity: 0.63 + root.energy * 0.21
    x: root.width * (0.37 + root.phase * 0.11) - width / 2
  }
  Bloom {
    tint: root.adjacent
    spread: root.width * 0.73
    depth: root.height * (0.79 - root.phase * 0.16 + root.energy * 0.21)
    opacity: 0.65 + root.energy * 0.19
    x: root.width * (0.53 + root.phase * 0.1) - width / 2
  }

  Rectangle {
    anchors.bottom: parent.bottom
    width: parent.width
    height: Math.max(3, Style.space(4))
    gradient: Gradient {
      orientation: Gradient.Horizontal
      GradientStop { position: 0; color: Util.alpha(root.accent, 0) }
      GradientStop { position: 0.24; color: root.accent }
      GradientStop { position: 0.51; color: root.shimmer }
      GradientStop { position: 0.76; color: root.adjacent }
      GradientStop { position: 1; color: Util.alpha(root.adjacent, 0) }
    }
    Rectangle {
      visible: root.animated && root.working
      x: (parent.width - width) * root.phase
      height: parent.height
      width: parent.width * 0.28
      gradient: Gradient {
        orientation: Gradient.Horizontal
        GradientStop { position: 0; color: Util.alpha(Commons.Color.foreground, 0) }
        GradientStop { position: 0.5; color: Commons.Color.foreground }
        GradientStop { position: 1; color: Util.alpha(Commons.Color.foreground, 0) }
      }
    }
  }
}
