import QtQuick
import qs.Commons
import qs.Commons as Commons

// Smooth voice-reactive 5-bar waveform.
// Responds to real-time RMS audio level (0..1) with a gentle organic floor
// when quiet, and renders statically when `omarchy toggle animations` disables
// shell motion (`Style.reduceMotion`).
Row {
  id: root

  property real level: 0.0
  property bool active: false
  property bool speaking: false
  property int barCount: 5
  property real barWidth: Style.space(3)
  property real maxBarHeight: Style.space(18)
  property real minBarHeight: Style.space(4)
  property color barColor: Commons.Color.accent

  property real phase: 0.0

  spacing: Style.space(3)
  height: maxBarHeight

  readonly property var shapeWeights: [0.55, 0.84, 1.0, 0.84, 0.55]

  function barHeightFor(index) {
    var clampedLevel = Math.max(0.0, Math.min(1.0, Number(root.level) || 0.0))
    var weight = index < shapeWeights.length ? shapeWeights[index] : 0.7

    if (!root.active) {
      return root.minBarHeight
    }

    if (Style.reduceMotion) {
      var staticEnergy = Math.max(0.32, Math.sqrt(clampedLevel))
      return Math.round(root.minBarHeight + (root.maxBarHeight - root.minBarHeight) * staticEnergy * weight)
    }

    // Blend live RMS level with a subtle traveling wave so quiet moments still
    // read as alive without overriding real voice peaks.
    var waveOffset = root.speaking ? (index * 0.95) : (index * 1.15)
    var wave = 0.5 + 0.5 * Math.sin(root.phase + waveOffset)
    var boostedLevel = Math.min(1.0, Math.pow(clampedLevel, 0.65) * 1.15)
    var baseFloor = root.speaking ? 0.24 : 0.18
    var amplitude = Math.max(baseFloor + 0.24 * wave, boostedLevel * (0.68 + 0.32 * wave))
    var h = root.minBarHeight + (root.maxBarHeight - root.minBarHeight) * Math.min(1.0, amplitude * weight)
    return Math.round(h)
  }

  Timer {
    id: waveTimer
    interval: 75
    repeat: true
    running: root.active && root.visible && !Style.reduceMotion
    onTriggered: root.phase = (root.phase + 0.42) % (Math.PI * 2)
  }

  Repeater {
    model: root.barCount

    Rectangle {
      required property int index

      width: root.barWidth
      height: root.barHeightFor(index)
      radius: width / 2
      color: root.barColor
      anchors.verticalCenter: parent.verticalCenter

      Behavior on height {
        NumberAnimation {
          duration: Style.duration(85)
          easing.type: Easing.OutCubic
        }
      }
    }
  }
}
