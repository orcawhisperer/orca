import QtQuick
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui
import "Model.js" as Model

Column {
  id: root
  required property var strings
  required property string fontFamily
  required property color foreground
  required property color warning
  // Some terminal themes reserve a dark red for borders. Keep labels legible.
  readonly property color problemText: Qt.tint(foreground, Util.alpha(warning, 0.33))
  required property color muted
  required property int cursor
  required property bool active
  required property bool canSpeak
  signal focusColumn(int col)

  property var rows: []
  property string errorMessage: ""
  readonly property bool showing: rows.length > 0
  spacing: Style.space(8)

  onActiveChanged: {
    rows = []
    errorMessage = ""
  }

  function activate(col) {
    if (!active || runner.busy) return
    errorMessage = ""
    if (col === 0) {
      if (showing) rows = []
      else runner.run(["--json", "doctor", "--live"], "inspect")
    } else if (col === 1 && canSpeak) {
      runner.run(["test-voice"], "voice")
    }
  }

  OrcaCtlRunner {
    id: runner
    timeoutMs: 15500
    onFinished: function(key, code, timedOut) {
      if (!root.active) return
      if (key === "inspect") {
        // A failed probe can still return a usable report.
        root.rows = timedOut ? [] : Model.parseSetupChecks(output)
        if (!root.showing) root.errorMessage = root.strings.t("setup.failed")
      } else if (code !== 0 || timedOut) {
        root.errorMessage = root.strings.t("setup.voiceFail")
      }
    }
  }

  Row {
    width: parent.width
    spacing: Style.space(6)
    Repeater {
      model: 2
      Ui.Button {
        required property int index
        width: (root.width - Style.space(6)) / 2
        bordered: true
        fontFamily: root.fontFamily
        fontSize: Style.font.bodySmall
        horizontalPadding: Style.space(8)
        verticalPadding: Style.space(4)
        foreground: root.foreground
        accent: Commons.Color.accent
        enabled: !runner.busy && (index === 0 || root.canSpeak)
        opacity: enabled ? 1 : 0.6
        hasCursor: root.cursor === index
        selected: index === 0 && root.showing
        text: index === 0
          ? root.strings.t(runner.activeKey === "inspect" ? "setup.checking" : (root.showing ? "setup.hide" : "setup.inspect"))
          : root.strings.t(runner.activeKey === "voice" ? "setup.playing" : "setup.preview")
        tooltipText: index === 1 ? Model.sanitizeForSharedUi(root.strings.t("setup.previewTip"), 140) : ""
        onHovered: function(on) { if (on && root.active) root.focusColumn(index) }
        onClicked: root.activate(index)
      }
    }
  }

  PlainText {
    width: parent.width
    visible: text !== ""
    text: root.errorMessage
    font.family: root.fontFamily
    font.pixelSize: Style.font.bodySmall
    color: root.problemText
    wrapMode: Text.Wrap
  }

  Repeater {
    model: root.rows
    Column {
      id: checkRow
      required property var modelData
      width: root.width
      spacing: Style.space(3)
      Row {
        width: parent.width
        spacing: Style.space(8)

        PlainText {
          width: Math.round(root.width * 0.34)
          text: (checkRow.modelData.warning ? "! " : "") + checkRow.modelData.label
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          font.bold: true
          color: checkRow.modelData.warning ? root.problemText : root.foreground
          wrapMode: Text.Wrap
        }

        PlainText {
          width: Math.floor(root.width * 0.66) - parent.spacing
          text: checkRow.modelData.summary
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          color: checkRow.modelData.warning ? root.problemText : root.muted
          wrapMode: Text.Wrap
        }
      }
      PlainText {
        width: parent.width
        visible: text !== ""
        text: checkRow.modelData.issue
        font.family: root.fontFamily
        font.pixelSize: Style.font.bodySmall
        color: root.foreground
        wrapMode: Text.Wrap
      }
    }
  }
}
