import QtQuick
import QtQuick.Effects
import Quickshell
import Quickshell.Wayland
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui
import "Model.js" as Model

// Always-ready floating Ambient Pill for Orca v0.
// Uses WlrLayer.Overlay + WlrKeyboardFocus.None + empty input mask so it
// NEVER steals keyboard focus or intercepts mouse clicks.
Item {
  id: root

  required property var store
  required property var strings
  property var shell: null

  // Cached display state so the 120ms fade-out back to idle smoothly fades out
  // the last active status instead of flashing blank.
  property string displayState: "idle"
  property string displayTriggerMode: ""
  property string displayTranscript: ""
  property string displayReply: ""
  property string displayLocality: ""
  property string displayToolName: ""
  property string displayErrorMessage: ""
  property var displayTtfaMs: null
  property string displayJobTitle: ""
  property string displayJobStatus: ""
  property string displayJobMessage: ""
  property string displayBrowserActivity: ""
  property bool displayAwaitingFollowup: false
  property bool displayDuplexBargeInArmed: false

  readonly property bool pillActive: !!store && store.pillVisible
  readonly property bool visualShown: pillActive && overlay.contentRevealed
  readonly property bool pillGlowEnabled: !!store && store.glowMode !== "off"
  readonly property bool pillGlowActive: pillGlowEnabled && store.pillGlowActive && visualShown
  readonly property real pillGlowTargetOpacity: {
    if (!pillGlowActive) return 0.0
    if (Style.reduceMotion) return 0.20
    if (isListeningVisual || isSpeaking) {
      var level = store ? store.audioLevel : 0.0
      return 0.20 + Math.min(0.18, Math.max(0.0, level) * 0.24)
    }
    return 0.16
  }
  readonly property bool isAwaitingFollowup: displayAwaitingFollowup && (displayState === "listening" || displayState === "idle")
  readonly property bool isListening: displayState === "listening"
  readonly property bool isListeningVisual: isListening || isAwaitingFollowup
  readonly property bool isProcessing: Model.isProcessingState(displayState)
  readonly property bool isSpeaking: displayState === "speaking"
  readonly property bool isDone: displayState === "done"
  readonly property bool isJobDone: displayState === "job_done"
  readonly property bool isJobFailed: isJobDone && displayJobStatus === "failed"
  readonly property bool isCancelled: displayState === "cancelled"
  readonly property bool isError: displayState === "error" || isJobFailed
  readonly property bool isBrowserActivity: displayBrowserActivity !== ""
  readonly property bool isBrowserOnly: displayState === "idle" && !isAwaitingFollowup && isBrowserActivity

  readonly property var barRef: shell && shell.bar ? shell.bar : null
  readonly property string barPosition: barRef ? String(barRef.position || "top") : "top"
  readonly property bool barHidden: barRef ? barRef.barHidden === true : false
  readonly property string activeScreenName: overlay.targetScreen ? String(overlay.targetScreen.name || "") : ""
  readonly property int barThickness: {
    if (barHidden) return 0
    if (barRef) {
      var sz = Number(typeof barRef.barSizeFor === "function" ? barRef.barSizeFor(activeScreenName) : barRef.barSize)
      if (isFinite(sz) && sz > 0) return Math.round(sz)
    }
    return Style.bar.sizeHorizontal
  }
  readonly property int topOffset: (barPosition === "top" ? barThickness : 0) + Style.gapsOut + Style.space(6)
  readonly property string fontFamily: barRef && barRef.fontFamily ? barRef.fontFamily : Style.font.family

  function syncDisplaySnapshot() {
    if (!store || !store.pillVisible) return
    displayState = store.state
    displayTriggerMode = store.triggerMode
    displayTranscript = store.transcript
    displayReply = store.reply
    displayLocality = store.locality
    displayToolName = store.toolName
    displayErrorMessage = store.errorMessage
    displayTtfaMs = store.ttfaMs
    var ann = store.jobAnnouncement
    displayJobTitle = ann ? ann.title : ""
    displayJobStatus = ann ? ann.status : ""
    displayJobMessage = ann ? ann.message : ""
    displayBrowserActivity = store.browserActivity
    displayAwaitingFollowup = store.awaitingFollowup
    displayDuplexBargeInArmed = store.duplexBargeInArmed
  }

  Connections {
    target: root.store
    function onSnapshotChanged() { root.syncDisplaySnapshot() }
  }

  Component.onCompleted: syncDisplaySnapshot()

  readonly property string listeningHint: {
    if (isAwaitingFollowup) return strings.t("hint.followupListening")
    if (displayTriggerMode === "toggle") return strings.t("hint.toggleListening")
    if (displayTriggerMode === "wake") return strings.t("hint.wakeListening")
    return strings.t("hint.pttListening")
  }

  readonly property string localityLabel: {
    if (displayLocality === "local") return strings.t("badge.localT0")
    if (displayLocality === "cloud") return strings.t("badge.cloud")
    return ""
  }

  readonly property string ttfaLabel: displayTtfaMs !== null && displayTtfaMs !== undefined
    ? strings.t("unit.ms").arg(Commons.I18n.formatNumber(displayTtfaMs))
    : ""

  readonly property string primaryTitle: {
    if (isJobDone) {
      return isJobFailed ? strings.t("pill.jobFailed") : strings.t("pill.jobDone")
    }
    if (isAwaitingFollowup) {
      return displayDuplexBargeInArmed
        ? strings.t("pill.duplexListening")
        : strings.t("pill.awaitingFollowup")
    }
    return strings.t(Model.stateLabelKey(displayState))
  }

  readonly property color accentTint: isError ? Commons.Color.urgent : Commons.Color.accent
  readonly property color textPrimary: Commons.Color.popups.text
  readonly property color textMuted: Util.alpha(Commons.Color.popups.text, 0.72)
  readonly property color textSubtle: Util.alpha(Commons.Color.popups.text, 0.56)

  readonly property string secondaryText: {
    if (isListeningVisual) return listeningHint
    if (isProcessing) return displayTranscript
    if (isJobDone) {
      if (displayJobTitle !== "") return displayJobTitle
      if (displayJobMessage !== "") return displayJobMessage
      return displayReply
    }
    if (isSpeaking || isDone) return displayReply
    if (isError) return displayErrorMessage
    return ""
  }

  readonly property int secondaryPixelSize: isListeningVisual ? Style.font.caption : Style.font.bodySmall
  readonly property string browserActivityLabel: isBrowserActivity
    ? strings.t("browser.activity").arg(displayBrowserActivity)
    : ""

  TextMetrics {
    id: secondaryMetrics
    font.family: root.fontFamily
    font.pixelSize: root.secondaryPixelSize
    text: root.secondaryText
  }

  TextMetrics {
    id: browserActivityMetrics
    font.family: root.fontFamily
    font.pixelSize: root.isBrowserOnly ? Style.font.body : Style.font.caption
    font.bold: root.isBrowserOnly
    text: root.browserActivityLabel
  }

  Ui.OverlayWindow {
    id: overlay
    shown: root.pillActive || pillCard.opacity > 0.005
    shownLayer: WlrLayer.Overlay
    shownKeyboardFocus: WlrKeyboardFocus.None
    WlrLayershell.namespace: "orca-presence-pill"
    // Visual-only surface: empty input region so clicks pass straight through.
    mask: Region {}

    // Hidden rounded backdrop matching pillCard's exact bounds and corner radius,
    // blurred outward by pillHalo without shifting pillCard's layout.
    Rectangle {
      id: pillHaloBackdrop
      anchors.fill: pillCard
      radius: Style.cornerRadius
      color: root.accentTint
      visible: false
      antialiasing: true
    }

    // Subtle sibling halo behind pillCard (normal motion, glowMode !== "off").
    // Unmapped with overlay whenever idle -> 0% idle GPU/CPU.
    MultiEffect {
      id: pillHalo
      z: 0
      anchors.fill: pillHaloBackdrop
      source: (root.pillGlowEnabled && !Style.reduceMotion && overlay.shown) ? pillHaloBackdrop : null
      autoPaddingEnabled: true
      blurEnabled: true
      blurMax: 32
      blur: 0.72
      shadowEnabled: false
      scale: pillCard.scale
      transformOrigin: pillCard.transformOrigin
      opacity: Style.reduceMotion ? 0.0 : root.pillGlowTargetOpacity
      visible: root.pillGlowEnabled
        && !Style.reduceMotion
        && pillCard.width > 0
        && pillCard.height > 0
        && (root.pillGlowActive || opacity > 0.001)

      Behavior on opacity {
        enabled: !Style.reduceMotion
        NumberAnimation {
          duration: Style.duration(90)
          easing.type: Easing.OutCubic
        }
      }
    }

    // Reduced-motion fallback: crisp static subtle rim with zero blur/animation.
    Rectangle {
      id: pillHaloRim
      z: 0
      readonly property int rimWidth: Math.max(2, Style.space(2))
      anchors.fill: pillCard
      anchors.margins: -rimWidth
      radius: Style.cornerRadius > 0 ? Style.cornerRadius + rimWidth : 0
      color: "transparent"
      border.width: rimWidth
      border.color: root.accentTint
      opacity: 0.20
      visible: root.pillGlowActive
        && Style.reduceMotion
        && pillCard.width > 0
        && pillCard.height > 0
    }

    Ui.BorderSurface {
      id: pillCard
      z: 1

      readonly property int padX: Style.space(14)
      readonly property int padY: Style.space(10)
      readonly property int hostWidth: overlay.width > 0 ? overlay.width : (overlay.targetScreen ? overlay.targetScreen.width : 1920)
      readonly property int maxPillWidth: Math.max(Style.space(260), Math.min(Style.space(520), hostWidth - Style.space(40)))
      readonly property int minPillWidth: Style.space(136)
      readonly property int targetWidth: Math.max(
        minPillWidth,
        Math.min(maxPillWidth, Math.ceil(contentRow.implicitWidth + padX * 2 + borderLeft + borderRight))
      )

      width: targetWidth
      height: Math.ceil(contentRow.implicitHeight + padY * 2 + borderTop + borderBottom)
      anchors.horizontalCenter: parent.horizontalCenter
      anchors.top: parent.top
      anchors.topMargin: root.topOffset

      color: Util.alpha(Commons.Color.popups.background, 0.96)
      radius: Style.cornerRadius
      borderSpec: root.isError
        ? Border.localOrSurfaceSpec("popups", "border", Commons.Color.urgent, Commons.Color.popups.border, Math.max(1, Style.space(2)))
        : ((root.isListeningVisual || root.isSpeaking || root.isJobDone || root.isBrowserActivity)
          ? Border.localOrSurfaceSpec("popups", "border", Commons.Color.accent, Commons.Color.popups.border, Math.max(1, Style.space(2)))
          : Border.surfaceSpec("popups", "border", Commons.Color.popups.border, Math.max(1, Style.space(2))))

      opacity: root.visualShown ? 1 : 0
      scale: root.visualShown ? 1.0 : 0.97
      transformOrigin: Item.Top

      Behavior on width {
        enabled: root.visualShown
        NumberAnimation {
          duration: Style.duration(160)
          easing.type: Easing.OutCubic
        }
      }

      Behavior on opacity {
        NumberAnimation {
          duration: Style.duration(root.visualShown ? 180 : 120)
          easing.type: Easing.OutCubic
        }
      }

      Behavior on scale {
        NumberAnimation {
          duration: Style.duration(root.visualShown ? 180 : 120)
          easing.type: Easing.Bezier
          easing.bezierCurve: Style.easeOut
        }
      }

      Row {
        id: contentRow
        anchors.verticalCenter: parent.verticalCenter
        anchors.left: parent.left
        anchors.leftMargin: pillCard.borderLeft + pillCard.padX
        spacing: Style.space(12)

        // Left visual indicator: live waveform / spinner / state glyph
        Item {
          id: indicatorSlot
          width: (root.isListeningVisual || root.isSpeaking) ? waveform.implicitWidth : Style.space(20)
          height: Style.space(20)
          anchors.verticalCenter: parent.verticalCenter

          Waveform {
            id: waveform
            anchors.centerIn: parent
            visible: root.isListeningVisual || root.isSpeaking
            active: root.visualShown && (root.isListeningVisual || root.isSpeaking)
            speaking: root.isSpeaking
            level: root.store ? root.store.audioLevel : 0.0
            barColor: Commons.Color.accent
            maxBarHeight: Style.space(18)
            minBarHeight: Style.space(4)
          }

          PlainText {
            id: spinnerGlyph
            visible: root.isProcessing
            anchors.centerIn: parent
            text: "󰑐"
            color: Commons.Color.accent
            font.family: root.fontFamily
            font.pixelSize: Style.font.icon
            transformOrigin: Item.Center

            RotationAnimation on rotation {
              from: 0
              to: 360
              duration: Style.duration(900)
              loops: Animation.Infinite
              running: root.visualShown && root.isProcessing && !Style.reduceMotion
            }
          }

          PlainText {
            visible: root.isDone || root.isJobDone || root.isCancelled || root.isError
            anchors.centerIn: parent
            text: root.isError ? "󰀪" : ((root.isDone || root.isJobDone) ? "󰄬" : "󰜺")
            color: root.isError ? Commons.Color.urgent : ((root.isDone || root.isJobDone) ? Commons.Color.accent : root.textMuted)
            font.family: root.fontFamily
            font.pixelSize: Style.font.icon
          }

          PlainText {
            id: browserGlyph
            visible: root.isBrowserOnly
            anchors.centerIn: parent
            text: "󰖟"
            color: Commons.Color.accent
            font.family: root.fontFamily
            font.pixelSize: Style.font.icon
            property real pulseOpacity: 1.0
            opacity: Style.reduceMotion ? 1.0 : pulseOpacity

            SequentialAnimation on pulseOpacity {
              running: root.visualShown && root.isBrowserOnly && !Style.reduceMotion
              loops: Animation.Infinite
              onRunningChanged: if (!running) browserGlyph.pulseOpacity = 1.0

              NumberAnimation {
                from: 1.0
                to: 0.52
                duration: Style.duration(700)
                easing.type: Easing.InOutSine
              }
              NumberAnimation {
                from: 0.52
                to: 1.0
                duration: Style.duration(700)
                easing.type: Easing.InOutSine
              }
            }
          }
        }

        // Right text & badges column
        Column {
          id: bodyColumn
          anchors.verticalCenter: parent.verticalCenter
          spacing: Style.space(3)
          readonly property int maxBodyWidth: Math.max(
            Style.space(140),
            pillCard.maxPillWidth - (pillCard.padX * 2 + pillCard.borderLeft + pillCard.borderRight + indicatorSlot.width + contentRow.spacing)
          )
          readonly property int measuredHeaderWidth: root.isBrowserOnly ? 0 : Math.ceil(headerRow.implicitWidth)
          readonly property int measuredSecondaryWidth: (!root.isBrowserOnly && root.secondaryText !== "")
            ? Math.min(Math.ceil(secondaryMetrics.advanceWidth) + Style.space(4), maxBodyWidth)
            : 0
          readonly property int measuredBrowserWidth: root.browserActivityLabel !== ""
            ? Math.min(Math.ceil(browserActivityMetrics.advanceWidth) + Style.space(4), maxBodyWidth)
            : 0
          width: Math.min(maxBodyWidth, Math.max(measuredHeaderWidth, measuredSecondaryWidth, measuredBrowserWidth))

          // Primary row: state title + contextual badges / hints
          Row {
            id: headerRow
            visible: !root.isBrowserOnly
            spacing: Style.space(8)

            PlainText {
              text: root.primaryTitle
              color: root.isError ? Commons.Color.urgent : root.textPrimary
              font.family: root.fontFamily
              font.pixelSize: Style.font.body
              font.bold: true
              anchors.verticalCenter: parent.verticalCenter
            }

            // Active tool pill (during tool_running / thinking)
            Rectangle {
              visible: root.displayToolName !== "" && (root.isProcessing || root.isSpeaking)
              radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
              color: Util.alpha(Commons.Color.accent, 0.16)
              border.width: 1
              border.color: Util.alpha(Commons.Color.accent, 0.45)
              implicitWidth: toolPillLabel.implicitWidth + Style.space(10)
              implicitHeight: toolPillLabel.implicitHeight + Style.space(4)
              anchors.verticalCenter: parent.verticalCenter

              PlainText {
                id: toolPillLabel
                anchors.centerIn: parent
                text: root.displayToolName
                color: Commons.Color.accent
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                font.bold: true
              }
            }

            // Locality badge: Local T0 vs Cloud (during speaking / done)
            Rectangle {
              visible: root.localityLabel !== "" && (root.isSpeaking || root.isDone)
              radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
              color: root.displayLocality === "local"
                ? Util.alpha(Commons.Color.accent, 0.18)
                : Util.alpha(root.textPrimary, 0.10)
              border.width: 1
              border.color: root.displayLocality === "local"
                ? Util.alpha(Commons.Color.accent, 0.50)
                : Util.alpha(root.textPrimary, 0.24)
              implicitWidth: localityPillText.implicitWidth + Style.space(10)
              implicitHeight: localityPillText.implicitHeight + Style.space(4)
              anchors.verticalCenter: parent.verticalCenter

              PlainText {
                id: localityPillText
                anchors.centerIn: parent
                text: root.localityLabel
                color: root.displayLocality === "local" ? Commons.Color.accent : root.textPrimary
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                font.bold: true
              }
            }

            // TTFA latency badge (during speaking / done)
            Rectangle {
              visible: root.ttfaLabel !== "" && (root.isSpeaking || root.isDone)
              radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
              color: Util.alpha(root.textPrimary, 0.08)
              implicitWidth: ttfaPillText.implicitWidth + Style.space(8)
              implicitHeight: ttfaPillText.implicitHeight + Style.space(4)
              anchors.verticalCenter: parent.verticalCenter

              PlainText {
                id: ttfaPillText
                anchors.centerIn: parent
                text: root.ttfaLabel
                color: root.textMuted
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
              }
            }

            // Subtle cancel hint during speaking
            PlainText {
              visible: root.isSpeaking
              text: root.strings.t("hint.escCancel")
              color: root.textSubtle
              font.family: root.fontFamily
              font.pixelSize: Style.font.caption
              anchors.verticalCenter: parent.verticalCenter
            }
          }

          // Live browser control activity indicator ("Browser · <activity>")
          PlainText {
            id: browserActivityLine
            visible: root.browserActivityLabel !== ""
            text: root.browserActivityLabel
            color: root.isBrowserOnly ? root.textPrimary : Commons.Color.accent
            font.family: root.fontFamily
            font.pixelSize: root.isBrowserOnly ? Style.font.body : Style.font.caption
            font.bold: root.isBrowserOnly
            width: bodyColumn.width
            elide: Text.ElideRight
            maximumLineCount: 1
          }

          // Secondary line: listening hint
          PlainText {
            visible: root.isListeningVisual
            text: root.listeningHint
            color: root.textSubtle
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
            width: bodyColumn.width
            elide: Text.ElideRight
            maximumLineCount: 1
          }

          // Secondary line: transcript preview during processing
          PlainText {
            visible: root.isProcessing && root.displayTranscript !== ""
            text: root.displayTranscript
            color: root.textMuted
            font.family: root.fontFamily
            font.pixelSize: Style.font.bodySmall
            width: bodyColumn.width
            elide: Text.ElideRight
            maximumLineCount: 1
          }

          // Secondary line: completed/failed background job short title
          PlainText {
            visible: root.isJobDone && root.secondaryText !== ""
            text: root.secondaryText
            color: root.isJobFailed ? Util.alpha(Commons.Color.urgent, 0.92) : root.textMuted
            font.family: root.fontFamily
            font.pixelSize: Style.font.bodySmall
            width: bodyColumn.width
            wrapMode: Text.WordWrap
            elide: Text.ElideRight
            maximumLineCount: 2
          }

          // Secondary line: spoken reply snippet during speaking / done
          PlainText {
            visible: (root.isSpeaking || root.isDone) && root.displayReply !== ""
            text: root.displayReply
            color: root.textMuted
            font.family: root.fontFamily
            font.pixelSize: Style.font.bodySmall
            width: bodyColumn.width
            wrapMode: Text.WordWrap
            elide: Text.ElideRight
            maximumLineCount: 2
          }

          // Secondary line: error details
          PlainText {
            visible: root.isError && !root.isJobDone && root.displayErrorMessage !== ""
            text: root.displayErrorMessage
            color: Util.alpha(Commons.Color.urgent, 0.92)
            font.family: root.fontFamily
            font.pixelSize: Style.font.bodySmall
            width: bodyColumn.width
            wrapMode: Text.WordWrap
            elide: Text.ElideRight
            maximumLineCount: 2
          }
        }
      }
    }
  }
}
