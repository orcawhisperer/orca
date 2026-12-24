import QtQuick
import QtQuick.Effects
import Quickshell
import Quickshell.Wayland
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui
import "Model.js" as Model

// Bottom voice card and light share one focused output and one window.
// Only the live cancel control receives pointer events. Keyboard focus stays
// with the user's application unless the separate approval surface opens.
Item {
  id: root

  required property var store
  required property var strings
  property var shell: null

  // Keep a coherent snapshot for the whole fade. Derived StateStore bindings
  // may still be refreshing when the snapshot change signal fires.
  property var display: Model.defaultState()
  readonly property bool previewing: previewTimer.running
  readonly property bool pillActive: !!store && (store.pillVisible || previewing) && !store.activeOverlay
  readonly property bool visualShown: pillActive && overlay.backingWindowVisible && overlay.width > 1
  readonly property int glowWidth: glow.visible && visualShown ? Math.round(glow.width) : 0
  readonly property int glowHeight: glow.visible && visualShown ? Math.round(glow.height) : 0
  readonly property bool pillGlowEnabled: !!store && store.glowMode !== "off"
  readonly property bool pillGlowActive: pillGlowEnabled && (store.pillGlowActive || previewing) && visualShown
  readonly property real pillGlowTargetOpacity: !pillGlowActive ? 0.0
    : ((isListeningVisual || isSpeaking) ? 0.15 + Math.min(0.15, store.audioLevel * 0.22) : 0.11)
  readonly property bool isAwaitingFollowup: display.awaiting_followup
    && (display.state === "listening" || display.state === "idle")
  readonly property bool isListeningVisual: display.state === "listening" || isAwaitingFollowup
  readonly property bool isProcessing: Model.isProcessingState(display.state)
  readonly property bool isSpeaking: display.state === "speaking"
  readonly property bool isDone: display.state === "done"
  readonly property bool isJobDone: display.state === "job_done"
  readonly property bool isError: display.state === "error"
    || (isJobDone && !!display.job_announcement && display.job_announcement.status === "failed")
  readonly property bool isBrowserActivity: Model.isBrowserActive(display)
  readonly property bool browserForeground: isBrowserActivity && (isProcessing || display.state === "idle") && !isAwaitingFollowup
  readonly property bool canCancel: !display.preview && (Model.isBusyState(display.state) || isAwaitingFollowup || browserForeground)
  readonly property bool canInterrupt: display.trigger_mode !== "cli" && display.conversation_mode && display.duplex_barge_in_armed
    && display.live_mic_open

  function syncDisplaySnapshot() {
    if (!store) return
    var next = store.snapshot
    var visible = Model.pillVisible(next)
    if (visible) display = next
    if (visible || next.active_overlay || next.active_glance || next.glow_mode === "off") previewTimer.stop()
  }

  // A preview exercises this exact layer without touching the daemon, state
  // file, microphone, or cancel command. Incoming work takes priority.
  function preview() {
    if (!store || store.pillVisible || store.activeOverlay || store.activeGlance) return "busy"
    if (store.glowMode === "off") return "off"
    var sample = Model.defaultState()
    sample.state = "thinking"
    sample.preview = true
    display = sample
    previewTimer.restart()
    return store.glowMode
  }

  Timer { id: previewTimer; interval: 3000 }

  property double captureClock: Date.now()
  readonly property int captureSeconds: Model.manualCaptureSeconds(display, captureClock)
  Timer {
    interval: 250
    repeat: true
    triggeredOnStart: true
    running: root.visualShown && root.captureSeconds >= 0
    onTriggered: root.captureClock = Date.now()
  }

  Connections {
    target: root.store
    function onSnapshotChanged() { root.syncDisplaySnapshot() }
  }
  Component.onCompleted: syncDisplaySnapshot()

  readonly property var barRef: shell && shell.bar ? shell.bar : null
  readonly property string barPosition: barRef ? String(barRef.position || "top") : "top"
  readonly property string activeScreenName: overlay.visible && overlay.screen ? String(overlay.screen.name || "") : ""
  readonly property int barThickness: {
    if (!barRef || barRef.barHidden === true) return 0
    var size = Number(typeof barRef.barSizeFor === "function" ? barRef.barSizeFor(activeScreenName) : barRef.barSize)
    return isFinite(size) && size > 0 ? Math.round(size) : Style.bar.sizeHorizontal
  }
  readonly property int bottomInset: barPosition === "bottom" ? barThickness : 0
  readonly property int sideInset: barPosition === "left" || barPosition === "right" ? barThickness : 0
  readonly property string fontFamily: Style.font.menuFamily
  readonly property color accentTint: isError ? Commons.Color.urgent : Commons.Color.accent
  readonly property color textPrimary: Commons.Color.popups.text
  readonly property color textMuted: Util.alpha(textPrimary, 0.82)

  readonly property string primaryTitle: {
    if (display.preview) return strings.t("pill.preview")
    if (isJobDone) return strings.t(isError ? "pill.jobFailed" : "pill.jobDone")
    if (isAwaitingFollowup) return strings.t("pill.awaitingFollowup")
    if (captureSeconds > 0 && captureSeconds <= 10)
      return strings.t("pill.remaining").arg(captureSeconds)
    if (isSpeaking && canInterrupt) return strings.t("pill.interruptible")
    if (isSpeaking && display.live_mic_open) return strings.t("pill.micOpen")
    if (browserForeground) return strings.t(Model.voiceBrowserKey(display.browser_activity))
    if (isProcessing && display.tool_name) return strings.t(Model.voiceActionKey(display.tool_name))
    if (isDone && display.reply && display.reply.length <= 48) return display.reply
    return strings.t(Model.stateLabelKey(display.state))
  }
  readonly property string secondaryText: {
    if (isAwaitingFollowup) return strings.t("pill.followup")
    if (isListeningVisual) {
      if (display.transcript) return Model.voiceCaption(display.transcript)
      if (display.reply) return Model.voiceCaption(display.reply)
      if (display.live_mic_open) return strings.t("pill.followup")
      if (display.trigger_mode === "toggle") return strings.t("pill.toggle")
      if (display.trigger_mode === "ptt") return strings.t("pill.hold")
      return ""
    }
    if (isProcessing || browserForeground) return Model.voiceCaption(display.transcript)
    if (isJobDone) {
      var job = display.job_announcement
      return (job && (job.title || job.message)) || display.reply
    }
    if (isError) return display.error_message
    if (isSpeaking) return Model.voiceCaption(display.reply)
    if (isDone && display.reply !== primaryTitle) return display.reply
    return ""
  }
  readonly property string localityLabel: {
    if (!isSpeaking && !isDone) return ""
    if (display.locality === "local") return strings.t("badge.localT0")
    if (display.locality === "cloud") return strings.t("badge.cloud")
    return ""
  }

  TextMetrics {
    id: titleMetrics
    text: root.primaryTitle
    font.family: root.fontFamily
    font.pixelSize: Style.font.title
    font.weight: Font.DemiBold
  }
  TextMetrics {
    id: secondaryMetrics
    text: root.secondaryText
    font.family: root.fontFamily
    font.pixelSize: Style.font.subtitle
  }

  // Request a shallow bottom strip on the compositor's focused output.
  // No fullscreen allocation or mixed-DPI fullscreen reveal gate.
  PanelWindow {
    id: overlay
    readonly property bool shown: root.pillActive || pillCard.opacity > 0.005 || glow.opacity > 0.005
    visible: shown && !remapping && Quickshell.screens.length > 0
    anchors { left: true; right: true; bottom: true }
    // Avoid reallocating the Wayland swapchain on every frame of a caption
    // width animation. Reserve three lines and grow for larger theme fonts.
    implicitHeight: Math.ceil(root.bottomInset + Math.max(Style.space(192), glow.height,
      pillCard.height + Style.gapsOut + Style.space(65)))
    color: "transparent"
    exclusionMode: ExclusionMode.Ignore
    WlrLayershell.layer: WlrLayer.Overlay
    WlrLayershell.keyboardFocus: WlrKeyboardFocus.None
    WlrLayershell.namespace: "orca-presence-pill"
    mask: Region { item: cancelButton.enabled ? cancelButton : null }

    property bool remapping: false
    property bool remapped: false
    onShownChanged: if (!shown) remapped = false
    onClosed: {
      if (!shown || remapped) return
      remapped = true
      remapping = true
      Qt.callLater(function() { overlay.remapping = false })
    }

    AmbientGlow {
      id: glow
      store: root.store
      revealed: root.visualShown
      previewing: root.previewing
      width: expanded ? parent.width : Math.min(Style.space(1060), parent.width)
      anchors.horizontalCenter: parent.horizontalCenter
      anchors.bottom: parent.bottom
      anchors.bottomMargin: root.bottomInset
    }

    // Hidden rounded backdrop matching pillCard's exact bounds and corner radius,
    // blurred outward by pillHalo without shifting pillCard's layout.
    Rectangle {
      id: pillHaloBackdrop
      anchors.fill: pillCard
      radius: pillCard.radius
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
      source: overlay.shown ? pillHaloBackdrop : null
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
      radius: pillCard.radius + rimWidth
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
      readonly property int gap: Style.space(11)
      readonly property int maxPillWidth: Math.max(1, Math.min(Style.space(476),
        overlay.width - 2 * (Style.space(12) + root.sideInset)))
      readonly property int controlWidth: root.canCancel ? cancelButton.width + gap : 0
      readonly property int frameWidth: padX * 2 + indicatorSlot.width + gap + controlWidth + borderLeft + borderRight
      readonly property int naturalWidth: Math.ceil(Math.max(
        titleMetrics.advanceWidth + locality.width + Style.space(12),
        secondaryMetrics.advanceWidth + Style.space(4),
        root.secondaryText && (root.isSpeaking || root.isListeningVisual) ? Style.space(240) : 0
      ))
      width: Math.min(maxPillWidth, frameWidth + naturalWidth)
      height: Math.ceil(Math.max(bodyColumn.implicitHeight, indicatorSlot.height) + padY * 2 + borderTop + borderBottom)
      anchors.horizontalCenter: parent.horizontalCenter
      anchors.bottom: parent.bottom
      anchors.bottomMargin: root.bottomInset + Style.gapsOut + Style.space(25)
      color: Util.alpha(Commons.Color.popups.background, 0.97)
      radius: Math.min(height / 2, Style.space(21))
      antialiasing: true
      borderSpec: Border.flat(Util.alpha(root.accentTint, root.isError ? 0.9 : (root.isListeningVisual ? 0.52 : 0.32)), Math.max(1, Style.space(1)))
      opacity: root.visualShown ? 1 : 0
      scale: root.visualShown ? 1.0 : 0.97
      transformOrigin: Item.Bottom
      Accessible.role: Accessible.StaticText
      Accessible.name: root.primaryTitle + (root.secondaryText ? " " + root.secondaryText : "")

      Behavior on width {
        enabled: root.visualShown && !Style.reduceMotion
        NumberAnimation { duration: Style.duration(140); easing.type: Easing.OutCubic }
      }
      Behavior on opacity {
        enabled: !Style.reduceMotion
        NumberAnimation { duration: Style.duration(120); easing.type: Easing.OutCubic }
      }
      Behavior on scale {
        enabled: !Style.reduceMotion
        NumberAnimation { duration: Style.duration(150); easing.type: Easing.Bezier; easing.bezierCurve: Style.easeOut }
      }

      Item {
        id: indicatorSlot
        width: Style.space(35)
        height: width
        anchors.left: parent.left
        anchors.leftMargin: pillCard.borderLeft + pillCard.padX
        anchors.verticalCenter: parent.verticalCenter
        Rectangle {
          anchors.fill: parent
          radius: width / 2
          color: Util.alpha(root.accentTint, root.isListeningVisual ? 0.17 : 0.1)
        }
        Waveform {
          anchors.centerIn: parent
          visible: root.isListeningVisual || root.isSpeaking
          active: root.visualShown && visible && !root.isAwaitingFollowup
          speaking: root.isSpeaking
          level: root.store ? root.store.audioLevel : 0
          barColor: root.accentTint
          barWidth: Style.space(3)
          spacing: Style.space(2)
          maxBarHeight: Style.space(21)
        }
        PlainText {
          id: indicatorGlyph
          visible: !root.isListeningVisual && !root.isSpeaking
          anchors.centerIn: parent
          text: root.isError ? "󰀪" : (root.isDone || root.isJobDone) ? "󰄬"
            : root.browserForeground ? "󰖟" : root.isProcessing ? "󰑐" : "󰜺"
          color: root.accentTint
          font.family: Style.font.family
          font.pixelSize: Style.font.icon
          RotationAnimation on rotation {
            from: 0
            to: 360
            duration: Style.duration(1150)
            loops: Animation.Infinite
            running: root.visualShown && root.isProcessing && !root.browserForeground && !Style.reduceMotion
            onRunningChanged: if (!running) indicatorGlyph.rotation = 0
          }
        }
      }

      Column {
        id: bodyColumn
        anchors.left: indicatorSlot.right
        anchors.leftMargin: pillCard.gap
        anchors.verticalCenter: parent.verticalCenter
        width: Math.max(1, pillCard.width - pillCard.frameWidth)
        spacing: Style.space(4)

        Item {
          width: parent.width
          implicitHeight: Math.max(title.implicitHeight, locality.implicitHeight)
          PlainText {
            id: title
            anchors.left: parent.left
            anchors.verticalCenter: parent.verticalCenter
            width: Math.max(1, parent.width - (locality.visible ? locality.width + Style.space(8) : 0))
            text: root.primaryTitle
            color: root.isError || root.isListeningVisual ? root.accentTint : root.textPrimary
            font.family: root.fontFamily
            font.pixelSize: Style.font.title
            font.weight: Font.DemiBold
            wrapMode: Text.Wrap
            maximumLineCount: 2
            elide: Text.ElideRight
          }
          PlainText {
            id: locality
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            text: root.localityLabel
            visible: text !== "" && parent.width > implicitWidth + Style.space(120)
            color: root.textMuted
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
          }
        }

        PlainText {
          width: parent.width
          visible: root.secondaryText !== ""
          text: root.secondaryText
          color: root.textMuted
          font.family: root.fontFamily
          font.pixelSize: Style.font.subtitle
          wrapMode: root.isListeningVisual || root.isProcessing ? Text.NoWrap : Text.Wrap
          elide: root.isListeningVisual || root.isProcessing ? Text.ElideLeft : Text.ElideRight
          maximumLineCount: root.isListeningVisual || root.isProcessing ? 1 : 3
        }
      }

      Rectangle {
        id: cancelButton
        width: Math.max(Style.space(44), cancelLabel.implicitWidth + Style.space(18))
        height: Style.space(32)
        radius: Style.space(11)
        anchors.right: parent.right
        anchors.rightMargin: pillCard.padX + pillCard.borderRight
        anchors.verticalCenter: parent.verticalCenter
        visible: root.canCancel
        enabled: root.visualShown && root.canCancel && pillCard.opacity > 0.9
        color: Util.alpha(root.textPrimary, cancelMouse.pressed ? 0.24 : cancelMouse.containsMouse ? 0.16 : 0.06)
        border.width: 1
        border.color: Util.alpha(root.textPrimary, cancelMouse.containsMouse ? 0.38 : 0.14)
        Accessible.role: Accessible.Button
        Accessible.name: root.strings.t("tooltip.cancel")
        Accessible.onPressAction: cancelButton.cancel()

        function cancel() {
          if (enabled) Util.execArgv(["orca-ctl", "cancel"])
        }

        Row {
          id: cancelLabel
          anchors.centerIn: parent
          spacing: Style.space(6)
          Rectangle {
            anchors.verticalCenter: parent.verticalCenter
            width: Style.space(8)
            height: width
            radius: Style.space(2)
            color: cancelMouse.containsMouse ? Commons.Color.urgent : root.textPrimary
          }
          PlainText {
            anchors.verticalCenter: parent.verticalCenter
            text: root.strings.t("pill.escape")
            color: root.textPrimary
            font.family: root.fontFamily
            font.pixelSize: Style.font.bodySmall
            font.weight: Font.Medium
          }
        }

        MouseArea {
          id: cancelMouse
          anchors.fill: parent
          hoverEnabled: true
          cursorShape: Qt.PointingHandCursor
          acceptedButtons: Qt.LeftButton
          onClicked: cancelButton.cancel()
        }
      }
    }
  }
}
