import QtQuick
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui
import "Model.js" as Model

// System tab for the Orca Drawer: live 3-way Runtime Mode selector (Local | Hybrid | Cloud),
// Voice & Presence card (engine summary, browser bridge dot, Wake & Conversation toggles,
// AEC badge), live keyboard-navigable Brain Switcher, 3-way Presence Glow selector, Local
// File Index status + Details card trigger, and Usage & Telemetry KPI tiles + Usage card trigger.
Item {
  id: root

  required property var store
  required property var strings
  required property color foregroundColor
  required property color urgentColor
  required property color dimColor
  required property string fontFamily

  property bool panelOpen: false
  property bool tabActive: false
  property bool cursorActive: false
  property int cursorRow: -1
  property int cursorCol: 0

  signal cursorFocused(int row, int col)
  signal cardRequestStarted()
  signal cardRequestFinished(bool ok)

  readonly property bool wakeEnabled: store ? store.wakeEnabled : false
  readonly property bool wakeAvailable: store ? store.wakeAvailable : false
  readonly property bool browserConnected: store ? store.browserConnected : false
  readonly property string browserActivity: store ? store.browserActivity : ""
  readonly property bool isBrowserActive: store ? store.browserActive : false
  readonly property bool conversationMode: store ? store.conversationMode : false
  readonly property bool duplexBargeInArmed: store ? store.duplexBargeInArmed : false

  readonly property string brainProvider: store ? store.brainProvider : ""
  readonly property string brainModel: store ? store.brainModel : ""
  readonly property string brainLabel: store ? store.brainLabel : ""
  readonly property var brainOptions: store ? Model.asList(store.brainOptions) : []
  readonly property bool hasBrainOptions: brainOptions.length > 0
  readonly property bool hasAvailableBrainOption: {
    for (var i = 0; i < brainOptions.length; i++) {
      if (brainOptions[i] && brainOptions[i].available === true) return true
    }
    return false
  }
  readonly property bool hasUnavailableBrainOption: {
    for (var i = 0; i < brainOptions.length; i++) {
      if (brainOptions[i] && brainOptions[i].available !== true) return true
    }
    return false
  }
  readonly property bool hasBrainSwitcher: hasBrainOptions || brainModel !== ""
  readonly property string activeBrainDisplayLabel: Model.brainDisplayLabel({
    brain_label: brainLabel,
    brain_model: brainModel
  })
  readonly property string glowMode: store ? store.glowMode : "pill"
  readonly property string runtimeMode: store ? store.runtimeMode : "hybrid"
  readonly property string runtimeModeLabel: store ? store.runtimeModeLabel : ""
  readonly property bool localAvailable: store ? store.localAvailable : false
  readonly property bool cloudLiveAvailable: store ? store.cloudLiveAvailable : false
  readonly property string activeRuntimeModeDisplayLabel: Model.runtimeModeDisplayLabel({
    runtime_mode: runtimeMode,
    runtime_mode_label: runtimeModeLabel
  })
  readonly property bool switchingRuntimeMode: runtimeModeRunner.busy
  readonly property string runtimeModeErrorText: runtimeModeRunner.errorText

  readonly property var fileIndexSummary: store ? store.fileIndexSummary : null
  readonly property bool hasFileIndexSummary: fileIndexSummary !== null
  readonly property bool isFileIndexScanning: !!fileIndexSummary && fileIndexSummary.state === "scanning"
  readonly property bool isFileIndexReady: !!fileIndexSummary && fileIndexSummary.state === "ready"

  readonly property var usageSummary: store ? store.usageSummary : Model.defaultUsageSummary()
  readonly property bool hasUsageSummary: !!store && (
    store.stateLoaded
    || (!!usageSummary && (usageSummary.today_turns > 0 || usageSummary.today_tokens > 0 || usageSummary.active_timers > 0))
  )
  readonly property int activeTimersCount: usageSummary ? usageSummary.active_timers : 0

  readonly property bool requestingUsageCard: usageCardRunner.busy
  readonly property bool requestingFileIndexCard: fileIndexCardRunner.busy
  readonly property bool cardRequestBusy: usageCardRunner.busy || fileIndexCardRunner.busy

  // Tab-scoped keyboard cursor rows (-2 = absent).
  readonly property int systemModeRow: 0
  readonly property int systemVoiceRow: 1
  readonly property int systemCheckRow: 2
  readonly property int systemBrainRow: hasAvailableBrainOption ? 3 : -2
  readonly property int systemGlowRow: hasAvailableBrainOption ? 4 : 3
  readonly property int systemFileIndexRow: hasFileIndexSummary ? (systemGlowRow + 1) : -2
  readonly property int systemUsageRow: hasUsageSummary ? (systemFileIndexRow >= 0 ? systemFileIndexRow + 1 : systemGlowRow + 1) : -2
  readonly property int systemMaxRow: systemUsageRow >= 0
    ? systemUsageRow
    : (systemFileIndexRow >= 0 ? systemFileIndexRow : systemGlowRow)

  implicitHeight: systemTabColumn.implicitHeight
  height: implicitHeight

  component KpiTile: Ui.BorderSurface {
    id: tile
    required property string label
    required property string value
    property color valueColor: root.foregroundColor

    implicitHeight: tileCol.implicitHeight + Style.space(12)
    radius: Style.cornerRadius
    color: Style.normalFillFor(root.foregroundColor, Commons.Color.accent)
    borderSpec: Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)

    Column {
      id: tileCol
      anchors.centerIn: parent
      width: parent.width - Style.space(12)
      spacing: Style.space(2)

      PlainText {
        text: tile.label
        color: root.dimColor
        font.family: root.fontFamily
        font.pixelSize: Style.font.caption
        width: parent.width
        elide: Text.ElideRight
      }

      PlainText {
        text: tile.value
        color: tile.valueColor
        font.family: root.fontFamily
        font.pixelSize: Style.font.subtitle
        font.bold: true
        width: parent.width
        elide: Text.ElideRight
      }
    }
  }

  OrcaCtlRunner {
    id: runtimeModeRunner
    timeoutMs: 8000
    errorClearMs: 5000
    reportErrors: true
    errorFallbackTemplate: root.strings.t("mode.switchFailed")
    timeoutMessage: root.strings.t("mode.switchTimedOut")
  }

  OrcaCtlRunner {
    id: usageCardRunner
    timeoutMs: 8000
    onFinished: function(key, exitCode, didTimeout) {
      root.cardRequestFinished(!didTimeout && exitCode === 0)
    }
  }

  OrcaCtlRunner {
    id: fileIndexCardRunner
    timeoutMs: 8000
    onFinished: function(key, exitCode, didTimeout) {
      root.cardRequestFinished(!didTimeout && exitCode === 0)
    }
  }

  onPanelOpenChanged: {
    runtimeModeRunner.clearError()
  }

  onSystemMaxRowChanged: {
    if (tabActive && cursorActive && cursorRow >= 0) {
      var nextRow = cursorRow > systemMaxRow ? systemMaxRow : cursorRow
      var nextCol = cursorCol
      if (systemBrainRow >= 0 && nextRow === systemBrainRow) {
        if (nextCol < 0 || nextCol >= brainOptions.length || !brainOptions[nextCol] || brainOptions[nextCol].available !== true) {
          nextCol = Model.findInitialBrainCursorCol(brainOptions, brainProvider, brainModel)
        }
      } else {
        nextCol = Math.max(0, Math.min(rowMaxCol(nextRow), nextCol))
      }
      if (nextRow !== cursorRow || nextCol !== cursorCol) {
        cursorFocused(nextRow, nextCol)
      }
    }
  }

  onBrainOptionsChanged: {
    if (tabActive && cursorActive && systemBrainRow >= 0 && cursorRow === systemBrainRow) {
      if (cursorCol < 0 || cursorCol >= brainOptions.length || !brainOptions[cursorCol] || brainOptions[cursorCol].available !== true) {
        var nextCol = Model.findInitialBrainCursorCol(brainOptions, brainProvider, brainModel)
        if (nextCol !== cursorCol) {
          cursorFocused(cursorRow, nextCol)
        }
      }
    }
  }

  function engineDisplayName() {
    if (!store || !store.ttsEngine) return strings.t("engine.kokoro")
    var key = Model.engineLabelKey(store.ttsEngine)
    return key ? strings.t(key) : store.ttsEngine
  }

  function engineSummaryLine() {
    var engine = engineDisplayName()
    var model = store && store.modelId ? store.modelId : ""
    return model !== "" ? (engine + " · " + model) : engine
  }

  function formatP50Ttfa() {
    if (!store || store.statsP50TtfaMs === null || store.statsP50TtfaMs === undefined)
      return strings.t("stat.none")
    return strings.t("unit.ms").arg(Commons.I18n.formatNumber(store.statsP50TtfaMs))
  }

  function formatT0Rate() {
    if (!store || store.statsTurnsTotal <= 0) return strings.t("stat.none")
    return strings.t("unit.percent").arg(Commons.I18n.formatNumber(store.statsT0HitRatePct, 1))
  }

  function formatTotalTurns() {
    if (!store) return Commons.I18n.formatNumber(0)
    return Commons.I18n.formatNumber(store.statsTurnsTotal)
  }

  function formatUsageTodaySummary() {
    var summary = root.usageSummary || Model.defaultUsageSummary()
    var turns = summary.today_turns || 0
    var localPct = summary.today_local_pct || 0
    var costText = strings.t("usage.estimated").arg(Model.formatUsdCost(summary.today_est_cost_usd))
    if (summary.cost_note === "partial") {
      costText = summary.today_est_cost_usd > 0 ? strings.t("usage.partial").arg(costText) : strings.t("usage.unknown")
    } else if (summary.cost_note === "live_audio_rate") {
      costText = strings.t("usage.audioRate").arg(costText)
    }
    return strings.tn("usage.todaySummary", turns)
      .arg(Commons.I18n.formatNumber(turns))
      .arg(Commons.I18n.formatNumber(localPct))
      .arg(costText)
  }

  function formatFileIndexSummaryText() {
    if (!root.hasFileIndexSummary) return ""
    return Model.formatFileIndexSummary(
      root.fileIndexSummary,
      root.strings,
      function(n) { return Commons.I18n.formatNumber(n) }
    )
  }

  function triggerModeSet(mode) {
    if (!Model.isSafeRuntimeMode(mode)) return
    if (mode === runtimeMode) return
    if (runtimeModeRunner.busy) return
    runtimeModeRunner.runArgv(["orca-ctl", "mode", "set", mode], mode)
  }

  function cycleRuntimeMode() {
    triggerModeSet(Model.nextRuntimeMode(runtimeMode, localAvailable, cloudLiveAvailable))
  }

  function triggerWakeToggle() {
    if (!wakeAvailable) return
    Util.execArgv(["orca-ctl", "wake", "toggle"])
  }

  function triggerDuplexToggle() {
    Util.execArgv(["orca-ctl", "duplex", "toggle"])
  }

  function triggerBrainSet(opt) {
    if (!opt || opt.available !== true) return
    if (!Model.isSafeBrainProvider(opt.provider) || !Model.isSafeBrainModel(opt.model)) return
    if (Model.isBrainOptionActive(opt, brainProvider, brainModel)) return
    Util.execArgv(["orca-ctl", "brain", "set", opt.provider, opt.model])
  }

  property string pendingGlowPreview: ""
  function triggerGlowSet(mode) {
    if (!Model.isSafeGlowMode(mode)) return
    pendingGlowPreview = ""
    if (mode === glowMode) {
      if (mode !== "off" && store) store.previewRequested()
      return
    }
    if (mode !== "off") pendingGlowPreview = mode
    Util.execArgv(["orca-ctl", "glow", "set", mode])
  }

  // Only preview after the daemon confirms the selected mode.
  onGlowModeChanged: {
    if (pendingGlowPreview === glowMode && tabActive && store) store.previewRequested()
    pendingGlowPreview = ""
  }

  function cycleGlowMode() {
    triggerGlowSet(Model.nextGlowMode(glowMode))
  }

  function triggerUsageCard() {
    if (usageCardRunner.busy) return
    cardRequestStarted()
    usageCardRunner.runArgv(["orca-ctl", "usage", "--card"], "usage")
  }

  function triggerFileIndexCard() {
    if (fileIndexCardRunner.busy) return
    cardRequestStarted()
    fileIndexCardRunner.runArgv(["orca-ctl", "files", "stats", "--card"], "file_index")
  }

  function rowMaxCol(row) {
    if (row === systemModeRow) return 2
    if (row === systemVoiceRow || row === systemCheckRow) return 1
    if (systemBrainRow >= 0 && row === systemBrainRow) return Math.max(0, brainOptions.length - 1)
    if (row === systemGlowRow) return 2
    return 0
  }

  function initialColForRow(row, currentCol) {
    if (row === systemModeRow) {
      return Model.runtimeModeIndex(runtimeMode)
    }
    if (systemBrainRow >= 0 && row === systemBrainRow) {
      return Model.findInitialBrainCursorCol(brainOptions, brainProvider, brainModel)
    }
    if (row === systemGlowRow) {
      return Model.glowModeIndex(glowMode)
    }
    return Math.max(0, Math.min(rowMaxCol(row), currentCol))
  }

  function stepColForRow(row, col, dx) {
    if (row === systemModeRow) {
      return Math.max(0, Math.min(2, col + dx))
    }
    if (row === systemVoiceRow || row === systemCheckRow) {
      return Math.max(0, Math.min(1, col + dx))
    }
    if (systemBrainRow >= 0 && row === systemBrainRow) {
      return Model.stepAvailableBrainOption(brainOptions, col, dx)
    }
    if (row === systemGlowRow) {
      return Math.max(0, Math.min(2, col + dx))
    }
    return col
  }

  function activateRow(row, col) {
    if (row === systemModeRow) {
      var targetMode = Model.runtimeModeAt(col)
      if (targetMode !== "") triggerModeSet(targetMode)
      return
    }
    if (row === systemCheckRow) {
      setup.activate(col)
      return
    }
    if (row === systemVoiceRow) {
      if (col === 0) triggerWakeToggle()
      else if (col === 1) triggerDuplexToggle()
      return
    }
    if (systemBrainRow >= 0 && row === systemBrainRow) {
      if (col >= 0 && col < brainOptions.length) {
        triggerBrainSet(brainOptions[col])
      }
      return
    }
    if (row === systemGlowRow) {
      var mode = Model.glowModeAt(col)
      if (mode !== "") triggerGlowSet(mode)
      return
    }
    if (systemFileIndexRow >= 0 && row === systemFileIndexRow) {
      triggerFileIndexCard()
      return
    }
    if (systemUsageRow >= 0 && row === systemUsageRow) {
      triggerUsageCard()
    }
  }

  Column {
    id: systemTabColumn
    width: root.width
    spacing: Style.space(12)

    // Row 0: Live Runtime Mode Selector (Local | Hybrid | Cloud)
    Ui.BorderSurface {
      id: runtimeModeCard
      width: parent.width
      implicitHeight: runtimeModeCol.implicitHeight + Style.space(16) + borderTop + borderBottom
      radius: Style.cornerRadius
      color: Style.normalFillFor(root.foregroundColor, Commons.Color.accent)
      borderSpec: Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)

      Column {
        id: runtimeModeCol
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.verticalCenter: parent.verticalCenter
        anchors.leftMargin: runtimeModeCard.borderLeft + Style.space(10)
        anchors.rightMargin: runtimeModeCard.borderRight + Style.space(10)
        spacing: Style.space(8)

        Item {
          id: runtimeModeHeaderRow
          width: parent.width
          implicitHeight: Math.max(runtimeModeSectionHeader.implicitHeight, activeRuntimeModeLabelText.implicitHeight)

          Ui.PanelSectionHeader {
            id: runtimeModeSectionHeader
            text: root.strings.t("mode.sectionTitle")
            foreground: root.foregroundColor
            fontFamily: root.fontFamily
            anchors.left: parent.left
            anchors.verticalCenter: parent.verticalCenter
          }

          PlainText {
            id: activeRuntimeModeLabelText
            anchors.right: parent.right
            anchors.left: runtimeModeSectionHeader.right
            anchors.leftMargin: Style.space(8)
            anchors.verticalCenter: parent.verticalCenter
            horizontalAlignment: Text.AlignRight
            text: root.activeRuntimeModeDisplayLabel
            color: Commons.Color.accent
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
            font.bold: true
            elide: Text.ElideRight
            maximumLineCount: 1
          }
        }

        Ui.BorderSurface {
          id: runtimeModeSegmentedContainer
          width: parent.width
          implicitHeight: runtimeModeSegmentedRow.implicitHeight + Style.space(4) + borderTop + borderBottom
          radius: Style.cornerRadius > 0 ? Math.max(0, Style.cornerRadius - Style.space(1)) : 0
          color: Util.alpha(root.foregroundColor, 0.04)
          borderSpec: Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)
          opacity: root.switchingRuntimeMode ? 0.72 : 1.0

          Row {
            id: runtimeModeSegmentedRow
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            anchors.leftMargin: runtimeModeSegmentedContainer.borderLeft + Style.space(2)
            anchors.rightMargin: runtimeModeSegmentedContainer.borderRight + Style.space(2)
            spacing: Style.space(2)
            readonly property real segmentWidth: Math.floor((width - spacing * 2) / 3)

            Repeater {
              id: runtimeModeRepeater
              model: Model.asList(Model.RUNTIME_MODES)

              Ui.BorderSurface {
                id: runtimeModeSegment
                required property string modelData
                required property int index
                readonly property bool isSelected: root.runtimeMode === modelData
                readonly property bool isCloudUnavailable: modelData === "cloud" && !root.cloudLiveAvailable
                readonly property bool isLocalUnavailable: modelData === "local" && !root.localAvailable
                readonly property bool isUnavailable: isCloudUnavailable || isLocalUnavailable
                readonly property bool hasCursor: root.tabActive
                  && root.cursorActive
                  && root.cursorRow === root.systemModeRow
                  && root.cursorCol === index
                readonly property bool isHovered: runtimeModeSegmentMouse.containsMouse

                width: index < 2
                  ? runtimeModeSegmentedRow.segmentWidth
                  : (runtimeModeSegmentedRow.width - runtimeModeSegmentedRow.segmentWidth * 2 - runtimeModeSegmentedRow.spacing * 2)
                radius: Style.cornerRadius > 0 ? Math.max(0, Style.cornerRadius - Style.space(2)) : 0
                implicitHeight: runtimeModeSegmentContent.implicitHeight + Style.space(8)
                color: runtimeModeSegmentMouse.pressed
                  ? Style.pressedFillFor(root.foregroundColor, Commons.Color.accent)
                  : (isSelected
                    ? Util.alpha(Commons.Color.accent, hasCursor ? 0.24 : 0.18)
                    : ((isHovered || hasCursor)
                      ? Style.hoverFillFor(root.foregroundColor, Commons.Color.accent)
                      : "transparent"))
                borderSpec: hasCursor
                  ? Border.controlSpec("hover-cursor", root.foregroundColor, Commons.Color.accent)
                  : (isSelected
                    ? Border.flat(Util.alpha(Commons.Color.accent, 0.55), 1)
                    : (isHovered
                      ? Border.controlSpec("hover-cursor", root.foregroundColor, Commons.Color.accent)
                      : Border.none()))

                Behavior on color {
                  ColorAnimation { duration: Style.duration(120) }
                }

                Row {
                  id: runtimeModeSegmentContent
                  anchors.centerIn: parent
                  spacing: Style.space(5)

                  PlainText {
                    id: runtimeModeSegmentText
                    text: root.strings.t(Model.runtimeModeLabelKey(runtimeModeSegment.modelData))
                    color: runtimeModeSegment.isSelected
                      ? Commons.Color.accent
                      : ((runtimeModeSegment.isHovered || runtimeModeSegment.hasCursor)
                        ? root.foregroundColor
                        : root.dimColor)
                    opacity: (!runtimeModeSegment.isSelected && runtimeModeSegment.isUnavailable) ? 0.72 : 1.0
                    font.family: root.fontFamily
                    font.pixelSize: Style.font.caption
                    font.bold: runtimeModeSegment.isSelected
                    anchors.verticalCenter: parent.verticalCenter
                  }

                  Rectangle {
                    id: runtimeModeUnavailableDot
                    visible: runtimeModeSegment.isCloudUnavailable
                    width: Style.space(5)
                    height: Style.space(5)
                    radius: width / 2
                    color: Util.alpha(root.urgentColor, 0.78)
                    anchors.verticalCenter: parent.verticalCenter
                  }
                }

                MouseArea {
                  id: runtimeModeSegmentMouse
                  anchors.fill: parent
                  hoverEnabled: true
                  enabled: !root.switchingRuntimeMode
                  cursorShape: !root.switchingRuntimeMode ? Qt.PointingHandCursor : Qt.ArrowCursor
                  onEntered: {
                    if (root.tabActive) {
                      root.cursorFocused(root.systemModeRow, runtimeModeSegment.index)
                    }
                  }
                  onClicked: root.triggerModeSet(runtimeModeSegment.modelData)
                }
              }
            }
          }
        }

        Item {
          id: runtimeModeFooterRow
          width: parent.width
          implicitHeight: Math.max(
            runtimeModeSubtitleText.implicitHeight,
            cloudUnavailableBadge.visible ? cloudUnavailableBadge.implicitHeight : 0
          )

          PlainText {
            id: runtimeModeSubtitleText
            anchors.left: parent.left
            anchors.right: cloudUnavailableBadge.visible ? cloudUnavailableBadge.left : parent.right
            anchors.rightMargin: cloudUnavailableBadge.visible ? Style.space(8) : 0
            anchors.verticalCenter: parent.verticalCenter
            text: root.strings.t(Model.runtimeModeSubtitleKey(root.runtimeMode))
            color: root.dimColor
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
            elide: Text.ElideRight
            maximumLineCount: 1
          }

          Rectangle {
            id: cloudUnavailableBadge
            visible: !root.cloudLiveAvailable
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
            color: Util.alpha(root.urgentColor, 0.12)
            border.width: 1
            border.color: Util.alpha(root.urgentColor, 0.40)
            implicitWidth: cloudUnavailableBadgeText.implicitWidth + Style.space(8)
            implicitHeight: cloudUnavailableBadgeText.implicitHeight + Style.space(3)

            PlainText {
              id: cloudUnavailableBadgeText
              anchors.centerIn: parent
              text: root.strings.t("mode.cloudUnavailableBadge")
              color: root.urgentColor
              font.family: root.fontFamily
              font.pixelSize: Style.font.caption
              font.bold: true
            }
          }
        }

        PlainText {
          visible: root.runtimeMode === "local" && !!root.store && root.store.activeJobs.length > 0
          width: parent.width
          text: root.strings.t("mode.continuing")
          color: root.foregroundColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          wrapMode: Text.WordWrap
        }

        PlainText {
          id: runtimeModeSetupHintText
          visible: (!root.cloudLiveAvailable && root.runtimeMode === "cloud")
            || (!root.localAvailable && root.runtimeMode === "local")
          width: parent.width
          text: (!root.cloudLiveAvailable && root.runtimeMode === "cloud")
            ? root.strings.t("mode.cloudNeedsKey")
            : root.strings.t("mode.localUnavailableHint")
          color: root.dimColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          wrapMode: Text.WordWrap
          maximumLineCount: 2
          elide: Text.ElideRight
        }

        Ui.BorderSurface {
          id: runtimeModeErrorBanner
          visible: root.runtimeModeErrorText !== ""
          width: parent.width
          implicitHeight: runtimeModeErrorRow.implicitHeight + Style.space(10) + borderTop + borderBottom
          radius: Style.cornerRadius > 0 ? Math.max(0, Style.cornerRadius - Style.space(1)) : 0
          color: Util.alpha(root.urgentColor, 0.12)
          borderSpec: Border.flat(Util.alpha(root.urgentColor, 0.55), 1)

          Item {
            id: runtimeModeErrorRow
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            anchors.leftMargin: runtimeModeErrorBanner.borderLeft + Style.space(8)
            anchors.rightMargin: runtimeModeErrorBanner.borderRight + Style.space(6)
            implicitHeight: Math.max(runtimeModeErrorMsg.implicitHeight, runtimeModeErrorDismiss.implicitHeight)

            PlainText {
              id: runtimeModeErrorIcon
              anchors.left: parent.left
              anchors.top: parent.top
              anchors.topMargin: Style.space(1)
              text: "󰀪"
              color: root.urgentColor
              font.family: root.fontFamily
              font.pixelSize: Style.font.iconSmall
            }

            PlainText {
              id: runtimeModeErrorMsg
              anchors.left: runtimeModeErrorIcon.right
              anchors.leftMargin: Style.space(6)
              anchors.right: runtimeModeErrorDismiss.left
              anchors.rightMargin: Style.space(6)
              anchors.verticalCenter: parent.verticalCenter
              text: root.runtimeModeErrorText
              color: root.urgentColor
              font.family: root.fontFamily
              font.pixelSize: Style.font.caption
              font.bold: true
              wrapMode: Text.WordWrap
              maximumLineCount: 3
              elide: Text.ElideRight
            }

            Ui.PanelActionButton {
              id: runtimeModeErrorDismiss
              anchors.right: parent.right
              anchors.verticalCenter: parent.verticalCenter
              iconText: "󰅖"
              tooltipText: Model.sanitizeForSharedUi(root.strings.t("tooltip.dismiss"), 60)
              foreground: root.urgentColor
              hoverColor: root.foregroundColor
              fontFamily: root.fontFamily
              fontSize: Style.font.iconSmall
              onClicked: runtimeModeRunner.clearError()
            }
          }
        }
      }
    }

    // Card 1: Voice & Presence
    Column {
      width: parent.width
      spacing: Style.space(6)

      Ui.PanelSectionHeader {
        text: root.strings.t("section.voiceAndPresence")
        foreground: root.foregroundColor
        fontFamily: root.fontFamily
      }

      Ui.BorderSurface {
        id: voicePresenceCard
        width: parent.width
        implicitHeight: voicePresenceCol.implicitHeight + Style.space(16) + borderTop + borderBottom
        radius: Style.cornerRadius
        color: Style.normalFillFor(root.foregroundColor, Commons.Color.accent)
        borderSpec: Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)

        Column {
          id: voicePresenceCol
          anchors.left: parent.left
          anchors.right: parent.right
          anchors.verticalCenter: parent.verticalCenter
          anchors.leftMargin: voicePresenceCard.borderLeft + Style.space(10)
          anchors.rightMargin: voicePresenceCard.borderRight + Style.space(10)
          spacing: Style.space(8)

          // Compact metadata: Engine + Browser Bridge
          Column {
            width: parent.width
            spacing: Style.space(4)

            Row {
              width: parent.width
              spacing: Style.space(6)

              PlainText {
                id: engineMetaIcon
                text: "󰕾"
                color: root.dimColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.iconSmall
                anchors.verticalCenter: parent.verticalCenter
              }

              PlainText {
                width: Math.max(0, parent.width - engineMetaIcon.implicitWidth - parent.spacing)
                text: root.engineSummaryLine()
                color: root.foregroundColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                elide: Text.ElideRight
                maximumLineCount: 1
                anchors.verticalCenter: parent.verticalCenter
              }
            }

            Row {
              id: browserStatusRow
              width: parent.width
              spacing: Style.space(6)

              Rectangle {
                id: browserStatusDot
                width: Style.space(6)
                height: Style.space(6)
                radius: width / 2
                color: root.isBrowserActive
                  ? Commons.Color.accent
                  : (root.browserConnected ? Util.alpha(Commons.Color.accent, 0.72) : Util.alpha(root.dimColor, 0.65))
                anchors.verticalCenter: parent.verticalCenter
              }

              PlainText {
                width: Math.max(0, browserStatusRow.width - browserStatusDot.width - browserStatusRow.spacing)
                text: root.isBrowserActive
                  ? root.strings.t("browser.activity").arg(root.browserActivity)
                  : (root.browserConnected ? root.strings.t("browser.connected") : root.strings.t("browser.disconnected"))
                color: root.isBrowserActive ? Commons.Color.accent : root.dimColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                font.bold: root.isBrowserActive
                elide: Text.ElideRight
                maximumLineCount: 1
                anchors.verticalCenter: parent.verticalCenter
              }
            }
          }

          Ui.PanelSeparator {
            foreground: root.foregroundColor
            strength: 0.10
          }

          // Clean toggle row: Wake On/Off + Conversation: On/Off
          Row {
            id: duplexControlRow
            width: parent.width
            spacing: Style.space(8)
            readonly property real toggleW: Math.floor((width - spacing) / 2)

            Ui.Button {
              id: wakeModeButton
              width: duplexControlRow.toggleW
              bordered: true
              enabled: root.wakeAvailable
              selected: root.wakeAvailable && root.wakeEnabled
              opacity: root.wakeAvailable ? 1.0 : 0.45
              hasCursor: root.tabActive && root.cursorActive && root.cursorRow === root.systemVoiceRow && root.cursorCol === 0
              horizontalPadding: Style.space(8)
              verticalPadding: Style.space(4)
              fontSize: Style.font.bodySmall
              iconSize: Style.font.iconSmall
              foreground: root.foregroundColor
              accent: Commons.Color.accent
              fontFamily: root.fontFamily
              iconText: root.wakeEnabled ? "󰂞" : "󰂛"
              text: root.wakeEnabled ? root.strings.t(root.store.wakeFullAssistant ? "action.wakeFull" : "action.wakeClock") : root.strings.t("action.wakeOff")
              tooltipText: Model.sanitizeForSharedUi(
                root.wakeAvailable ? root.strings.t(root.store.wakeFullAssistant ? "tooltip.wakeFull" : "tooltip.wakeToggle") : root.strings.t("tooltip.wakeUnavailable"),
                140
              )
              onHovered: function(on) {
                if (on && root.tabActive) {
                  root.cursorFocused(root.systemVoiceRow, 0)
                }
              }
              onClicked: root.triggerWakeToggle()
            }

            Ui.Button {
              id: conversationModeButton
              width: duplexControlRow.width - duplexControlRow.toggleW - duplexControlRow.spacing
              bordered: true
              selected: root.conversationMode
              hasCursor: root.tabActive && root.cursorActive && root.cursorRow === root.systemVoiceRow && root.cursorCol === 1
              horizontalPadding: Style.space(8)
              verticalPadding: Style.space(4)
              fontSize: Style.font.bodySmall
              iconSize: Style.font.iconSmall
              foreground: root.foregroundColor
              accent: Commons.Color.accent
              fontFamily: root.fontFamily
              iconText: root.conversationMode ? "󰍮" : "󰍱"
              text: root.conversationMode
                ? root.strings.t("action.conversationOn")
                : root.strings.t("action.conversationOff")
              tooltipText: Model.sanitizeForSharedUi(root.strings.t("tooltip.conversationToggle"), 140)
              onHovered: function(on) {
                if (on && root.tabActive) {
                  root.cursorFocused(root.systemVoiceRow, 1)
                }
              }
              onClicked: root.triggerDuplexToggle()
            }
          }

          SetupChecks {
            id: setup
            width: parent.width
            strings: root.strings
            fontFamily: root.fontFamily
            foreground: root.foregroundColor
            muted: root.dimColor
            warning: root.urgentColor
            active: root.panelOpen && root.tabActive
            cursor: root.cursorActive && root.cursorRow === root.systemCheckRow ? root.cursorCol : -1
            canSpeak: !!root.store && root.store.state === "idle" && !root.store.activeOverlay
            onFocusColumn: function(col) { root.cursorFocused(root.systemCheckRow, col) }
          }

          // Full-duplex AEC armed badge
          Rectangle {
            id: duplexAecBadge
            visible: root.duplexBargeInArmed && root.conversationMode && !setup.showing
            radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
            color: Util.alpha(Commons.Color.accent, 0.14)
            border.width: 1
            border.color: Util.alpha(Commons.Color.accent, 0.36)
            implicitWidth: duplexAecBadgeText.implicitWidth + Style.space(10)
            implicitHeight: duplexAecBadgeText.implicitHeight + Style.space(4)

            PlainText {
              id: duplexAecBadgeText
              anchors.centerIn: parent
              text: root.strings.t("badge.fullDuplexAec")
              color: Commons.Color.accent
              font.family: root.fontFamily
              font.pixelSize: Style.font.caption
              font.bold: true
            }
          }
        }
      }
    }

    // Row 1: Live Brain Switcher
    Ui.BorderSurface {
      id: brainSwitcherCard
      visible: root.hasBrainSwitcher
      width: parent.width
      implicitHeight: brainSwitcherCol.implicitHeight + Style.space(16) + borderTop + borderBottom
      radius: Style.cornerRadius
      color: Style.normalFillFor(root.foregroundColor, Commons.Color.accent)
      borderSpec: Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)

      Column {
        id: brainSwitcherCol
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.verticalCenter: parent.verticalCenter
        anchors.leftMargin: brainSwitcherCard.borderLeft + Style.space(10)
        anchors.rightMargin: brainSwitcherCard.borderRight + Style.space(10)
        spacing: Style.space(8)

        Item {
          id: brainHeaderRow
          width: parent.width
          implicitHeight: Math.max(brainSectionHeader.implicitHeight, activeBrainLabelText.implicitHeight)

          Ui.PanelSectionHeader {
            id: brainSectionHeader
            text: root.strings.t("section.brain")
            foreground: root.foregroundColor
            fontFamily: root.fontFamily
            anchors.left: parent.left
            anchors.verticalCenter: parent.verticalCenter
          }

          PlainText {
            id: activeBrainLabelText
            anchors.right: parent.right
            anchors.left: brainSectionHeader.right
            anchors.leftMargin: Style.space(8)
            anchors.verticalCenter: parent.verticalCenter
            horizontalAlignment: Text.AlignRight
            text: root.activeBrainDisplayLabel
            color: Commons.Color.accent
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
            font.bold: true
            elide: Text.ElideRight
            maximumLineCount: 1
          }
        }

        Flow {
          id: brainChipsFlow
          visible: root.hasBrainOptions
          width: parent.width
          spacing: Style.space(6)

          Repeater {
            id: brainOptionsRepeater
            model: Model.asList(root.brainOptions)

            Ui.BorderSurface {
              id: brainChip
              required property var modelData
              required property int index
              readonly property var opt: modelData
              readonly property bool isAvailable: !!opt && opt.available === true
              readonly property bool isSelected: Model.isBrainOptionActive(opt, root.brainProvider, root.brainModel)
              readonly property bool hasCursor: isAvailable
                && root.tabActive
                && root.cursorActive
                && root.systemBrainRow >= 0
                && root.cursorRow === root.systemBrainRow
                && root.cursorCol === index
              readonly property bool isHovered: isAvailable && brainChipMouse.containsMouse
              readonly property string chipLabel: !opt ? "" : (opt.short_label !== "" ? opt.short_label : opt.label)

              opacity: isAvailable ? 1.0 : 0.45
              radius: Style.cornerRadius > 0 ? Math.max(0, Style.cornerRadius - Style.space(2)) : 0
              implicitWidth: Math.min(brainChipsFlow.width, brainChipContent.implicitWidth + Style.space(16))
              implicitHeight: brainChipContent.implicitHeight + Style.space(10)
              color: (isAvailable && brainChipMouse.pressed)
                ? Style.pressedFillFor(root.foregroundColor, Commons.Color.accent)
                : (isSelected
                  ? Util.alpha(Commons.Color.accent, hasCursor ? 0.24 : 0.16)
                  : ((isHovered || hasCursor)
                    ? Style.hoverFillFor(root.foregroundColor, Commons.Color.accent)
                    : Style.normalFillFor(root.foregroundColor, Commons.Color.accent)))
              borderSpec: hasCursor
                ? Border.controlSpec("hover-cursor", root.foregroundColor, Commons.Color.accent)
                : (isSelected
                  ? Border.flat(Util.alpha(Commons.Color.accent, 0.55), 1)
                  : (isHovered
                    ? Border.controlSpec("hover-cursor", root.foregroundColor, Commons.Color.accent)
                    : Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)))

              Behavior on color {
                ColorAnimation { duration: Style.duration(120) }
              }

              Row {
                id: brainChipContent
                anchors.centerIn: parent
                spacing: Style.space(5)

                Rectangle {
                  id: brainActiveDot
                  visible: brainChip.isSelected
                  width: Style.space(5)
                  height: Style.space(5)
                  radius: width / 2
                  color: Commons.Color.accent
                  anchors.verticalCenter: parent.verticalCenter
                }

                PlainText {
                  id: brainChipText
                  readonly property real maxLabelW: Math.max(
                    Style.space(24),
                    brainChipsFlow.width - Style.space(22) - (brainActiveDot.visible ? (brainActiveDot.width + brainChipContent.spacing) : 0)
                  )
                  width: Math.min(implicitWidth, maxLabelW)
                  text: brainChip.chipLabel
                  color: brainChip.isSelected
                    ? Commons.Color.accent
                    : ((brainChip.isHovered || brainChip.hasCursor) ? root.foregroundColor : root.dimColor)
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  font.bold: brainChip.isSelected
                  elide: Text.ElideRight
                  maximumLineCount: 1
                  anchors.verticalCenter: parent.verticalCenter
                }
              }

              MouseArea {
                id: brainChipMouse
                anchors.fill: parent
                hoverEnabled: true
                enabled: brainChip.isAvailable
                cursorShape: brainChip.isAvailable ? Qt.PointingHandCursor : Qt.ArrowCursor
                onEntered: {
                  if (brainChip.isAvailable && root.tabActive && root.systemBrainRow >= 0) {
                    root.cursorFocused(root.systemBrainRow, brainChip.index)
                  }
                }
                onClicked: root.triggerBrainSet(brainChip.opt)
              }
            }
          }
        }

        PlainText {
          id: brainFooterHintText
          visible: root.hasUnavailableBrainOption || root.brainOptions.length > 1
          width: parent.width
          text: root.hasUnavailableBrainOption
            ? root.strings.t("label.brainNeedsKey")
            : root.strings.t("action.brainHint")
          color: root.dimColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          wrapMode: Text.WordWrap
          maximumLineCount: 2
          elide: Text.ElideRight
        }
      }
    }

    // Row 2: Presence Glow selector (compact single-row bar)
    Ui.BorderSurface {
      id: glowSelectorBar
      width: parent.width
      implicitHeight: Math.max(glowSectionLabel.implicitHeight, glowSegmentedContainer.implicitHeight) + Style.space(12) + borderTop + borderBottom
      radius: Style.cornerRadius
      color: Style.normalFillFor(root.foregroundColor, Commons.Color.accent)
      borderSpec: Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)

      Item {
        anchors.fill: parent
        anchors.leftMargin: glowSelectorBar.borderLeft + Style.space(10)
        anchors.rightMargin: glowSelectorBar.borderRight + Style.space(8)
        anchors.topMargin: glowSelectorBar.borderTop + Style.space(6)
        anchors.bottomMargin: glowSelectorBar.borderBottom + Style.space(6)

        PlainText {
          id: glowSectionLabel
          anchors.left: parent.left
          anchors.right: glowSegmentedContainer.left
          anchors.rightMargin: Style.space(8)
          anchors.verticalCenter: parent.verticalCenter
          text: root.strings.t("section.glow")
          color: root.foregroundColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.bodySmall
          font.bold: true
          elide: Text.ElideRight
          maximumLineCount: 1
        }

        Ui.BorderSurface {
          id: glowSegmentedContainer
          anchors.right: parent.right
          anchors.verticalCenter: parent.verticalCenter
          implicitWidth: glowSegmentedRow.implicitWidth + Style.space(4) + borderLeft + borderRight
          implicitHeight: glowSegmentedRow.implicitHeight + Style.space(4) + borderTop + borderBottom
          radius: Style.cornerRadius > 0 ? Math.max(0, Style.cornerRadius - Style.space(1)) : 0
          color: Util.alpha(root.foregroundColor, 0.04)
          borderSpec: Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)

          Row {
            id: glowSegmentedRow
            anchors.centerIn: parent
            spacing: Style.space(2)

            Repeater {
              id: glowModeRepeater
              model: Model.asList(Model.GLOW_MODES)

              Ui.BorderSurface {
                id: glowSegment
                required property string modelData
                required property int index
                readonly property bool isSelected: root.glowMode === modelData
                readonly property bool hasCursor: root.tabActive
                  && root.cursorActive
                  && root.cursorRow === root.systemGlowRow
                  && root.cursorCol === index
                readonly property bool isHovered: glowSegmentMouse.containsMouse

                radius: Style.cornerRadius > 0 ? Math.max(0, Style.cornerRadius - Style.space(2)) : 0
                implicitWidth: Math.max(Style.space(42), glowSegmentText.implicitWidth + Style.space(14))
                implicitHeight: glowSegmentText.implicitHeight + Style.space(8)
                color: glowSegmentMouse.pressed
                  ? Style.pressedFillFor(root.foregroundColor, Commons.Color.accent)
                  : (isSelected
                    ? Util.alpha(Commons.Color.accent, hasCursor ? 0.24 : 0.18)
                    : ((isHovered || hasCursor)
                      ? Style.hoverFillFor(root.foregroundColor, Commons.Color.accent)
                      : "transparent"))
                borderSpec: hasCursor
                  ? Border.controlSpec("hover-cursor", root.foregroundColor, Commons.Color.accent)
                  : (isSelected
                    ? Border.flat(Util.alpha(Commons.Color.accent, 0.55), 1)
                    : (isHovered
                      ? Border.controlSpec("hover-cursor", root.foregroundColor, Commons.Color.accent)
                      : Border.none()))

                Behavior on color {
                  ColorAnimation { duration: Style.duration(120) }
                }

                PlainText {
                  id: glowSegmentText
                  anchors.centerIn: parent
                  text: root.strings.t(Model.glowModeLabelKey(glowSegment.modelData))
                  color: glowSegment.isSelected
                    ? Commons.Color.accent
                    : ((glowSegment.isHovered || glowSegment.hasCursor) ? root.foregroundColor : root.dimColor)
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  font.bold: glowSegment.isSelected
                }

                MouseArea {
                  id: glowSegmentMouse
                  anchors.fill: parent
                  hoverEnabled: true
                  cursorShape: Qt.PointingHandCursor
                  onEntered: {
                    if (root.tabActive) {
                      root.cursorFocused(root.systemGlowRow, glowSegment.index)
                    }
                  }
                  onClicked: root.triggerGlowSet(glowSegment.modelData)
                }
              }
            }
          }
        }
      }
    }

    // Card 2: Local File Index
    Column {
      visible: root.hasFileIndexSummary
      width: parent.width
      spacing: Style.space(6)

      Ui.PanelSectionHeader {
        text: root.strings.t("section.fileIndex")
        foreground: root.foregroundColor
        fontFamily: root.fontFamily
      }

      Ui.BorderSurface {
        id: fileIndexStatusStrip
        visible: root.hasFileIndexSummary
        readonly property bool hot: (fileIndexStripMouse.containsMouse && !root.requestingFileIndexCard)
          || (root.tabActive && root.cursorActive && root.systemFileIndexRow >= 0 && root.cursorRow === root.systemFileIndexRow)
        width: parent.width
        implicitHeight: Math.max(fileIndexInfoRow.implicitHeight, fileIndexCardButton.implicitHeight) + Style.space(12) + borderTop + borderBottom
        radius: Style.cornerRadius
        color: hot
          ? Style.hoverFillFor(root.foregroundColor, Commons.Color.accent)
          : Style.normalFillFor(root.foregroundColor, Commons.Color.accent)
        borderSpec: Border.controlSpec(
          hot ? "hover-cursor" : "normal",
          root.foregroundColor,
          Commons.Color.accent
        )

        Behavior on color {
          ColorAnimation { duration: Style.duration(120) }
        }

        MouseArea {
          id: fileIndexStripMouse
          anchors.fill: parent
          hoverEnabled: true
          enabled: !root.requestingFileIndexCard
          cursorShape: !root.requestingFileIndexCard ? Qt.PointingHandCursor : Qt.ArrowCursor
          onEntered: {
            if (root.tabActive && root.systemFileIndexRow >= 0) {
              root.cursorFocused(root.systemFileIndexRow, 0)
            }
          }
          onClicked: root.triggerFileIndexCard()
        }

        Item {
          anchors.fill: parent
          anchors.leftMargin: fileIndexStatusStrip.borderLeft + Style.space(10)
          anchors.rightMargin: fileIndexStatusStrip.borderRight + Style.space(8)
          anchors.topMargin: fileIndexStatusStrip.borderTop + Style.space(6)
          anchors.bottomMargin: fileIndexStatusStrip.borderBottom + Style.space(6)

          Row {
            id: fileIndexInfoRow
            anchors.left: parent.left
            anchors.right: fileIndexCardButton.left
            anchors.rightMargin: Style.space(8)
            anchors.verticalCenter: parent.verticalCenter
            spacing: Style.space(6)
            clip: true

            Rectangle {
              id: fileIndexDot
              width: Style.space(6)
              height: Style.space(6)
              radius: width / 2
              anchors.verticalCenter: parent.verticalCenter
              color: root.isFileIndexScanning
                ? Commons.Color.accent
                : (root.isFileIndexReady ? Util.alpha(Commons.Color.accent, 0.78) : root.dimColor)

              SequentialAnimation on opacity {
                running: root.isFileIndexScanning && root.panelOpen && root.tabActive && !Style.reduceMotion
                loops: Animation.Infinite
                onRunningChanged: if (!running) fileIndexDot.opacity = 1.0

                NumberAnimation {
                  from: 0.40
                  to: 1.0
                  duration: Style.duration(800)
                  easing.type: Easing.OutCubic
                }
                NumberAnimation {
                  from: 1.0
                  to: 0.40
                  duration: Style.duration(800)
                  easing.type: Easing.OutCubic
                }
              }
            }

            PlainText {
              id: fileIndexSummaryText
              width: Math.max(0, fileIndexInfoRow.width - fileIndexDot.width - fileIndexInfoRow.spacing)
              anchors.verticalCenter: parent.verticalCenter
              text: root.formatFileIndexSummaryText()
              color: root.isFileIndexScanning ? Commons.Color.accent : root.dimColor
              font.family: root.fontFamily
              font.pixelSize: Style.font.caption
              font.bold: root.isFileIndexScanning
              elide: Text.ElideRight
              maximumLineCount: 1
            }
          }

          Ui.Button {
            id: fileIndexCardButton
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            bordered: true
            enabled: !root.requestingFileIndexCard
            opacity: root.requestingFileIndexCard ? 0.50 : 1.0
            hasCursor: root.tabActive && root.cursorActive && root.systemFileIndexRow >= 0 && root.cursorRow === root.systemFileIndexRow
            horizontalPadding: Style.space(8)
            verticalPadding: Style.space(3)
            fontSize: Style.font.caption
            iconSize: Style.font.iconSmall
            fontFamily: root.fontFamily
            foreground: root.foregroundColor
            accent: Commons.Color.accent
            iconText: "󰋽"
            text: root.strings.t("action.details")
            tooltipText: Model.sanitizeForSharedUi(root.strings.t("tooltip.fileIndexCard"), 120)
            onHovered: function(on) {
              if (on && root.tabActive && root.systemFileIndexRow >= 0) {
                root.cursorFocused(root.systemFileIndexRow, 0)
              }
            }
            onClicked: root.triggerFileIndexCard()
          }
        }
      }
    }

    // Card 3: Usage & Telemetry
    Column {
      width: parent.width
      spacing: Style.space(8)

      Ui.PanelSectionHeader {
        text: root.strings.t("section.usageAndTelemetry")
        foreground: root.foregroundColor
        fontFamily: root.fontFamily
      }

      // 3 compact KPI tiles (p50 TTFA | Local T0 | Turns)
      Row {
        id: statsRow
        width: parent.width
        spacing: Style.space(8)
        readonly property real tileWidth: Math.floor((width - spacing * 2) / 3)

        KpiTile {
          width: statsRow.tileWidth
          label: root.strings.t("stat.p50Ttfa")
          value: root.formatP50Ttfa()
        }

        KpiTile {
          width: statsRow.tileWidth
          label: root.strings.t("stat.localHitRate")
          value: root.formatT0Rate()
          valueColor: Commons.Color.accent
        }

        KpiTile {
          width: statsRow.width - statsRow.tileWidth * 2 - statsRow.spacing * 2
          label: root.strings.t("stat.turns")
          value: root.formatTotalTurns()
        }
      }

      // Today summary strip + active timers pill + Usage card trigger
      Ui.BorderSurface {
        id: usageSummaryStrip
        visible: root.hasUsageSummary
        width: parent.width
        implicitHeight: Math.max(usageSummaryText.implicitHeight, usageRightRow.implicitHeight) + Style.space(10) + borderTop + borderBottom
        radius: Style.cornerRadius
        color: Style.normalFillFor(root.foregroundColor, Commons.Color.accent)
        borderSpec: Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)

        Item {
          anchors.fill: parent
          anchors.leftMargin: usageSummaryStrip.borderLeft + Style.space(10)
          anchors.rightMargin: usageSummaryStrip.borderRight + Style.space(8)
          anchors.topMargin: usageSummaryStrip.borderTop + Style.space(5)
          anchors.bottomMargin: usageSummaryStrip.borderBottom + Style.space(5)

          PlainText {
            id: usageSummaryText
            anchors.left: parent.left
            anchors.right: usageRightRow.left
            anchors.rightMargin: Style.space(8)
            anchors.verticalCenter: parent.verticalCenter
            text: root.formatUsageTodaySummary()
            color: root.dimColor
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
            elide: Text.ElideRight
            maximumLineCount: 1
          }

          Row {
            id: usageRightRow
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            spacing: Style.space(6)

            Rectangle {
              id: activeTimersPill
              visible: root.activeTimersCount > 0
              anchors.verticalCenter: parent.verticalCenter
              radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
              color: Util.alpha(Commons.Color.accent, 0.16)
              border.width: 1
              border.color: Util.alpha(Commons.Color.accent, 0.44)
              implicitWidth: activeTimersLabel.implicitWidth + Style.space(8)
              implicitHeight: activeTimersLabel.implicitHeight + Style.space(3)

              PlainText {
                id: activeTimersLabel
                anchors.centerIn: parent
                text: root.strings.tn("usage.activeTimers", root.activeTimersCount)
                  .arg(Commons.I18n.formatNumber(root.activeTimersCount))
                color: Commons.Color.accent
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                font.bold: true
              }
            }

            Ui.Button {
              id: usageCardButton
              anchors.verticalCenter: parent.verticalCenter
              bordered: true
              enabled: !root.requestingUsageCard
              opacity: root.requestingUsageCard ? 0.50 : 1.0
              hasCursor: root.tabActive && root.cursorActive && root.systemUsageRow >= 0 && root.cursorRow === root.systemUsageRow
              horizontalPadding: Style.space(8)
              verticalPadding: Style.space(3)
              fontSize: Style.font.caption
              iconSize: Style.font.iconSmall
              fontFamily: root.fontFamily
              foreground: root.foregroundColor
              accent: Commons.Color.accent
              iconText: "󰄨"
              text: root.strings.t("action.usage")
              tooltipText: Model.sanitizeForSharedUi(root.strings.t("tooltip.usageCard"), 120)
              onHovered: function(on) {
                if (on && root.tabActive && root.systemUsageRow >= 0) {
                  root.cursorFocused(root.systemUsageRow, 0)
                }
              }
              onClicked: root.triggerUsageCard()
            }
          }
        }
      }
    }
  }
}
