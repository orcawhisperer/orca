import QtQuick
import Quickshell
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui
import "Model.js" as Model

// Now tab for the Orca Drawer: live voice turn banner, interactive A2UI drawer
// cards (SurfaceRenderer), active thread chip with New Topic reset, active-jobs
// glance link, and serene idle empty state.
Item {
  id: root

  required property var store
  required property var strings
  required property color foregroundColor
  required property color urgentColor
  required property color dimColor
  required property color mediumRiskColor
  required property string fontFamily

  property bool panelOpen: false
  property bool tabActive: false
  property bool cursorActive: false
  property int cursorRow: -1
  property int cursorCol: 0

  signal cursorFocused(int row, int col)
  signal closeRequested()
  signal releaseKeyboard()
  readonly property bool memoryOpen: !!desk.item && desk.item.memoryOpen
  readonly property bool privateView: memoryOpen || (!!desk.item && (desk.item.editing || desk.item.reviewing))
  function toggleMemories() {
    if (!desk.item) return
    if (memoryOpen) desk.item.closeMemories()
    else desk.item.openMemories()
  }
  readonly property bool typing: desk.item ? desk.item.typing : false
  function startTyping() {
    if (desk.item) desk.item.startTyping()
  }
  signal selectTabRequested(string tab)

  readonly property string currentState: store ? store.state : "idle"
  readonly property bool isListening: currentState === "listening"
  readonly property bool isJobDone: currentState === "job_done"
  readonly property bool isJobAnnouncementError: isJobDone && !!store && !!store.jobAnnouncement && store.jobAnnouncement.status === "failed"
  readonly property bool isError: currentState === "error" || isJobAnnouncementError
  readonly property bool wakeEnabled: store ? store.wakeEnabled : false
  readonly property bool wakeAvailable: store ? store.wakeAvailable : false
  readonly property bool conversationMode: store ? store.conversationMode : false
  readonly property var activeJobs: store ? store.activeJobs : []
  readonly property bool hasActiveJobs: !privateView && activeJobs.length > 0
  readonly property var drawerSurfaces: store && !privateView ? store.drawerSurfaces : []
  readonly property bool hasDrawerSurfaces: drawerSurfaces.length > 0
  readonly property int activeThreadTurns: store ? store.activeThreadTurns : 0
  readonly property bool liveAvailable: !!store && store.stateLoaded && store.runtimeMode === "cloud"
  readonly property int liveSeconds: liveReader.item ? liveReader.item.seconds : 0
  readonly property string draft: liveReader.item ? liveReader.item.draft : ""
  readonly property bool hasActiveThread: !privateView && (liveSeconds > 0 || activeThreadTurns > 0)
  onDraftChanged: { liveClipboard.request = null; copied.stop(); copyFailure.stop() }
  ClipboardWriter {
    id: liveClipboard
    onFinished: function(key, success) {
      if (success) copied.restart()
      else copyFailure.restart()
    }
  }
  Timer { id: copyFailure; interval: 3000 }

  Loader {
    id: liveReader
    active: !root.privateView && root.liveAvailable && root.panelOpen && root.tabActive && !root.resettingTopic
    sourceComponent: LiveThread { phase: root.currentState }
  }
  Timer { id: copied; interval: 1800 }
  function copyDraft() {
    if (!liveReader.item || !liveReader.item.view || !draft || Date.now() >= liveReader.item.view.until) return
    copied.stop()
    copyFailure.stop()
    liveClipboard.copy(draft, "live")
  }
  readonly property var discourseMode: store ? store.discourseMode : null
  readonly property bool resettingTopic: newTopicRunner.busy

  readonly property string discourseModeLabel: {
    var key = Model.discourseModeLabelKey(discourseMode)
    return key !== "" ? strings.t(key) : ""
  }

  readonly property string drawerSectionHeaderText: {
    var list = Model.asList(drawerSurfaces)
    var hasActionable = false
    var hasCards = false
    for (var i = 0; i < list.length; i++) {
      var s = list[i]
      if (!s) continue
      if (s.category === "job_diff" || s.category === "crash_triage" || s.category === "approval") {
        hasActionable = true
      } else {
        hasCards = true
      }
    }
    if (hasActionable && hasCards) return strings.t("section.actionsAndCards")
    if (hasCards && !hasActionable) return strings.t("section.cards")
    return strings.t("section.actions")
  }

  readonly property bool drawerHasOnlyInfoCards: {
    var list = Model.asList(drawerSurfaces)
    if (list.length === 0) return false
    for (var i = 0; i < list.length; i++) {
      var s = list[i]
      if (s && (s.category === "job_diff" || s.category === "crash_triage" || s.category === "approval")) {
        return false
      }
    }
    return true
  }

  // Tab-scoped keyboard cursor rows (-2 = absent; -1 = header fallback).
  readonly property int threadRow: hasActiveThread ? 0 : -2
  readonly property int draftRow: draft !== "" ? 1 : -2
  readonly property int jobsGlanceRow: hasActiveJobs ? (draftRow >= 0 ? 2 : (hasActiveThread ? 1 : 0)) : -2
  readonly property int maxRow: Math.max(-1, threadRow, draftRow, jobsGlanceRow)

  implicitHeight: nowTabColumn.implicitHeight
  height: implicitHeight

  // Long-lived runner hosted outside the drawerSurfaces Repeater so mid-flight
  // card removal or re-minting never aborts orca-ctl or drops drawer close.
  OrcaCtlRunner {
    id: uiActionRunner
    timeoutMs: 8000
    successHoldMs: 2200
    onSucceeded: function(key, ctx) {
      var aid = ctx && typeof ctx.actionId === "string" ? ctx.actionId : ""
      if (Model.shouldCloseDrawerAfterUiAction(aid)) {
        uiActionRunner.clearSuccessHold()
        root.closeRequested()
      }
    }
  }

  OrcaCtlRunner {
    id: newTopicRunner
    timeoutMs: 5000
  }

  onDrawerSurfacesChanged: {
    var ctx = uiActionRunner.lastSucceededContext
    if (ctx && !uiActionRunner.busy) {
      var list = Model.asList(drawerSurfaces)
      var stillPresent = false
      for (var i = 0; i < list.length; i++) {
        var s = list[i]
        if (s && s.surface_id === ctx.surfaceId && s.nonce === ctx.nonce) {
          stillPresent = true
          break
        }
      }
      if (!stillPresent) uiActionRunner.clearSuccessHold()
    }
  }

  function _effectiveUiActionCtx() {
    if (uiActionRunner.busy && uiActionRunner.activeContext) return uiActionRunner.activeContext
    if (uiActionRunner.lastSucceededContext) return uiActionRunner.lastSucceededContext
    return null
  }

  function isSurfaceActionBusy(surface) {
    var ctx = _effectiveUiActionCtx()
    if (!surface || !ctx) return false
    return surface.surface_id === ctx.surfaceId && surface.nonce === ctx.nonce
  }

  function pendingSurfaceActionId(surface) {
    var ctx = _effectiveUiActionCtx()
    return isSurfaceActionBusy(surface) && ctx ? ctx.actionId : ""
  }

  function dispatchSurfaceAction(surfaceId, actionId, nonce) {
    if (uiActionRunner.busy) return false
    if (!Model.isSafeSurfaceId(surfaceId) || !Model.isSafeActionId(actionId) || !Model.isSafeNonce(nonce)) {
      return false
    }
    var argv = Model.buildUiActionArgv(surfaceId, actionId, nonce)
    if (!argv) return false

    return uiActionRunner.runArgv(
      ["orca-ctl", "ui-action", surfaceId, actionId, nonce],
      surfaceId + ":" + nonce,
      { surfaceId: surfaceId, actionId: actionId, nonce: nonce }
    )
  }

  function triggerNewTopic() {
    if (!hasActiveThread || newTopicRunner.busy) return
    newTopicRunner.runArgv(["orca-ctl", "new-topic"], "new_topic")
  }

  function activateRow(row) {
    if (threadRow >= 0 && row === threadRow) {
      triggerNewTopic()
      return
    }
    if (draftRow >= 0 && row === draftRow) {
      copyDraft()
      return
    }
    if (jobsGlanceRow >= 0 && row === jobsGlanceRow) {
      selectTabRequested("activity")
    }
  }

  function surfaceRiskColor(risk) {
    if (risk === "high") return urgentColor
    if (risk === "medium") return mediumRiskColor
    return Commons.Color.accent
  }

  function surfaceCategoryGlyph(category) {
    return Model.a2uiCategoryGlyph(category)
  }

  function nowStatusWhisper() {
    var stateLabel = strings.t("state.idle")
    var convLabel = conversationMode
      ? strings.t("whisper.conversationOn")
      : strings.t("whisper.conversationOff")
    if (wakeAvailable) {
      var wakeLabel = wakeEnabled ? strings.t(store.wakeFullAssistant ? "action.wakeFull" : "action.wakeClock") : strings.t("action.wakeOff")
      return strings.t("whisper.triple").arg(stateLabel).arg(wakeLabel).arg(convLabel)
    }
    return strings.t("whisper.pair").arg(stateLabel).arg(convLabel)
  }

  // The editor is destroyed on drawer close or tab change. Keep only a
  // user's unfinished edit, never a preview, prompt, result or share token.
  // This buffer is per panel. It has no serialization or clipboard path.
  QtObject {
    id: edits
    property var pending: null
    readonly property double epoch: root.store ? root.store.draftEpoch : 0
    function matches(revision) {
      return !!pending && pending.revision === revision && pending.until > Date.now()
    }
    function keep(revision, text, until) {
      if (!revision || until <= Date.now()) return
      pending = { revision: revision, text: text, until: until }
      editExpiry.interval = Math.max(1, Math.ceil(until - Date.now()))
      editExpiry.restart()
    }
    function discard() {
      pending = null
      editExpiry.stop()
    }
    function validate(status) {
      if (pending && (!status.draft_ms || !matches(status.revision))) discard()
    }
    onEpochChanged: if (pending && (!root.panelOpen || !root.tabActive)) checkEdit.restart()
  }
  Timer { id: editExpiry; onTriggered: edits.discard() }
  Timer {
    id: checkEdit
    interval: 150
    onTriggered: {
      if (!edits.pending || (root.panelOpen && root.tabActive)) return
      if (!hiddenStatus.run(edits.pending.revision, ["draft", "status"])) restart()
    }
  }
  PrivateRequest {
    id: hiddenStatus
    onFinished: function(revision, reply, success, started) {
      if (success && reply.kind === "draft_status" && edits.matches(revision)) edits.validate(reply)
    }
  }

  Column {
    id: nowTabColumn
    width: root.width
    spacing: Style.space(10)

    Loader {
      id: desk
      active: root.panelOpen && root.tabActive
      width: parent.width
      sourceComponent: AssistantDesk {
        editBuffer: edits
        strings: root.strings
        foreground: root.foregroundColor
        warning: root.urgentColor
        family: root.fontFamily
        phase: root.currentState
        mode: root.store && root.store.stateLoaded ? root.store.runtimeMode : ""
        epoch: root.store ? root.store.draftEpoch : 0
        memoryEpoch: root.store ? root.store.memoryEpoch : 0
        onReleaseKeyboard: root.releaseKeyboard()
      }
    }

    // Live Turn / Announcement Banner (when active)
    Ui.BorderSurface {
      visible: !root.privateView && root.currentState !== "idle" && !(root.currentState === "done" && desk.item
          && (desk.item.expanded || desk.item.canReview || desk.item.canEdit))
      width: parent.width
      implicitHeight: liveCol.implicitHeight + Style.space(16)
      radius: Style.cornerRadius
      color: root.isError
        ? Util.alpha(root.urgentColor, 0.10)
        : Util.alpha(Commons.Color.accent, 0.10)
      borderSpec: root.isError
        ? Border.localOrSurfaceSpec("popups", "border", root.urgentColor, Commons.Color.popups.border, 1)
        : Border.localOrSurfaceSpec("popups", "border", Commons.Color.accent, Commons.Color.popups.border, 1)

      Column {
        id: liveCol
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.verticalCenter: parent.verticalCenter
        anchors.leftMargin: Style.space(10)
        anchors.rightMargin: Style.space(10)
        spacing: Style.space(4)

        Row {
          spacing: Style.space(8)
          width: parent.width

          Waveform {
            visible: root.isListening || root.currentState === "speaking"
            active: root.panelOpen && root.tabActive && (root.isListening || root.currentState === "speaking")
            speaking: root.currentState === "speaking"
            level: root.store ? root.store.audioLevel : 0.0
            barColor: Commons.Color.accent
            maxBarHeight: Style.space(14)
            minBarHeight: Style.space(3)
            anchors.verticalCenter: parent.verticalCenter
          }

          PlainText {
            text: root.isJobDone
              ? (root.isJobAnnouncementError ? root.strings.t("pill.jobFailed") : root.strings.t("pill.jobDone"))
              : root.strings.t(Model.stateLabelKey(root.currentState))
            color: root.isError ? root.urgentColor : Commons.Color.accent
            font.family: root.fontFamily
            font.pixelSize: Style.font.bodySmall
            font.bold: true
            anchors.verticalCenter: parent.verticalCenter
          }

          PlainText {
            visible: !root.isJobDone && !!root.store && root.store.toolName !== ""
            text: root.store ? ("· " + root.strings.t(Model.voiceActionKey(root.store.toolName))) : ""
            color: root.foregroundColor
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
            anchors.verticalCenter: parent.verticalCenter
          }
        }

        PlainText {
          visible: !!root.store && root.currentState !== "cancelled" && (
            (root.isJobDone && root.store.jobAnnouncement && (root.store.jobAnnouncement.title !== "" || root.store.jobAnnouncement.message !== ""))
            || root.store.errorMessage !== ""
            || root.store.reply !== ""
            || root.store.transcript !== ""
          )
          width: parent.width
          text: !root.store ? ""
            : (root.isJobDone && root.store.jobAnnouncement
              ? (root.store.jobAnnouncement.title !== "" ? root.store.jobAnnouncement.title : root.store.jobAnnouncement.message)
              : (root.isError && root.store.errorMessage !== ""
                ? root.store.errorMessage
                : (root.store.reply !== "" ? root.store.reply : root.store.transcript)))
          color: root.isError ? root.urgentColor : root.foregroundColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.bodySmall
          wrapMode: Text.WordWrap
          maximumLineCount: 2
          elide: Text.ElideRight
        }
      }
    }

    // Pending A2UI Action & Rich Info Cards — front and center
    Column {
      id: drawerSurfacesColumn
      visible: root.hasDrawerSurfaces
      width: parent.width
      spacing: Style.space(8)

      Item {
        width: parent.width
        implicitHeight: Math.max(actionsHeader.implicitHeight, actionsCountText.implicitHeight)

        Ui.PanelSectionHeader {
          id: actionsHeader
          text: root.drawerSectionHeaderText
          foreground: root.foregroundColor
          fontFamily: root.fontFamily
          anchors.left: parent.left
          anchors.verticalCenter: parent.verticalCenter
        }

        PlainText {
          id: actionsCountText
          text: root.drawerHasOnlyInfoCards
            ? root.strings.tn("label.cardCount", root.drawerSurfaces.length)
                .arg(Commons.I18n.formatNumber(root.drawerSurfaces.length))
            : root.strings.tn("label.actionCount", root.drawerSurfaces.length)
                .arg(Commons.I18n.formatNumber(root.drawerSurfaces.length))
          color: Commons.Color.accent
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          font.bold: true
          anchors.right: parent.right
          anchors.verticalCenter: parent.verticalCenter
        }
      }

      Repeater {
        model: Model.asList(root.drawerSurfaces)

        Ui.BorderSurface {
          id: surfaceCard
          required property var modelData
          required property int index

          readonly property var surface: modelData
          readonly property color accentTint: surface && (surface.risk === "high" || surface.category === "crash_triage")
            ? root.urgentColor
            : root.surfaceRiskColor(surface ? surface.risk : "")
          readonly property string riskKey: surface ? Model.a2uiRiskLabelKey(surface.risk) : ""
          readonly property string categoryKey: surface ? Model.a2uiCategoryLabelKey(surface.category) : ""
          readonly property bool showDismissButton: !!surface
            && (Model.isDismissibleSurfaceCategory(surface.category) || Model.surfaceHasAction(surface, "dismiss"))

          width: drawerSurfacesColumn.width
          implicitHeight: surfaceCardCol.implicitHeight + Style.space(16) + borderTop + borderBottom
          radius: Style.cornerRadius
          color: Style.normalFillFor(root.foregroundColor, Commons.Color.accent)
          borderSpec: Border.flat(Util.alpha(accentTint, 0.45), 1)
          clip: true

          Column {
            id: surfaceCardCol
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.leftMargin: surfaceCard.borderLeft + Style.space(10)
            anchors.rightMargin: surfaceCard.borderRight + Style.space(10)
            anchors.topMargin: surfaceCard.borderTop + Style.space(8)
            spacing: Style.space(8)

            // Card header: category glyph + title/subtitle + category/risk badge + dismiss ×
            Item {
              width: parent.width
              implicitHeight: Math.max(surfaceHeaderCol.implicitHeight, surfaceHeaderRightRow.implicitHeight, surfaceGlyph.height)

              Rectangle {
                id: surfaceGlyph
                width: Style.space(22)
                height: Style.space(22)
                radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
                anchors.left: parent.left
                anchors.top: parent.top
                color: Util.alpha(surfaceCard.accentTint, 0.16)
                border.width: 1
                border.color: Util.alpha(surfaceCard.accentTint, 0.45)

                PlainText {
                  anchors.centerIn: parent
                  text: root.surfaceCategoryGlyph(surfaceCard.surface ? surfaceCard.surface.category : "")
                  color: surfaceCard.accentTint
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.iconSmall
                }
              }

              Column {
                id: surfaceHeaderCol
                anchors.left: surfaceGlyph.right
                anchors.leftMargin: Style.space(8)
                anchors.right: surfaceHeaderRightRow.visible ? surfaceHeaderRightRow.left : parent.right
                anchors.rightMargin: surfaceHeaderRightRow.visible ? Style.space(6) : 0
                anchors.verticalCenter: parent.verticalCenter
                spacing: Style.space(2)

                PlainText {
                  width: parent.width
                  text: surfaceCard.surface ? surfaceCard.surface.title : ""
                  color: root.foregroundColor
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.bodySmall
                  font.bold: true
                  wrapMode: Text.WordWrap
                  maximumLineCount: 2
                  elide: Text.ElideRight
                }

                PlainText {
                  visible: !!surfaceCard.surface && surfaceCard.surface.subtitle !== ""
                  width: parent.width
                  text: surfaceCard.surface ? surfaceCard.surface.subtitle : ""
                  color: root.dimColor
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  elide: Text.ElideRight
                  maximumLineCount: 1
                }
              }

              Row {
                id: surfaceHeaderRightRow
                visible: surfaceCard.riskKey !== "" || surfaceCard.categoryKey !== "" || surfaceCard.showDismissButton
                anchors.right: parent.right
                anchors.top: parent.top
                spacing: Style.space(4)

                Rectangle {
                  id: surfaceCategoryPill
                  visible: surfaceCard.riskKey === "" && surfaceCard.categoryKey !== ""
                  anchors.verticalCenter: parent.verticalCenter
                  radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
                  color: Util.alpha(surfaceCard.accentTint, 0.14)
                  border.width: 1
                  border.color: Util.alpha(surfaceCard.accentTint, 0.36)
                  implicitWidth: surfaceCategoryLabel.implicitWidth + Style.space(8)
                  implicitHeight: surfaceCategoryLabel.implicitHeight + Style.space(3)

                  PlainText {
                    id: surfaceCategoryLabel
                    anchors.centerIn: parent
                    text: surfaceCard.categoryKey !== "" ? root.strings.t(surfaceCard.categoryKey) : ""
                    color: surfaceCard.accentTint
                    font.family: root.fontFamily
                    font.pixelSize: Style.font.caption
                    font.bold: true
                  }
                }

                Rectangle {
                  id: surfaceRiskPill
                  visible: surfaceCard.riskKey !== ""
                  anchors.verticalCenter: parent.verticalCenter
                  radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
                  color: Util.alpha(surfaceCard.accentTint, 0.15)
                  border.width: 1
                  border.color: Util.alpha(surfaceCard.accentTint, 0.45)
                  implicitWidth: surfaceRiskLabel.implicitWidth + Style.space(8)
                  implicitHeight: surfaceRiskLabel.implicitHeight + Style.space(3)

                  PlainText {
                    id: surfaceRiskLabel
                    anchors.centerIn: parent
                    text: surfaceCard.riskKey !== "" ? root.strings.t(surfaceCard.riskKey) : ""
                    color: surfaceCard.accentTint
                    font.family: root.fontFamily
                    font.pixelSize: Style.font.caption
                    font.bold: true
                  }
                }

                Ui.PanelActionButton {
                  id: surfaceDismissButton
                  visible: surfaceCard.showDismissButton
                  anchors.verticalCenter: parent.verticalCenter
                  enabled: !root.isSurfaceActionBusy(surfaceCard.surface)
                  iconText: "󰅖"
                  tooltipText: Model.sanitizeForSharedUi(root.strings.t("tooltip.dismiss"), 60)
                  foreground: root.dimColor
                  hoverColor: root.foregroundColor
                  fontFamily: root.fontFamily
                  fontSize: Style.font.iconSmall
                  onClicked: {
                    if (surfaceCard.surface) {
                      root.dispatchSurfaceAction(
                        surfaceCard.surface.surface_id,
                        "dismiss",
                        surfaceCard.surface.nonce
                      )
                    }
                  }
                }
              }
            }

            // Audited A2UI v1.1 component tree for this drawer card
            SurfaceRenderer {
              width: parent.width
              surface: surfaceCard.surface
              compact: true
              interactive: root.panelOpen && root.tabActive
              copiedLabel: root.strings.t("a2ui.copy.copied")
              externalDispatcher: root.dispatchSurfaceAction
              externalBusy: root.isSurfaceActionBusy(surfaceCard.surface)
              externalPendingActionId: root.pendingSurfaceActionId(surfaceCard.surface)
              foregroundColor: root.foregroundColor
              backgroundColor: Commons.Color.popups.background
              accentColor: Commons.Color.accent
              urgentColor: root.urgentColor
              mutedColor: root.dimColor
              fontFamily: root.fontFamily
              monoFontFamily: Style.font.family
            }
          }
        }
      }
    }

    // Compact Active Thread Context Strip
    Ui.BorderSurface {
      id: threadContextRow
      visible: root.hasActiveThread
      width: parent.width
      implicitHeight: Math.max(threadInfoRow.implicitHeight, newTopicButton.implicitHeight) + Style.space(10) + borderTop + borderBottom
      radius: Style.cornerRadius
      color: Style.normalFillFor(root.foregroundColor, Commons.Color.accent)
      borderSpec: Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)

      Item {
        anchors.fill: parent
        anchors.leftMargin: threadContextRow.borderLeft + Style.space(10)
        anchors.rightMargin: threadContextRow.borderRight + Style.space(8)
        anchors.topMargin: threadContextRow.borderTop + Style.space(5)
        anchors.bottomMargin: threadContextRow.borderBottom + Style.space(5)

        Row {
          id: threadInfoRow
          anchors.left: parent.left
          anchors.right: newTopicButton.left
          anchors.rightMargin: Style.space(8)
          anchors.verticalCenter: parent.verticalCenter
          spacing: Style.space(6)
          clip: true

          Rectangle {
            width: Style.space(6)
            height: Style.space(6)
            radius: width / 2
            color: Commons.Color.accent
            anchors.verticalCenter: parent.verticalCenter
          }

          PlainText {
            text: root.liveSeconds > 0
              ? root.strings.t("thread.remaining").arg(Model.formatThreadTime(root.liveSeconds))
              : root.strings.tn("thread.activeTurns", root.activeThreadTurns)
                .arg(Commons.I18n.formatNumber(root.activeThreadTurns))
            color: root.foregroundColor
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
            font.bold: true
            anchors.verticalCenter: parent.verticalCenter
          }

          Rectangle {
            visible: root.liveSeconds <= 0 && root.discourseModeLabel !== ""
            radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
            color: Util.alpha(Commons.Color.accent, 0.14)
            border.width: 1
            border.color: Util.alpha(Commons.Color.accent, 0.36)
            implicitWidth: discourseModeText.implicitWidth + Style.space(8)
            implicitHeight: discourseModeText.implicitHeight + Style.space(3)
            anchors.verticalCenter: parent.verticalCenter

            PlainText {
              id: discourseModeText
              anchors.centerIn: parent
              text: root.discourseModeLabel
              color: Commons.Color.accent
              font.family: root.fontFamily
              font.pixelSize: Style.font.caption
            }
          }
        }

        Ui.Button {
          id: newTopicButton
          anchors.right: parent.right
          anchors.verticalCenter: parent.verticalCenter
          bordered: true
          enabled: !root.resettingTopic
          opacity: root.resettingTopic ? 0.45 : 1.0
          hasCursor: root.tabActive && root.cursorActive && root.threadRow >= 0 && root.cursorRow === root.threadRow
          horizontalPadding: Style.space(8)
          verticalPadding: Style.space(3)
          fontSize: Style.font.caption
          iconSize: Style.font.iconSmall
          fontFamily: root.fontFamily
          foreground: root.foregroundColor
          accent: Commons.Color.accent
          iconText: "󰑐"
          text: root.strings.t("action.newTopic")
          tooltipText: Model.sanitizeForSharedUi(root.strings.t("tooltip.newTopic"), 120)
          onHovered: function(on) {
            if (on && root.tabActive && root.threadRow >= 0) {
              root.cursorFocused(root.threadRow, 0)
            }
          }
          onClicked: root.triggerNewTopic()
        }
      }
    }

    Ui.BorderSurface {
      id: draftCard
      width: parent.width
      visible: root.draft !== ""
      implicitHeight: draftContent.implicitHeight + Style.space(26)
      color: Util.alpha(Commons.Color.accent, 0.06)
      borderSpec: Border.flat(Util.alpha(Commons.Color.accent, 0.34), 1)
      radius: Style.cornerRadius

      Column {
        id: draftContent
        anchors.centerIn: parent
        width: parent.width - Style.space(28)
        spacing: Style.space(10)

        Item {
          width: parent.width
          implicitHeight: Math.max(draftHeader.implicitHeight, copyButton.implicitHeight)
          PlainText {
            id: draftHeader
            text: root.strings.t("thread.postDraft")
            font.family: root.fontFamily
            font.pixelSize: Style.font.subtitle
            font.bold: true
            color: Commons.Color.accent
            anchors.left: parent.left
            anchors.right: copyButton.left
            anchors.verticalCenter: parent.verticalCenter
            elide: Text.ElideRight
          }
          Ui.Button {
            id: copyButton
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            bordered: true
            enabled: root.draft !== "" && !liveClipboard.busy
            hasCursor: root.tabActive && root.cursorActive && root.cursorRow === root.draftRow
            horizontalPadding: Style.space(8)
            verticalPadding: Style.space(3)
            fontFamily: root.fontFamily
            fontSize: Style.font.caption
            foreground: root.foregroundColor
            accent: Commons.Color.accent
            text: root.strings.t(copied.running ? "thread.copied" : copyFailure.running ? "thread.copyFailed" : "thread.copy")
            onClicked: root.copyDraft()
            onHovered: function(on) {
              if (on && root.tabActive && root.draftRow >= 0) root.cursorFocused(root.draftRow, 0)
            }
          }
        }
        PlainText {
          width: parent.width
          text: root.draft
          color: root.foregroundColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.body
          lineHeight: 1.15
          wrapMode: Text.Wrap
        }
        Rectangle {
          width: parent.width
          height: 1
          color: Util.alpha(root.foregroundColor, 0.14)
        }
        PlainText {
          width: parent.width
          text: root.strings.t("thread.postHint")
          color: root.dimColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          wrapMode: Text.Wrap
        }
      }
    }

    // Compact Active-Jobs Glance Chip -> jumps directly to Activity tab
    Ui.BorderSurface {
      id: activeJobsGlanceChip
      visible: root.hasActiveJobs
      readonly property bool hot: activeJobsGlanceMouse.containsMouse
        || (root.tabActive && root.cursorActive && root.jobsGlanceRow >= 0 && root.cursorRow === root.jobsGlanceRow)
      width: parent.width
      implicitHeight: Math.max(activeJobsGlanceRow.implicitHeight, activeJobsGlanceChevron.implicitHeight) + Style.space(12) + borderTop + borderBottom
      radius: Style.cornerRadius
      color: activeJobsGlanceMouse.pressed
        ? Style.pressedFillFor(root.foregroundColor, Commons.Color.accent)
        : (hot ? Style.hoverFillFor(root.foregroundColor, Commons.Color.accent) : Style.normalFillFor(root.foregroundColor, Commons.Color.accent))
      borderSpec: Border.controlSpec(hot ? "hover-cursor" : "normal", root.foregroundColor, Commons.Color.accent)

      Behavior on color {
        ColorAnimation { duration: Style.duration(120) }
      }

      MouseArea {
        id: activeJobsGlanceMouse
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onEntered: {
          if (root.tabActive && root.jobsGlanceRow >= 0) {
            root.cursorFocused(root.jobsGlanceRow, 0)
          }
        }
        onClicked: root.selectTabRequested("activity")
      }

      Item {
        anchors.fill: parent
        anchors.leftMargin: activeJobsGlanceChip.borderLeft + Style.space(10)
        anchors.rightMargin: activeJobsGlanceChip.borderRight + Style.space(10)
        anchors.topMargin: activeJobsGlanceChip.borderTop + Style.space(6)
        anchors.bottomMargin: activeJobsGlanceChip.borderBottom + Style.space(6)

        Row {
          id: activeJobsGlanceRow
          anchors.left: parent.left
          anchors.right: activeJobsGlanceChevron.left
          anchors.rightMargin: Style.space(8)
          anchors.verticalCenter: parent.verticalCenter
          spacing: Style.space(7)
          clip: true

          Rectangle {
            id: activeJobsGlanceDot
            width: Style.space(6)
            height: Style.space(6)
            radius: width / 2
            color: Commons.Color.accent
            anchors.verticalCenter: parent.verticalCenter

            SequentialAnimation on opacity {
              running: root.hasActiveJobs && root.panelOpen && root.tabActive && !Style.reduceMotion
              loops: Animation.Infinite
              onRunningChanged: if (!running) activeJobsGlanceDot.opacity = 1.0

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
            width: Math.max(0, activeJobsGlanceRow.width - activeJobsGlanceDot.width - activeJobsGlanceRow.spacing)
            text: root.strings.tn(root.store && root.store.runtimeMode === "local" ? "now.continuingJobs" : "now.activeJobsGlance", root.activeJobs.length)
              .arg(Commons.I18n.formatNumber(root.activeJobs.length))
            color: root.foregroundColor
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
            font.bold: true
            elide: Text.ElideRight
            maximumLineCount: 1
            anchors.verticalCenter: parent.verticalCenter
          }
        }

        PlainText {
          id: activeJobsGlanceChevron
          anchors.right: parent.right
          anchors.verticalCenter: parent.verticalCenter
          text: "→"
          color: Commons.Color.accent
          font.family: root.fontFamily
          font.pixelSize: Style.font.bodySmall
          font.bold: true
        }
      }
    }

    // Idle guidance never writes over a question or invokes a command.
    Item {
      id: nowEmptyState
      visible: root.currentState === "idle" && !root.hasDrawerSurfaces && !root.hasActiveThread && !root.hasActiveJobs
        && (!desk.item || (!desk.item.expanded && !desk.item.canEdit && !desk.item.canReview))
      width: parent.width
      implicitHeight: nowEmptyCol.implicitHeight + Style.space(44)

      Column {
        id: nowEmptyCol
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.verticalCenter: parent.verticalCenter
        anchors.leftMargin: Style.space(16)
        anchors.rightMargin: Style.space(16)
        spacing: Style.space(10)

        Rectangle {
          width: Style.space(42)
          height: Style.space(42)
          radius: width / 2
          anchors.horizontalCenter: parent.horizontalCenter
          color: Util.alpha(Commons.Color.accent, 0.10)
          border.width: 1
          border.color: Util.alpha(Commons.Color.accent, 0.30)

          Row {
            anchors.centerIn: parent
            spacing: Style.space(3)
            Repeater {
              model: Model.asList([0.45, 0.90, 0.45])
              Rectangle {
                required property real modelData
                width: Math.max(2, Style.space(2.5))
                height: Math.round(Style.space(16) * modelData)
                radius: width / 2
                anchors.verticalCenter: parent.verticalCenter
                color: Util.alpha(Commons.Color.accent, 0.85)
              }
            }
          }
        }

        Column {
          width: parent.width
          spacing: Style.space(4)

          PlainText {
            width: parent.width
            text: {
              if (!root.wakeEnabled || !root.wakeAvailable) return root.strings.t("empty.recentTurns")
              if (!root.store.wakeFullAssistant) return root.strings.t("empty.wakeClock")
              var phrase = root.store ? root.store.wakePhrase : ""
              if (phrase === "hey_orca") return root.strings.t("empty.wakeOrca")
              if (phrase === "hey_jarvis") return root.strings.t("empty.wakeJarvis")
              return root.strings.t("empty.wake")
            }
            color: root.foregroundColor
            font.family: root.fontFamily
            font.pixelSize: Style.font.bodySmall
            horizontalAlignment: Text.AlignHCenter
            wrapMode: Text.WordWrap
          }

          PlainText {
            width: parent.width
            text: root.nowStatusWhisper()
            color: root.dimColor
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
            horizontalAlignment: Text.AlignHCenter
            elide: Text.ElideRight
            maximumLineCount: 1
          }
        }

        Column {
          id: examples
          width: parent.width
          visible: !!desk.item && !!desk.item.info && !!desk.item.mode && !desk.item.canRead
          spacing: Style.space(6)
          readonly property bool configured: !!desk.item && !!desk.item.info && !!desk.item.info.configured

          PlainText {
            width: parent.width
            visible: examples.configured
            text: root.strings.t(!desk.item || desk.item.mode === "hybrid" ? "desk.voiceHybrid"
                : desk.item.mode === "cloud" ? "desk.voiceCloud" : "desk.voiceLocal")
            color: root.dimColor
            font.family: root.fontFamily
            font.pixelSize: Style.font.bodySmall
            horizontalAlignment: Text.AlignHCenter
            wrapMode: Text.Wrap
          }

          Item { width: 1; height: Style.space(9) }
          PlainText {
            width: parent.width
            text: root.strings.t("desk.examples")
            color: root.dimColor
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
            wrapMode: Text.Wrap
          }
          Repeater {
            id: suggestions
            model: Model.asList(["desk.exampleTime", "desk.exampleTimer", "desk.exampleGuide",
              examples.configured ? "desk.exampleIdea" : "desk.exampleRecap"])
            Ui.Button {
              required property string modelData
              width: examples.width
              focusable: true
              bordered: true
              leftAlign: true
              horizontalPadding: Style.space(10)
              verticalPadding: Style.space(8)
              fontFamily: root.fontFamily
              fontSize: Style.font.bodySmall
              foreground: root.foregroundColor
              enabled: !!desk.item && desk.item.canSuggest
              opacity: enabled ? 1 : 0.5
              text: root.strings.t(modelData)
              Accessible.name: text
              onClicked: if (desk.item) desk.item.stageExample(text)
            }
          }
        }
      }
    }
  }
}
