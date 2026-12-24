import QtQuick
import Quickshell
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui
import "Model.js" as Model

// Activity tab for the Orca Drawer: delegated background jobs (with live elapsed
// timers, status/worktree pills, Open/Cancel via OrcaCtlRunner and auto-clearing
// inline error banners) and expandable recent turns (Copy, Ask Again, Flag Bad).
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

  readonly property var turns: store ? store.recentTurns : []
  readonly property var activeJobs: store ? store.activeJobs : []
  readonly property var recentJobs: store ? store.recentJobs : []
  readonly property var jobs: Model.combineJobs(activeJobs, recentJobs)
  readonly property bool hasJobs: jobs.length > 0
  readonly property bool hasActiveJobs: activeJobs.length > 0

  // Live clock for elapsed time on running jobs & cancelling deadline sweep.
  property double nowMs: Date.now()
  property string copiedTurnKey: ""
  property string expandedTurnKey: ""
  property var localFlaggedIds: ({})
  property var localCancellingIds: ({})
  readonly property bool hasCancellingIds: Object.keys(localCancellingIds).length > 0

  readonly property string openingJobId: openJobRunner.busy ? openJobRunner.activeKey : ""
  readonly property string openJobErrorText: openJobRunner.errorText
  readonly property string askingTurnKey: askAgainRunner.busy ? askAgainRunner.activeKey : ""
  readonly property string sentTurnKey: askAgainRunner.lastSucceededKey
  readonly property string turnActionErrorText: askAgainRunner.errorText

  implicitHeight: activityTabColumn.implicitHeight
  height: implicitHeight

  component InlineErrorBanner: Ui.BorderSurface {
    id: banner
    property string message: ""
    signal dismissed()

    visible: message !== ""
    implicitHeight: bannerRow.implicitHeight + Style.space(12) + borderTop + borderBottom
    radius: Style.cornerRadius
    color: Util.alpha(root.urgentColor, 0.12)
    borderSpec: Border.flat(Util.alpha(root.urgentColor, 0.55), 1)

    Item {
      id: bannerRow
      anchors.left: parent.left
      anchors.right: parent.right
      anchors.verticalCenter: parent.verticalCenter
      anchors.leftMargin: banner.borderLeft + Style.space(10)
      anchors.rightMargin: banner.borderRight + Style.space(6)
      implicitHeight: Math.max(bannerMsg.implicitHeight, bannerDismiss.implicitHeight)

      PlainText {
        id: bannerIcon
        anchors.left: parent.left
        anchors.top: parent.top
        anchors.topMargin: Style.space(1)
        text: "󰀪"
        color: root.urgentColor
        font.family: root.fontFamily
        font.pixelSize: Style.font.iconSmall
      }

      PlainText {
        id: bannerMsg
        anchors.left: bannerIcon.right
        anchors.leftMargin: Style.space(6)
        anchors.right: bannerDismiss.left
        anchors.rightMargin: Style.space(6)
        anchors.verticalCenter: parent.verticalCenter
        text: banner.message
        color: root.urgentColor
        font.family: root.fontFamily
        font.pixelSize: Style.font.caption
        font.bold: true
        wrapMode: Text.WordWrap
        maximumLineCount: 3
        elide: Text.ElideRight
      }

      Ui.PanelActionButton {
        id: bannerDismiss
        anchors.right: parent.right
        anchors.verticalCenter: parent.verticalCenter
        iconText: "󰅖"
        tooltipText: Model.sanitizeForSharedUi(root.strings.t("tooltip.dismiss"), 60)
        foreground: root.urgentColor
        hoverColor: root.foregroundColor
        fontFamily: root.fontFamily
        fontSize: Style.font.iconSmall
        onClicked: banner.dismissed()
      }
    }
  }

  OrcaCtlRunner {
    id: openJobRunner
    timeoutMs: 12000
    errorClearMs: 5000
    reportErrors: true
    errorFallbackTemplate: root.strings.t("job.openFailed")
    timeoutMessage: root.strings.t("job.openTimedOut")
    onSucceeded: root.closeRequested()
  }

  OrcaCtlRunner {
    id: askAgainRunner
    timeoutMs: 65000
    errorClearMs: 5000
    successHoldMs: 1800
    reportErrors: true
    errorFallbackTemplate: root.strings.t("turn.askFailed")
    timeoutMessage: root.strings.t("turn.askTimedOut")
  }

  OrcaCtlRunner {
    id: cancelJobRunner
    timeoutMs: 8000
    onFailed: function(key) {
      if (key !== "") root.clearCancellingId(key)
    }
    onTimedOut: function(key) {
      if (key !== "") root.clearCancellingId(key)
    }
  }

  // Combined 1s ticker: updates live elapsed clock while open with active jobs,
  // and sweeps expiring localCancellingIds entries.
  Timer {
    id: activityClockTimer
    interval: 1000
    repeat: true
    running: (root.panelOpen && root.hasActiveJobs) || root.hasCancellingIds
    onTriggered: {
      if (root.panelOpen && root.hasActiveJobs) {
        root.nowMs = Date.now()
      }
      if (root.hasCancellingIds) {
        root.pruneCancellingIds()
      }
    }
  }

  Timer {
    id: copiedResetTimer
    interval: 1500
    repeat: false
    onTriggered: root.copiedTurnKey = ""
  }

  onPanelOpenChanged: {
    expandedTurnKey = ""
    openJobRunner.clearError()
    askAgainRunner.clearError()
    if (panelOpen) {
      nowMs = Date.now()
      pruneCancellingIds()
    }
  }

  onActiveJobsChanged: pruneCancellingIds()

  function formatHarnessMode(job) {
    if (!job) return ""
    var harness = Model.formatHarnessName(job.harness)
    var mode = strings.t(Model.jobModeLabelKey(job.mode))
    return strings.t("job.harnessMode").arg(harness).arg(mode)
  }

  function formatJobDuration(job) {
    if (!job) return ""
    var isActive = Model.isJobActiveStatus(job.status)
    var ms = Model.computeJobElapsedMs(job, root.nowMs)
    var parts = Model.decomposeDuration(ms, isActive)
    if (!parts) return ""
    if (parts.kind === "ms") {
      return strings.t("unit.ms").arg(Commons.I18n.formatNumber(parts.primary))
    }
    if (parts.kind === "sec") {
      return strings.t("unit.sec").arg(Commons.I18n.formatNumber(parts.primary))
    }
    if (parts.kind === "minSec") {
      return strings.t("unit.minSec")
        .arg(Commons.I18n.formatNumber(parts.primary))
        .arg(Commons.I18n.formatNumber(parts.secondary))
    }
    return strings.t("unit.hrMin")
      .arg(Commons.I18n.formatNumber(parts.primary))
      .arg(Commons.I18n.formatNumber(parts.secondary))
  }

  function clearCancellingId(jobId) {
    if (!jobId || localCancellingIds[jobId] === undefined) return
    var next = ({})
    for (var k in localCancellingIds) {
      if (k !== jobId) next[k] = localCancellingIds[k]
    }
    localCancellingIds = next
  }

  function pruneCancellingIds() {
    var keys = Object.keys(localCancellingIds)
    if (keys.length === 0) return
    var activeMap = ({})
    for (var i = 0; i < activeJobs.length; i++) {
      if (activeJobs[i] && activeJobs[i].id) activeMap[activeJobs[i].id] = true
    }
    var now = Date.now()
    var next = ({})
    var changed = false
    for (var j = 0; j < keys.length; j++) {
      var id = keys[j]
      var deadline = Number(localCancellingIds[id]) || 0
      if (activeMap[id] && deadline > now) {
        next[id] = deadline
      } else {
        changed = true
      }
    }
    if (changed) localCancellingIds = next
  }

  function cancelJob(job) {
    if (!job || !Model.isSafeJobId(job.id)) return
    if (!Model.isJobActiveStatus(job.status)) return
    if (localCancellingIds[job.id] !== undefined) return
    var next = ({})
    for (var k in localCancellingIds) next[k] = localCancellingIds[k]
    next[job.id] = Date.now() + 6000
    localCancellingIds = next

    if (!cancelJobRunner.busy) {
      cancelJobRunner.runArgv(["orca-ctl", "job-cancel", job.id], job.id)
    } else {
      Util.execArgv(["orca-ctl", "job-cancel", job.id])
    }
  }

  function openJob(job) {
    if (!job || !Model.isSafeJobId(job.id)) return
    if (openJobRunner.busy) return
    openJobRunner.runArgv(["orca-ctl", "job-open", job.id], job.id)
  }

  function toggleTurnExpanded(turn, index) {
    if (!turn) return
    var key = Model.turnCardKey(turn, index)
    expandedTurnKey = (expandedTurnKey === key) ? "" : key
  }

  ClipboardWriter {
    id: clipboard
    onFinished: function(key, success) {
      if (success) {
        root.copiedTurnKey = key
        copiedResetTimer.restart()
      } else {
        askAgainRunner.showError(root.strings.t("thread.copyFailed"))
      }
    }
  }

  function copyTurnText(turn, index) {
    if (!turn || clipboard.busy) return
    copiedTurnKey = ""
    clipboard.copy(Model.copyTextForTurn(turn), Model.turnCardKey(turn, index))
  }

  function askTurnAgain(turn, index) {
    if (!turn || askAgainRunner.busy) return
    var replayText = Model.replayTranscriptForTurn(turn)
    var argv = Model.buildAskAgainArgv(replayText)
    if (!argv) {
      askAgainRunner.showError(root.strings.t("turn.askUnavailable"))
      return
    }
    askAgainRunner.runArgv(argv, Model.turnCardKey(turn, index))
  }

  function copyTurnAt(index) {
    if (index < 0 || index >= turns.length) return false
    copyTurnText(turns[index], index)
    return true
  }

  function askTurnAgainAt(index) {
    if (index < 0 || index >= turns.length) return false
    askTurnAgain(turns[index], index)
    return true
  }

  function flagTurnBad(turn) {
    if (!turn || !Model.isSafeTurnId(turn.id)) return
    if (isTurnFlagged(turn)) return
    Util.execArgv(["orca-ctl", "mark-bad", turn.id, "flagged from shell"])
    var next = ({})
    for (var k in localFlaggedIds) next[k] = localFlaggedIds[k]
    next[turn.id] = true
    localFlaggedIds = next
  }

  function isTurnFlagged(turn) {
    if (!turn) return false
    return turn.user_feedback === "bad" || (turn.id !== "" && localFlaggedIds[turn.id] === true)
  }

  function activateRow(row) {
    if (row >= 0 && row < jobs.length) {
      var job = jobs[row]
      if (job && Model.canOpenJob(job)) {
        openJob(job)
      }
      return
    }
    var idx = row - jobs.length
    if (idx >= 0 && idx < turns.length) {
      toggleTurnExpanded(turns[idx], idx)
    }
  }

  Column {
    id: activityTabColumn
    width: root.width
    spacing: Style.space(12)

    // Background Jobs Section (active + recent)
    Column {
      id: jobsColumn
      visible: root.hasJobs
      width: parent.width
      spacing: Style.space(8)

      Item {
        width: parent.width
        implicitHeight: Math.max(jobsHeader.implicitHeight, jobsCountText.implicitHeight)

        Ui.PanelSectionHeader {
          id: jobsHeader
          text: root.strings.t("section.jobs")
          foreground: root.foregroundColor
          fontFamily: root.fontFamily
          anchors.left: parent.left
          anchors.verticalCenter: parent.verticalCenter
        }

        PlainText {
          id: jobsCountText
          text: root.hasActiveJobs
            ? root.strings.tn("label.activeJobCount", root.activeJobs.length)
                .arg(Commons.I18n.formatNumber(root.activeJobs.length))
            : root.strings.tn("label.jobCount", root.jobs.length)
                .arg(Commons.I18n.formatNumber(root.jobs.length))
          color: root.hasActiveJobs ? Commons.Color.accent : root.dimColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          font.bold: root.hasActiveJobs
          anchors.right: parent.right
          anchors.verticalCenter: parent.verticalCenter
        }
      }

      // Inline error banner when `orca-ctl job-open` fails (auto-clears after 5s)
      InlineErrorBanner {
        id: openJobErrorBanner
        width: parent.width
        message: root.openJobErrorText
        onDismissed: openJobRunner.clearError()
      }

      Repeater {
        model: Model.asList(root.jobs)

        Ui.CursorSurface {
          id: jobCard
          required property var modelData
          required property int index

          readonly property var job: modelData
          readonly property bool isActive: Model.isJobActiveStatus(job.status)
          readonly property bool isRunning: job.status === "running"
          readonly property bool isCompleted: job.status === "completed"
          readonly property bool isFailed: job.status === "failed"
          readonly property bool isCancelled: job.status === "cancelled"
          readonly property bool safeId: Model.isSafeJobId(job.id)
          readonly property bool hasConversation: Model.isSafeConversationId(job.conversation_id)
          readonly property bool canOpen: safeId
          readonly property bool isOpening: safeId && root.openingJobId === job.id
          readonly property bool isCancelling: safeId && root.localCancellingIds[job.id] !== undefined
          readonly property string durationText: root.formatJobDuration(job)
          readonly property string harnessModeText: root.formatHarnessMode(job)
          readonly property string outcomeLine: {
            if (isFailed) {
              return job.error_text !== "" ? job.error_text : job.summary
            }
            return job.summary
          }

          width: jobsColumn.width
          implicitHeight: jobCol.implicitHeight + Style.space(16)
          bordered: true
          foreground: root.foregroundColor
          accent: isFailed ? root.urgentColor : Commons.Color.accent
          hasCursor: root.tabActive && root.cursorActive && root.cursorRow === index

          MouseArea {
            anchors.fill: parent
            hoverEnabled: true
            acceptedButtons: Qt.NoButton
            onEntered: {
              if (root.tabActive) {
                root.cursorFocused(jobCard.index, 0)
              }
            }
          }

          Column {
            id: jobCol
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            anchors.leftMargin: Style.space(10)
            anchors.rightMargin: Style.space(10)
            spacing: Style.space(5)

            // Row 1: status pill + harness/mode pill + duration | Open / Cancel buttons
            Item {
              width: parent.width
              implicitHeight: Math.max(jobMetaRow.implicitHeight, jobActionsRow.implicitHeight)

              Row {
                id: jobMetaRow
                anchors.left: parent.left
                anchors.right: jobActionsRow.left
                anchors.rightMargin: Style.space(6)
                anchors.verticalCenter: parent.verticalCenter
                spacing: Style.space(6)
                clip: true

                // Status pill
                Rectangle {
                  radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
                  color: jobCard.isFailed
                    ? Util.alpha(root.urgentColor, 0.16)
                    : (jobCard.isActive
                      ? Util.alpha(Commons.Color.accent, 0.18)
                      : (jobCard.isCompleted
                        ? Util.alpha(Commons.Color.accent, 0.12)
                        : Util.alpha(root.foregroundColor, 0.08)))
                  border.width: 1
                  border.color: jobCard.isFailed
                    ? Util.alpha(root.urgentColor, 0.45)
                    : (jobCard.isActive
                      ? Util.alpha(Commons.Color.accent, 0.50)
                      : (jobCard.isCompleted
                        ? Util.alpha(Commons.Color.accent, 0.36)
                        : Util.alpha(root.foregroundColor, 0.20)))
                  implicitWidth: statusPillRow.implicitWidth + Style.space(10)
                  implicitHeight: statusPillRow.implicitHeight + Style.space(4)
                  anchors.verticalCenter: parent.verticalCenter

                  Row {
                    id: statusPillRow
                    anchors.centerIn: parent
                    spacing: Style.space(4)

                    Rectangle {
                      id: liveDot
                      visible: jobCard.isActive
                      width: Style.space(5)
                      height: Style.space(5)
                      radius: width / 2
                      color: Commons.Color.accent
                      anchors.verticalCenter: parent.verticalCenter

                      SequentialAnimation on opacity {
                        running: jobCard.isRunning && root.panelOpen && root.tabActive && !Style.reduceMotion
                        loops: Animation.Infinite
                        onRunningChanged: if (!running) liveDot.opacity = 1.0

                        NumberAnimation {
                          from: 0.45
                          to: 1.0
                          duration: Style.duration(800)
                          easing.type: Easing.OutCubic
                        }
                        NumberAnimation {
                          from: 1.0
                          to: 0.45
                          duration: Style.duration(800)
                          easing.type: Easing.OutCubic
                        }
                      }
                    }

                    PlainText {
                      text: root.strings.t(Model.jobStatusLabelKey(jobCard.job.status))
                      color: jobCard.isFailed
                        ? root.urgentColor
                        : ((jobCard.isActive || jobCard.isCompleted) ? Commons.Color.accent : root.dimColor)
                      font.family: root.fontFamily
                      font.pixelSize: Style.font.caption
                      font.bold: true
                      anchors.verticalCenter: parent.verticalCenter
                    }
                  }
                }

                // Harness · mode pill (e.g. "AGY · plan" or "AGY · edit")
                Rectangle {
                  visible: jobCard.harnessModeText !== ""
                  radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
                  color: Util.alpha(root.foregroundColor, 0.08)
                  border.width: 1
                  border.color: Util.alpha(root.foregroundColor, 0.20)
                  implicitWidth: harnessModeLabel.implicitWidth + Style.space(8)
                  implicitHeight: harnessModeLabel.implicitHeight + Style.space(4)
                  anchors.verticalCenter: parent.verticalCenter

                  PlainText {
                    id: harnessModeLabel
                    anchors.centerIn: parent
                    text: jobCard.harnessModeText
                    color: root.foregroundColor
                    font.family: root.fontFamily
                    font.pixelSize: Style.font.caption
                  }
                }

                // Worktree review / applied / discarded pill
                Rectangle {
                  readonly property string wtKey: Model.worktreeStateLabelKey(jobCard.job.worktree_state)
                  readonly property bool isPendingReview: jobCard.job.worktree_state === "pending_review"
                  visible: wtKey !== ""
                  radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
                  color: isPendingReview
                    ? Util.alpha(root.mediumRiskColor, 0.16)
                    : Util.alpha(root.foregroundColor, 0.08)
                  border.width: 1
                  border.color: isPendingReview
                    ? Util.alpha(root.mediumRiskColor, 0.48)
                    : Util.alpha(root.foregroundColor, 0.20)
                  implicitWidth: wtLabel.implicitWidth + Style.space(8)
                  implicitHeight: wtLabel.implicitHeight + Style.space(4)
                  anchors.verticalCenter: parent.verticalCenter

                  PlainText {
                    id: wtLabel
                    anchors.centerIn: parent
                    text: parent.wtKey !== "" ? root.strings.t(parent.wtKey) : ""
                    color: parent.isPendingReview ? root.mediumRiskColor : root.dimColor
                    font.family: root.fontFamily
                    font.pixelSize: Style.font.caption
                    font.bold: parent.isPendingReview
                  }
                }

                // Elapsed / duration
                PlainText {
                  visible: jobCard.durationText !== ""
                  text: jobCard.durationText
                  color: root.dimColor
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  anchors.verticalCenter: parent.verticalCenter
                }
              }

              Row {
                id: jobActionsRow
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                spacing: Style.space(4)

                Ui.Button {
                  visible: jobCard.canOpen
                  bordered: true
                  enabled: root.openingJobId === ""
                  selected: jobCard.isOpening
                  opacity: jobCard.isOpening ? 0.80 : (root.openingJobId !== "" ? 0.45 : 1.0)
                  horizontalPadding: Style.space(7)
                  verticalPadding: Style.space(2)
                  fontSize: Style.font.caption
                  iconSize: Style.font.iconSmall
                  fontFamily: root.fontFamily
                  foreground: jobCard.isOpening ? Commons.Color.accent : root.foregroundColor
                  accent: Commons.Color.accent
                  iconText: "󰆍"
                  text: jobCard.isOpening
                    ? root.strings.t("job.action.opening")
                    : root.strings.t(Model.jobOpenActionLabelKey(jobCard.job))
                  tooltipText: Model.sanitizeForSharedUi(
                    jobCard.hasConversation
                      ? (jobCard.isActive
                        ? root.strings.t("tooltip.jobTakeOver")
                        : root.strings.t("tooltip.jobOpen"))
                      : (jobCard.isActive
                        ? root.strings.t("tooltip.jobOpenFolderStarting")
                        : root.strings.t("tooltip.jobOpenFolder")),
                    120
                  )
                  onClicked: root.openJob(jobCard.job)
                }

                Ui.Button {
                  visible: jobCard.isActive && jobCard.safeId
                  bordered: true
                  enabled: !jobCard.isCancelling
                  opacity: jobCard.isCancelling ? 0.45 : 1.0
                  horizontalPadding: Style.space(7)
                  verticalPadding: Style.space(2)
                  fontSize: Style.font.caption
                  iconSize: Style.font.iconSmall
                  fontFamily: root.fontFamily
                  foreground: root.urgentColor
                  accent: root.urgentColor
                  iconText: "󰜺"
                  text: root.strings.t("job.action.cancel")
                  tooltipText: Model.sanitizeForSharedUi(root.strings.t("tooltip.jobCancel"), 120)
                  onClicked: root.cancelJob(jobCard.job)
                }
              }
            }

            // Row 2: Title / short goal
            PlainText {
              width: parent.width
              text: jobCard.job.title !== "" ? jobCard.job.title : root.strings.t("job.untitled")
              color: root.foregroundColor
              font.family: root.fontFamily
              font.pixelSize: Style.font.bodySmall
              font.bold: true
              wrapMode: Text.WordWrap
              maximumLineCount: 2
              elide: Text.ElideRight
            }

            // Row 3a: Live step while queued/running
            PlainText {
              visible: jobCard.isActive
              width: parent.width
              text: jobCard.job.current_step !== ""
                ? ("› " + jobCard.job.current_step)
                : root.strings.t("job.step.starting")
              color: jobCard.job.current_step !== "" ? Commons.Color.accent : root.dimColor
              font.family: root.fontFamily
              font.pixelSize: Style.font.caption
              maximumLineCount: 1
              elide: Text.ElideRight
            }

            // Row 3b: Summary or error line when finished / failed / cancelled
            PlainText {
              visible: !jobCard.isActive && jobCard.outcomeLine !== ""
              width: parent.width
              text: jobCard.outcomeLine
              color: jobCard.isFailed ? Util.alpha(root.urgentColor, 0.92) : Util.alpha(root.foregroundColor, 0.78)
              font.family: root.fontFamily
              font.pixelSize: Style.font.bodySmall
              wrapMode: Text.WordWrap
              maximumLineCount: 2
              elide: Text.ElideRight
            }
          }
        }
      }
    }

    Ui.PanelSeparator {
      visible: root.hasJobs && (root.turns.length > 0 || root.turnActionErrorText !== "")
      foreground: root.foregroundColor
    }

    // Recent Turns Section
    Column {
      id: turnsColumn
      visible: root.turns.length > 0 || root.turnActionErrorText !== ""
      width: parent.width
      spacing: Style.space(8)

      Item {
        width: parent.width
        implicitHeight: Math.max(turnsHeader.implicitHeight, turnsCountText.implicitHeight)

        Ui.PanelSectionHeader {
          id: turnsHeader
          text: root.strings.t("section.recentTurns")
          foreground: root.foregroundColor
          fontFamily: root.fontFamily
          anchors.left: parent.left
          anchors.verticalCenter: parent.verticalCenter
        }

        PlainText {
          id: turnsCountText
          text: root.strings.tn("label.turnCount", root.turns.length)
            .arg(Commons.I18n.formatNumber(root.turns.length))
          color: root.dimColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          anchors.right: parent.right
          anchors.verticalCenter: parent.verticalCenter
        }
      }

      // Inline error banner when "Ask Again" fails (auto-clears after 5s)
      InlineErrorBanner {
        id: turnActionErrorBanner
        width: parent.width
        message: root.turnActionErrorText
        onDismissed: askAgainRunner.clearError()
      }

      // Turn cards (up to 8, newest-first; click to expand/collapse full reply)
      Repeater {
        model: Model.asList(root.turns)

        Ui.CursorSurface {
          id: turnCard
          required property var modelData
          required property int index

          readonly property var turn: modelData
          readonly property string cardKey: Model.turnCardKey(turn, index)
          readonly property bool isExpanded: root.expandedTurnKey !== "" && root.expandedTurnKey === cardKey
          readonly property bool isLocal: turn.locality === "local"
          readonly property bool isCloud: turn.locality === "cloud"
          readonly property bool isTurnCancelled: turn.route === "cancelled"
          readonly property bool isTurnError: turn.route === "error" || (!turn.ok && !isTurnCancelled)
          readonly property bool isFlagged: root.isTurnFlagged(turn)
          readonly property bool isCopied: root.copiedTurnKey !== "" && root.copiedTurnKey === cardKey
          readonly property bool isAsking: root.askingTurnKey !== "" && root.askingTurnKey === cardKey
          readonly property bool isSent: root.sentTurnKey !== "" && root.sentTurnKey === cardKey
          readonly property bool canCopy: Model.copyTextForTurn(turn) !== ""
          readonly property bool canAskAgain: Model.canAskTurnAgain(turn)
          readonly property var toolList: Model.asList(turn.tool_names)
          readonly property string routeBadgeText: {
            if (isLocal) return root.strings.t("badge.localT0")
            if (isCloud) return root.strings.t("badge.cloud")
            if (isTurnCancelled) return root.strings.t("badge.cancelled")
            if (isTurnError) return root.strings.t("badge.error")
            return ""
          }
          readonly property var displayLatencyMs: turn.ttfa_ms !== null && turn.ttfa_ms !== undefined
            ? turn.ttfa_ms
            : turn.total_ms
          readonly property string latencyText: displayLatencyMs !== null && displayLatencyMs !== undefined
            ? root.strings.t("unit.ms").arg(Commons.I18n.formatNumber(displayLatencyMs))
            : ""
          readonly property string timeText: Model.formatTurnTime(turn.ts_utc, Qt.locale(Commons.I18n.formatLocale))

          width: turnsColumn.width
          implicitHeight: turnColumn.implicitHeight + Style.space(16)
          bordered: true
          current: turnCard.isExpanded
          foreground: root.foregroundColor
          accent: Commons.Color.accent
          hasCursor: root.tabActive && root.cursorActive && root.cursorRow === (root.jobs.length + index)

          MouseArea {
            anchors.fill: parent
            hoverEnabled: true
            cursorShape: Qt.PointingHandCursor
            onEntered: {
              if (root.tabActive) {
                root.cursorFocused(root.jobs.length + turnCard.index, 0)
              }
            }
            onClicked: root.toggleTurnExpanded(turnCard.turn, turnCard.index)
          }

          Column {
            id: turnColumn
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            anchors.leftMargin: Style.space(10)
            anchors.rightMargin: Style.space(10)
            spacing: Style.space(5)

            // Metadata + inline action buttons
            Item {
              width: parent.width
              implicitHeight: Math.max(metaRow.implicitHeight, turnActions.implicitHeight)

              Row {
                id: metaRow
                anchors.left: parent.left
                anchors.right: turnActions.left
                anchors.rightMargin: Style.space(6)
                anchors.verticalCenter: parent.verticalCenter
                spacing: Style.space(6)
                clip: true

                // Local T0 / Cloud / Error badge
                Rectangle {
                  visible: turnCard.routeBadgeText !== ""
                  radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
                  color: turnCard.isTurnError
                    ? Util.alpha(root.urgentColor, 0.16)
                    : (turnCard.isLocal ? Util.alpha(Commons.Color.accent, 0.16) : Util.alpha(root.foregroundColor, 0.08))
                  border.width: 1
                  border.color: turnCard.isTurnError
                    ? Util.alpha(root.urgentColor, 0.45)
                    : (turnCard.isLocal ? Util.alpha(Commons.Color.accent, 0.45) : Util.alpha(root.foregroundColor, 0.20))
                  implicitWidth: badgeText.implicitWidth + Style.space(8)
                  implicitHeight: badgeText.implicitHeight + Style.space(3)
                  anchors.verticalCenter: parent.verticalCenter

                  PlainText {
                    id: badgeText
                    anchors.centerIn: parent
                    text: turnCard.routeBadgeText
                    color: turnCard.isTurnError
                      ? root.urgentColor
                      : (turnCard.isLocal ? Commons.Color.accent : root.foregroundColor)
                    font.family: root.fontFamily
                    font.pixelSize: Style.font.caption
                    font.bold: true
                  }
                }

                // Latency badge
                PlainText {
                  visible: turnCard.latencyText !== ""
                  text: turnCard.latencyText
                  color: root.dimColor
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  anchors.verticalCenter: parent.verticalCenter
                }

                // Timestamp
                PlainText {
                  visible: turnCard.timeText !== ""
                  text: turnCard.timeText
                  color: Util.alpha(root.foregroundColor, 0.48)
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  anchors.verticalCenter: parent.verticalCenter
                }

                // Copied confirmation pill
                PlainText {
                  visible: turnCard.isCopied
                  text: root.strings.t("badge.copied")
                  color: Commons.Color.accent
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  font.bold: true
                  anchors.verticalCenter: parent.verticalCenter
                }

                // Ask-Again sent confirmation pill
                PlainText {
                  visible: !turnCard.isCopied && turnCard.isSent
                  text: root.strings.t("turn.badge.sent")
                  color: Commons.Color.accent
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  font.bold: true
                  anchors.verticalCenter: parent.verticalCenter
                }
              }

              Row {
                id: turnActions
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                spacing: Style.space(2)

                Ui.PanelActionButton {
                  iconText: turnCard.isCopied ? "󰄬" : "󰆏"
                  tooltipText: Model.sanitizeForSharedUi(
                    turnCard.isCopied ? root.strings.t("tooltip.copied") : root.strings.t("tooltip.copyReply"),
                    80
                  )
                  foreground: turnCard.isCopied ? Commons.Color.accent : root.dimColor
                  hoverColor: root.foregroundColor
                  fontFamily: root.fontFamily
                  fontSize: Style.font.iconSmall
                  enabled: turnCard.canCopy
                  onClicked: root.copyTurnText(turnCard.turn, turnCard.index)
                }

                Ui.PanelActionButton {
                  iconText: "󰈻"
                  tooltipText: Model.sanitizeForSharedUi(
                    turnCard.isFlagged ? root.strings.t("tooltip.flagged") : root.strings.t("tooltip.flagBad"),
                    80
                  )
                  foreground: turnCard.isFlagged ? root.urgentColor : root.dimColor
                  hoverColor: root.urgentColor
                  fontFamily: root.fontFamily
                  fontSize: Style.font.iconSmall
                  enabled: Model.isSafeTurnId(turnCard.turn.id) && !turnCard.isFlagged
                  onClicked: root.flagTurnBad(turnCard.turn)
                }

                Ui.PanelActionButton {
                  iconText: turnCard.isExpanded ? "󰅃" : "󰅀"
                  tooltipText: Model.sanitizeForSharedUi(
                    turnCard.isExpanded ? root.strings.t("tooltip.collapseTurn") : root.strings.t("tooltip.expandTurn"),
                    80
                  )
                  foreground: turnCard.isExpanded ? Commons.Color.accent : root.dimColor
                  hoverColor: root.foregroundColor
                  fontFamily: root.fontFamily
                  fontSize: Style.font.iconSmall
                  onClicked: root.toggleTurnExpanded(turnCard.turn, turnCard.index)
                }
              }
            }

            // User transcript (full when expanded, 2-line preview when collapsed)
            PlainText {
              visible: turnCard.turn.transcript !== ""
              width: parent.width
              text: "› " + (turnCard.isExpanded && turnCard.turn.full_transcript !== ""
                ? turnCard.turn.full_transcript
                : turnCard.turn.transcript)
              color: root.foregroundColor
              font.family: root.fontFamily
              font.pixelSize: Style.font.bodySmall
              font.bold: true
              wrapMode: Text.WordWrap
              maximumLineCount: turnCard.isExpanded ? 1000 : 2
              elide: turnCard.isExpanded ? Text.ElideNone : Text.ElideRight
            }

            // Assistant reply (full when expanded, 3-line preview when collapsed)
            PlainText {
              visible: turnCard.turn.reply !== ""
              width: parent.width
              text: turnCard.turn.reply
              color: turnCard.isExpanded ? Util.alpha(root.foregroundColor, 0.92) : Util.alpha(root.foregroundColor, 0.78)
              font.family: root.fontFamily
              font.pixelSize: Style.font.bodySmall
              wrapMode: Text.WordWrap
              maximumLineCount: turnCard.isExpanded ? 1000 : 3
              elide: turnCard.isExpanded ? Text.ElideNone : Text.ElideRight
            }

            // Tool tags + flagged badge
            Flow {
              visible: turnCard.toolList.length > 0 || turnCard.isFlagged
              width: parent.width
              spacing: Style.space(5)

              Repeater {
                model: turnCard.toolList

                Rectangle {
                  required property string modelData
                  radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
                  color: Util.alpha(root.foregroundColor, 0.07)
                  border.width: 1
                  border.color: Util.alpha(root.foregroundColor, 0.16)
                  implicitWidth: toolTagText.implicitWidth + Style.space(8)
                  implicitHeight: toolTagText.implicitHeight + Style.space(3)

                  PlainText {
                    id: toolTagText
                    anchors.centerIn: parent
                    text: modelData
                    color: root.dimColor
                    font.family: root.fontFamily
                    font.pixelSize: Style.font.caption
                  }
                }
              }

              Rectangle {
                visible: turnCard.isFlagged
                radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
                color: Util.alpha(root.urgentColor, 0.14)
                border.width: 1
                border.color: Util.alpha(root.urgentColor, 0.40)
                implicitWidth: flaggedTagText.implicitWidth + Style.space(8)
                implicitHeight: flaggedTagText.implicitHeight + Style.space(3)

                PlainText {
                  id: flaggedTagText
                  anchors.centerIn: parent
                  text: root.strings.t("badge.flagged")
                  color: root.urgentColor
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  font.bold: true
                }
              }
            }

            // Expanded inline actions: Copy + Ask Again + subtle keyboard shortcut hint
            Item {
              id: expandedTurnActions
              visible: turnCard.isExpanded
              width: parent.width
              implicitHeight: Math.max(expandedTurnButtonsRow.implicitHeight, expandedTurnKeyHint.implicitHeight) + Style.space(2)

              Row {
                id: expandedTurnButtonsRow
                anchors.left: parent.left
                anchors.bottom: parent.bottom
                spacing: Style.space(6)

                Ui.Button {
                  visible: turnCard.canCopy
                  bordered: true
                  selected: turnCard.isCopied
                  horizontalPadding: Style.space(8)
                  verticalPadding: Style.space(3)
                  fontSize: Style.font.caption
                  iconSize: Style.font.iconSmall
                  fontFamily: root.fontFamily
                  foreground: turnCard.isCopied ? Commons.Color.accent : root.foregroundColor
                  accent: Commons.Color.accent
                  iconText: turnCard.isCopied ? "󰄬" : "󰆏"
                  text: turnCard.isCopied
                    ? root.strings.t("badge.copied")
                    : root.strings.t("turn.action.copy")
                  tooltipText: Model.sanitizeForSharedUi(
                    turnCard.isCopied ? root.strings.t("tooltip.copied") : root.strings.t("tooltip.copyReply"),
                    80
                  )
                  onClicked: root.copyTurnText(turnCard.turn, turnCard.index)
                }

                Ui.Button {
                  visible: turnCard.turn.transcript !== ""
                  bordered: true
                  enabled: turnCard.canAskAgain && root.askingTurnKey === ""
                  selected: turnCard.isAsking || turnCard.isSent
                  opacity: turnCard.isAsking ? 0.78 : ((!turnCard.canAskAgain || root.askingTurnKey !== "") ? 0.45 : 1.0)
                  horizontalPadding: Style.space(8)
                  verticalPadding: Style.space(3)
                  fontSize: Style.font.caption
                  iconSize: Style.font.iconSmall
                  fontFamily: root.fontFamily
                  foreground: (turnCard.isAsking || turnCard.isSent) ? Commons.Color.accent : root.foregroundColor
                  accent: Commons.Color.accent
                  iconText: turnCard.isSent ? "󰄬" : "󰑐"
                  text: turnCard.isAsking
                    ? root.strings.t("turn.action.asking")
                    : (turnCard.isSent ? root.strings.t("turn.badge.sent") : root.strings.t("turn.action.askAgain"))
                  tooltipText: Model.sanitizeForSharedUi(
                    turnCard.canAskAgain
                      ? root.strings.t("tooltip.askAgain")
                      : root.strings.t("tooltip.askAgainUnavailable"),
                    120
                  )
                  onClicked: root.askTurnAgain(turnCard.turn, turnCard.index)
                }
              }

              PlainText {
                id: expandedTurnKeyHint
                visible: turnCard.canCopy || turnCard.canAskAgain
                anchors.right: parent.right
                anchors.left: expandedTurnButtonsRow.right
                anchors.leftMargin: Style.space(8)
                anchors.verticalCenter: expandedTurnButtonsRow.verticalCenter
                horizontalAlignment: Text.AlignRight
                elide: Text.ElideRight
                text: turnCard.canAskAgain
                  ? root.strings.t("turn.hint.keys")
                  : root.strings.t("turn.hint.copyOnly")
                color: Util.alpha(root.foregroundColor, 0.45)
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
              }
            }
          }
        }
      }
    }

    // Clean Activity Empty State when neither jobs nor turns exist
    Ui.BorderSurface {
      id: activityEmptyState
      visible: !root.hasJobs && root.turns.length === 0 && root.turnActionErrorText === ""
      width: parent.width
      implicitHeight: activityEmptyCol.implicitHeight + Style.space(28) + borderTop + borderBottom
      radius: Style.cornerRadius
      color: Style.normalFillFor(root.foregroundColor, Commons.Color.accent)
      borderSpec: Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)

      Column {
        id: activityEmptyCol
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.verticalCenter: parent.verticalCenter
        anchors.leftMargin: activityEmptyState.borderLeft + Style.space(14)
        anchors.rightMargin: activityEmptyState.borderRight + Style.space(14)
        spacing: Style.space(4)

        PlainText {
          width: parent.width
          text: root.strings.t("empty.activity")
          color: root.foregroundColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.bodySmall
          font.bold: true
          horizontalAlignment: Text.AlignHCenter
          wrapMode: Text.WordWrap
        }

        PlainText {
          width: parent.width
          text: root.strings.t("empty.recentTurns")
          color: root.dimColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          horizontalAlignment: Text.AlignHCenter
          wrapMode: Text.WordWrap
        }
      }
    }
  }
}
