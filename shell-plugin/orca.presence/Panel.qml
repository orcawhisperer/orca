import QtQuick
import QtQuick.Controls
import Quickshell
import Quickshell.Io
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui
import "Model.js" as Model

// Orca Drawer built on Omarchy's KeyboardPanel.
// Shows live engine status, latency/routing metrics, quick voice controls,
// live & recent background delegated jobs, and the recent turns feed.
Ui.KeyboardPanel {
  id: root

  required property var store
  required property var strings
  property var hostPanel: null

  readonly property color foregroundColor: bar ? bar.foreground : Commons.Color.foreground
  readonly property color urgentColor: bar ? bar.urgent : Commons.Color.urgent
  readonly property color dimColor: Qt.darker(foregroundColor, 1.4)
  readonly property string fontFamily: bar && bar.fontFamily ? bar.fontFamily : Style.font.family

  readonly property string currentState: store ? store.state : "idle"
  readonly property bool isListening: currentState === "listening"
  readonly property bool isBusy: store ? store.busy : false
  readonly property bool isJobDone: currentState === "job_done"
  readonly property bool isJobAnnouncementError: isJobDone && !!store && !!store.jobAnnouncement && store.jobAnnouncement.status === "failed"
  readonly property bool isError: currentState === "error" || isJobAnnouncementError
  readonly property bool wakeEnabled: store ? store.wakeEnabled : false
  readonly property bool wakeAvailable: store ? store.wakeAvailable : false
  readonly property var turns: store ? store.recentTurns : []
  readonly property var activeJobs: store ? store.activeJobs : []
  readonly property var recentJobs: store ? store.recentJobs : []
  readonly property var jobs: Model.combineJobs(activeJobs, recentJobs)
  readonly property bool hasJobs: jobs.length > 0
  readonly property bool hasActiveJobs: activeJobs.length > 0
  readonly property var drawerSurfaces: store ? store.drawerSurfaces : []
  readonly property bool hasDrawerSurfaces: drawerSurfaces.length > 0
  readonly property var usageSummary: store ? store.usageSummary : Model.defaultUsageSummary()
  readonly property bool hasUsageSummary: !!store && (
    store.stateLoaded
    || (!!usageSummary && (usageSummary.today_turns > 0 || usageSummary.today_tokens > 0 || usageSummary.active_timers > 0))
  )
  readonly property int activeTimersCount: usageSummary ? usageSummary.active_timers : 0
  readonly property int activeThreadTurns: store ? store.activeThreadTurns : 0
  readonly property bool hasActiveThread: activeThreadTurns > 0
  readonly property var discourseMode: store ? store.discourseMode : null
  readonly property bool browserConnected: store ? store.browserConnected : false
  readonly property string browserActivity: store ? store.browserActivity : ""
  readonly property bool isBrowserActive: store ? store.browserActive : false
  readonly property bool conversationMode: store ? store.conversationMode : false
  readonly property bool duplexBargeInArmed: store ? store.duplexBargeInArmed : false
  readonly property bool awaitingFollowup: store ? store.awaitingFollowup : false
  readonly property string discourseModeLabel: {
    var key = Model.discourseModeLabelKey(discourseMode)
    return key !== "" ? strings.t(key) : ""
  }
  readonly property color mediumRiskColor: Qt.rgba(
    (Commons.Color.accent.r + urgentColor.r) * 0.5,
    (Commons.Color.accent.g + urgentColor.g) * 0.5,
    (Commons.Color.accent.b + urgentColor.b) * 0.5,
    1.0
  )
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

  function surfaceRiskColor(risk) {
    if (risk === "high") return urgentColor
    if (risk === "medium") return mediumRiskColor
    return Commons.Color.accent
  }

  function surfaceCategoryGlyph(category) {
    return Model.a2uiCategoryGlyph(category)
  }

  function formatUsageTodaySummary() {
    var summary = root.usageSummary || Model.defaultUsageSummary()
    var turns = summary.today_turns || 0
    var localPct = summary.today_local_pct || 0
    var costText = Model.formatUsdCost(summary.today_est_cost_usd)
    return strings.tn("usage.todaySummary", turns)
      .arg(Commons.I18n.formatNumber(turns))
      .arg(Commons.I18n.formatNumber(localPct))
      .arg(costText)
  }

  // Live clock for elapsed time on running jobs (active ONLY while open + jobs running).
  property double nowMs: Date.now()

  // Keyboard cursor over interactive rows:
  // row 0 = action buttons (col 0: listen, col 1: cancel, col 2: wake, col 3: conversation)
  // row 1..jobs.length = job cards (Enter opens terminal session or project folder)
  // row (jobs.length + 1)..(jobs.length + turns.length) = recent turn cards (Enter expands/collapses reply)
  property bool cursorActive: false
  property int cursorRow: 0
  property int cursorCol: 0

  // Brief confirmation state after copying a turn reply, flagging a turn, cancelling/opening a job,
  // or expanding/re-asking a recent turn.
  property string copiedTurnKey: ""
  property string expandedTurnKey: ""
  property string askingTurnKey: ""
  property string sentTurnKey: ""
  property string turnActionErrorText: ""
  property string askAgainStderrBuf: ""
  property string askAgainStdoutBuf: ""
  property bool askAgainLastFailed: false
  property bool askAgainTimedOut: false
  property int askAgainLastExitCode: 0
  property string openingJobId: ""
  property string openJobErrorText: ""
  property string openJobStderrBuf: ""
  property string openJobStdoutBuf: ""
  property bool openJobLastFailed: false
  property bool openJobTimedOut: false
  property int openJobLastExitCode: 0
  property var localFlaggedIds: ({})
  property var localCancellingIds: ({})
  readonly property bool hasCancellingIds: Object.keys(localCancellingIds).length > 0
  property string uiActionSurfaceId: ""
  property string uiActionActionId: ""
  property string uiActionNonce: ""
  property bool resettingTopic: false
  property bool requestingUsageCard: false
  property var _registeredStore: null

  function syncPanelOpenToStore() {
    var target = open ? store : null
    if (_registeredStore === target) return
    if (_registeredStore && typeof _registeredStore.registerPanelOpen === "function") {
      _registeredStore.registerPanelOpen(false)
    }
    _registeredStore = target
    if (_registeredStore && typeof _registeredStore.registerPanelOpen === "function") {
      _registeredStore.registerPanelOpen(true)
    }
  }

  function isSurfaceActionBusy(surface) {
    if (!surface || uiActionSurfaceId === "") return false
    return surface.surface_id === uiActionSurfaceId && surface.nonce === uiActionNonce
  }

  function pendingSurfaceActionId(surface) {
    return isSurfaceActionBusy(surface) ? uiActionActionId : ""
  }

  function clearUiActionState() {
    uiActionSurfaceId = ""
    uiActionActionId = ""
    uiActionNonce = ""
    uiActionTimeoutTimer.stop()
    uiActionSuccessResetTimer.stop()
  }

  function dispatchSurfaceAction(surfaceId, actionId, nonce) {
    if (uiActionProcess.running) return false
    if (!Model.isSafeSurfaceId(surfaceId) || !Model.isSafeActionId(actionId) || !Model.isSafeNonce(nonce)) {
      return false
    }
    var argv = Model.buildUiActionArgv(surfaceId, actionId, nonce)
    if (!argv) return false

    uiActionSurfaceId = surfaceId
    uiActionActionId = actionId
    uiActionNonce = nonce
    uiActionSuccessResetTimer.stop()
    uiActionTimeoutTimer.restart()
    uiActionProcess.command = ["orca-ctl", "ui-action", surfaceId, actionId, nonce]
    uiActionProcess.running = true
    return true
  }

  focusTarget: root.loadedContent
  contentWidth: root.fittedContentWidth(Style.space(424))
  contentHeight: root.fittedContentHeight(root.loadedContentHeight, Style.space(620))

  Component.onCompleted: syncPanelOpenToStore()
  Component.onDestruction: {
    if (_registeredStore && typeof _registeredStore.registerPanelOpen === "function") {
      _registeredStore.registerPanelOpen(false)
    }
    _registeredStore = null
  }
  onStoreChanged: syncPanelOpenToStore()

  onOpenChanged: {
    syncPanelOpenToStore()
    if (open) {
      nowMs = Date.now()
      cursorActive = false
      cursorRow = 0
      cursorCol = 0
      expandedTurnKey = ""
      clearOpenJobError()
      clearTurnActionError()
      pruneCancellingIds()
      Qt.callLater(resetScroll)
    } else {
      expandedTurnKey = ""
      clearOpenJobError()
      clearTurnActionError()
    }
  }

  onActiveJobsChanged: pruneCancellingIds()
  onActiveThreadTurnsChanged: {
    if (activeThreadTurns <= 0 && !newTopicProcess.running) {
      resettingTopic = false
      newTopicTimeoutTimer.stop()
    }
  }
  onDrawerSurfacesChanged: {
    if (uiActionSurfaceId !== "" && !uiActionProcess.running) {
      var list = Model.asList(drawerSurfaces)
      var stillPresent = false
      for (var i = 0; i < list.length; i++) {
        var s = list[i]
        if (s && s.surface_id === uiActionSurfaceId && s.nonce === uiActionNonce) {
          stillPresent = true
          break
        }
      }
      if (!stillPresent) clearUiActionState()
    }
  }

  // Non-visual runtime helpers wrapped in an invisible Item because
  // Ui.KeyboardPanel's default property (`contentItem`) aliases QQuickItem
  // `children` and only accepts Item subclasses.
  Item {
    id: runtimeHelpers
    visible: false
    width: 0
    height: 0

    Timer {
      id: elapsedTimer
      interval: 1000
      repeat: true
      running: root.open && root.hasActiveJobs
      onTriggered: root.nowMs = Date.now()
    }

    Timer {
      id: cancellingSweepTimer
      interval: 1000
      repeat: true
      running: root.hasCancellingIds
      onTriggered: root.pruneCancellingIds()
    }

    Process {
      id: cancelJobProcess
      property string pendingJobId: ""
      running: false
      onExited: function(exitCode, exitStatus) {
        var id = pendingJobId
        pendingJobId = ""
        if (exitCode !== 0 && id !== "") {
          root.clearCancellingId(id)
        }
      }
    }

    // Long-lived Process for Drawer A2UI actions so Repeater card removal/re-mint
    // mid-action (e.g. open_terminal) never aborts orca-ctl or drops drawer close.
    Timer {
      id: uiActionTimeoutTimer
      interval: 8000
      repeat: false
      onTriggered: {
        if (uiActionProcess.running) uiActionProcess.running = false
        root.clearUiActionState()
      }
    }

    Timer {
      id: uiActionSuccessResetTimer
      interval: 2200
      repeat: false
      onTriggered: root.clearUiActionState()
    }

    Process {
      id: uiActionProcess
      running: false
      onExited: function(exitCode, exitStatus) {
        uiActionTimeoutTimer.stop()
        var aid = root.uiActionActionId
        if (exitCode !== 0) {
          root.clearUiActionState()
          return
        }
        if (aid === "open_terminal" || aid === "open_workdir") {
          root.clearUiActionState()
          root.close()
          return
        }
        uiActionSuccessResetTimer.restart()
      }
    }

    Timer {
      id: usageCardTimeoutTimer
      interval: 8000
      repeat: false
      onTriggered: {
        if (usageCardProcess.running) usageCardProcess.running = false
        root.requestingUsageCard = false
      }
    }

    Process {
      id: usageCardProcess
      running: false
      onExited: function(exitCode, exitStatus) {
        usageCardTimeoutTimer.stop()
        root.requestingUsageCard = false
      }
    }

    Timer {
      id: newTopicTimeoutTimer
      interval: 5000
      repeat: false
      onTriggered: {
        if (newTopicProcess.running) newTopicProcess.running = false
        root.resettingTopic = false
      }
    }

    Process {
      id: newTopicProcess
      running: false
      onExited: function(exitCode, exitStatus) {
        newTopicTimeoutTimer.stop()
        root.resettingTopic = false
      }
    }

    Timer {
      id: openJobTimeoutTimer
      interval: 12000
      repeat: false
      onTriggered: {
        root.openJobTimedOut = true
        if (openJobProcess.running) openJobProcess.running = false
        root.openingJobId = ""
        root.openJobLastFailed = false
        root.showOpenJobError(root.strings.t("job.openTimedOut"))
      }
    }

    Timer {
      id: openJobErrorTimer
      interval: 5000
      repeat: false
      onTriggered: root.clearOpenJobError()
    }

    Process {
      id: openJobProcess
      running: false
      stdout: StdioCollector {
        id: openJobStdout
        waitForEnd: true
        onStreamFinished: {
          root.openJobStdoutBuf = String(text || "")
          if (root.openJobLastFailed) root.updateOpenJobErrorFromBuffers()
        }
      }
      stderr: StdioCollector {
        id: openJobStderr
        waitForEnd: true
        onStreamFinished: {
          root.openJobStderrBuf = String(text || "")
          if (root.openJobLastFailed) root.updateOpenJobErrorFromBuffers()
        }
      }
      onExited: function(exitCode, exitStatus) {
        openJobTimeoutTimer.stop()
        root.openingJobId = ""
        if (root.openJobTimedOut) {
          root.openJobTimedOut = false
          return
        }
        if (exitCode === 0) {
          root.openJobLastFailed = false
          root.clearOpenJobError()
          root.close()
          return
        }
        root.openJobLastFailed = true
        root.openJobLastExitCode = exitCode
        root.updateOpenJobErrorFromBuffers()
      }
    }

    Timer {
      id: askAgainTimeoutTimer
      interval: 65000
      repeat: false
      onTriggered: {
        root.askAgainTimedOut = true
        if (askAgainProcess.running) askAgainProcess.running = false
        root.askingTurnKey = ""
        root.askAgainLastFailed = false
        root.showTurnActionError(root.strings.t("turn.askTimedOut"))
      }
    }

    Timer {
      id: sentTurnResetTimer
      interval: 1800
      repeat: false
      onTriggered: root.sentTurnKey = ""
    }

    Timer {
      id: turnActionErrorTimer
      interval: 5000
      repeat: false
      onTriggered: root.clearTurnActionError()
    }

    Process {
      id: askAgainProcess
      running: false
      stdout: StdioCollector {
        id: askAgainStdout
        waitForEnd: true
        onStreamFinished: {
          root.askAgainStdoutBuf = String(text || "")
          if (root.askAgainLastFailed) root.updateTurnActionErrorFromBuffers()
        }
      }
      stderr: StdioCollector {
        id: askAgainStderr
        waitForEnd: true
        onStreamFinished: {
          root.askAgainStderrBuf = String(text || "")
          if (root.askAgainLastFailed) root.updateTurnActionErrorFromBuffers()
        }
      }
      onExited: function(exitCode, exitStatus) {
        askAgainTimeoutTimer.stop()
        var key = root.askingTurnKey
        root.askingTurnKey = ""
        if (root.askAgainTimedOut) {
          root.askAgainTimedOut = false
          return
        }
        if (exitCode === 0) {
          root.askAgainLastFailed = false
          root.clearTurnActionError()
          if (key !== "") {
            root.sentTurnKey = key
            sentTurnResetTimer.restart()
          }
          return
        }
        root.askAgainLastFailed = true
        root.askAgainLastExitCode = exitCode
        root.updateTurnActionErrorFromBuffers()
      }
    }
  }

  function resetScroll() {
    var scrollArea = root.loadedContent ? root.loadedContent.scrollArea : null
    if (!scrollArea) return
    var flick = scrollArea.contentItem
    if (flick && flick.contentY !== undefined) flick.contentY = 0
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

  function triggerListenToggle() {
    Util.execArgv(["orca-ctl", "ptt-toggle"])
  }

  function triggerCancel() {
    if (!isBusy) return
    Util.execArgv(["orca-ctl", "cancel"])
  }

  function triggerWakeToggle() {
    if (!wakeAvailable) return
    Util.execArgv(["orca-ctl", "wake", "toggle"])
  }

  function triggerDuplexToggle() {
    Util.execArgv(["orca-ctl", "duplex", "toggle"])
  }

  function triggerNewTopic() {
    if (!hasActiveThread || resettingTopic || newTopicProcess.running) return
    resettingTopic = true
    newTopicTimeoutTimer.restart()
    newTopicProcess.command = ["orca-ctl", "new-topic"]
    newTopicProcess.running = true
  }

  function triggerUsageCard() {
    if (requestingUsageCard || usageCardProcess.running) return
    requestingUsageCard = true
    usageCardTimeoutTimer.restart()
    usageCardProcess.command = ["orca-ctl", "usage", "--card"]
    usageCardProcess.running = true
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

    if (!cancelJobProcess.running) {
      cancelJobProcess.pendingJobId = job.id
      cancelJobProcess.command = ["orca-ctl", "job-cancel", job.id]
      cancelJobProcess.running = true
    } else {
      Util.execArgv(["orca-ctl", "job-cancel", job.id])
    }
  }

  function clearOpenJobError() {
    openJobErrorTimer.stop()
    openJobErrorText = ""
    openJobLastFailed = false
  }

  function showOpenJobError(message) {
    var clean = Model.boundedString(message, Model.MAX_PROCESS_ERROR)
    openJobErrorText = clean !== "" ? clean : root.strings.t("job.openFailed").arg(1)
    openJobErrorTimer.restart()
  }

  function updateOpenJobErrorFromBuffers() {
    var stderrText = openJobStderrBuf !== "" ? openJobStderrBuf : String(openJobStderr.text || "")
    var stdoutText = openJobStdoutBuf !== "" ? openJobStdoutBuf : String(openJobStdout.text || "")
    var reason = Model.extractProcessError(stderrText, stdoutText)
    var msg = reason !== "" ? reason : root.strings.t("job.openFailed").arg(openJobLastExitCode)
    showOpenJobError(msg)
  }

  function clearTurnActionError() {
    turnActionErrorTimer.stop()
    turnActionErrorText = ""
    askAgainLastFailed = false
  }

  function showTurnActionError(message) {
    var clean = Model.boundedString(message, Model.MAX_PROCESS_ERROR)
    turnActionErrorText = clean !== "" ? clean : root.strings.t("turn.askFailed").arg(1)
    turnActionErrorTimer.restart()
  }

  function updateTurnActionErrorFromBuffers() {
    var stderrText = askAgainStderrBuf !== "" ? askAgainStderrBuf : String(askAgainStderr.text || "")
    var stdoutText = askAgainStdoutBuf !== "" ? askAgainStdoutBuf : String(askAgainStdout.text || "")
    var reason = Model.extractProcessError(stderrText, stdoutText)
    var msg = reason !== "" ? reason : root.strings.t("turn.askFailed").arg(askAgainLastExitCode)
    showTurnActionError(msg)
  }

  function openJob(job) {
    if (!job || !Model.isSafeJobId(job.id)) return
    if (openJobProcess.running || openingJobId !== "") return
    clearOpenJobError()
    openJobStderrBuf = ""
    openJobStdoutBuf = ""
    openJobLastFailed = false
    openJobTimedOut = false
    openJobLastExitCode = 0
    openingJobId = job.id
    openJobTimeoutTimer.restart()
    openJobProcess.command = ["orca-ctl", "job-open", job.id]
    openJobProcess.running = true
  }

  function toggleTurnExpanded(turn, index) {
    if (!turn) return
    var key = Model.turnCardKey(turn, index)
    expandedTurnKey = (expandedTurnKey === key) ? "" : key
  }

  function copyTurnText(turn, index) {
    if (!turn) return
    var text = turn.reply !== "" ? turn.reply : turn.transcript
    if (!text) return
    Quickshell.execDetached(["wl-copy", "--", text])
    copiedTurnKey = Model.turnCardKey(turn, index)
    if (root.loadedContent && root.loadedContent.copiedResetTimer) {
      root.loadedContent.copiedResetTimer.restart()
    }
  }

  function askTurnAgain(turn, index) {
    if (!turn || askAgainProcess.running || askingTurnKey !== "") return
    var argv = Model.buildAskAgainArgv(turn.transcript)
    if (!argv) return
    clearTurnActionError()
    askAgainStderrBuf = ""
    askAgainStdoutBuf = ""
    askAgainLastFailed = false
    askAgainTimedOut = false
    askAgainLastExitCode = 0
    askingTurnKey = Model.turnCardKey(turn, index)
    askAgainTimeoutTimer.restart()
    askAgainProcess.command = argv
    askAgainProcess.running = true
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

  function moveCursor(dx, dy) {
    var maxRow = jobs.length + turns.length
    if (!cursorActive) {
      cursorActive = true
      cursorRow = 0
      cursorCol = 0
      return
    }
    if (dy !== 0) {
      cursorRow = Math.max(0, Math.min(maxRow, cursorRow + dy))
      if (cursorRow > 0) cursorCol = 0
    } else if (dx !== 0 && cursorRow === 0) {
      cursorCol = Math.max(0, Math.min(3, cursorCol + dx))
    }
  }

  function activateCursor() {
    if (!cursorActive) return
    if (cursorRow === 0) {
      if (cursorCol === 0) triggerListenToggle()
      else if (cursorCol === 1) triggerCancel()
      else if (cursorCol === 2) triggerWakeToggle()
      else if (cursorCol === 3) triggerDuplexToggle()
      return
    }
    if (cursorRow <= jobs.length) {
      var job = jobs[cursorRow - 1]
      if (job && Model.canOpenJob(job)) {
        openJob(job)
      }
      return
    }
    var idx = cursorRow - jobs.length - 1
    if (idx >= 0 && idx < turns.length) {
      toggleTurnExpanded(turns[idx], idx)
    }
  }

  content: Ui.PanelKeyCatcher {
    id: keyCatcher
    property alias scrollArea: scrollArea
    property alias copiedResetTimer: copiedResetTimer
    anchors.fill: parent
    implicitHeight: panelColumn.implicitHeight

    Timer {
      id: copiedResetTimer
      interval: 1500
      repeat: false
      onTriggered: root.copiedTurnKey = ""
    }

    onMoveRequested: function(dx, dy) { root.moveCursor(dx, dy) }
    onActivateRequested: root.activateCursor()
    onCloseRequested: root.close()
    onTabRequested: function(direction) {
      if (root.hostPanel && typeof root.hostPanel.switchPanel === "function")
        root.hostPanel.switchPanel(direction)
    }
    onTextKey: function(t) {
      if (t === "l" || t === "L") root.triggerListenToggle()
      else if (t === "c" || t === "C") root.triggerCancel()
      else if (t === "w" || t === "W") root.triggerWakeToggle()
      else if (t === "d" || t === "D") root.triggerDuplexToggle()
      else if (t === "n" || t === "N") root.triggerNewTopic()
      else if (t === "u" || t === "U") root.triggerUsageCard()
    }

    ScrollView {
      id: scrollArea
      anchors.fill: parent
      clip: true
      ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
      ScrollBar.vertical.policy: panelColumn.implicitHeight > height ? ScrollBar.AsNeeded : ScrollBar.AlwaysOff

      Binding {
        target: scrollArea.contentItem
        property: "interactive"
        value: panelColumn.implicitHeight > scrollArea.height
      }

      Column {
        id: panelColumn
        width: scrollArea.availableWidth
        spacing: Style.space(12)

        // ---------- Header / Hero ----------
        Item {
          id: heroSection
          width: parent.width
          implicitHeight: Math.max(heroOrb.height, heroTextCol.implicitHeight)

          // Voice orb emblem
          Rectangle {
            id: heroOrb
            width: Style.space(34)
            height: Style.space(34)
            radius: width / 2
            anchors.left: parent.left
            anchors.verticalCenter: parent.verticalCenter
            color: root.isError
              ? Util.alpha(root.urgentColor, 0.16)
              : ((root.isBusy || root.hasActiveJobs || root.isBrowserActive) ? Util.alpha(Commons.Color.accent, 0.18) : Style.normalFillFor(root.foregroundColor, Commons.Color.accent))
            border.width: Math.max(1, Style.space(1.5))
            border.color: root.isError
              ? root.urgentColor
              : ((root.isBusy || root.hasActiveJobs || root.isBrowserActive) ? Commons.Color.accent : Util.alpha(root.foregroundColor, 0.35))

            Behavior on border.color {
              ColorAnimation { duration: Style.duration(160) }
            }

            Row {
              anchors.centerIn: parent
              spacing: Style.space(2.5)
              Repeater {
                model: [0.48, 0.92, 0.48]
                Rectangle {
                  required property real modelData
                  width: Math.max(2, Style.space(2.5))
                  height: Math.round(Style.space(14) * modelData)
                  radius: width / 2
                  anchors.verticalCenter: parent.verticalCenter
                  color: root.isError
                    ? root.urgentColor
                    : ((root.isBusy || root.hasActiveJobs || root.isBrowserActive) ? Commons.Color.accent : root.foregroundColor)
                }
              }
            }
          }

          Column {
            id: heroTextCol
            anchors.left: heroOrb.right
            anchors.leftMargin: Style.space(12)
            anchors.right: stateBadge.left
            anchors.rightMargin: Style.space(8)
            anchors.verticalCenter: parent.verticalCenter
            spacing: Style.space(2)

            PlainText {
              text: root.strings.t("app.name")
              color: root.foregroundColor
              font.family: root.fontFamily
              font.pixelSize: Style.font.title
              font.bold: true
              width: parent.width
              elide: Text.ElideRight
            }

            PlainText {
              text: root.engineSummaryLine()
              color: root.dimColor
              font.family: root.fontFamily
              font.pixelSize: Style.font.caption
              width: parent.width
              elide: Text.ElideRight
            }

            // Compact read-only browser connection / live activity status line
            Row {
              id: browserStatusRow
              visible: root.browserConnected || root.isBrowserActive
              width: parent.width
              spacing: Style.space(5)

              Rectangle {
                id: browserStatusDot
                width: Style.space(6)
                height: Style.space(6)
                radius: width / 2
                color: root.isBrowserActive ? Commons.Color.accent : Util.alpha(Commons.Color.accent, 0.72)
                anchors.verticalCenter: parent.verticalCenter
              }

              PlainText {
                width: Math.max(0, browserStatusRow.width - browserStatusDot.width - browserStatusRow.spacing)
                text: root.isBrowserActive
                  ? root.strings.t("browser.activity").arg(root.browserActivity)
                  : root.strings.t("browser.connected")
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

          // Live state pill
          Rectangle {
            id: stateBadge
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(5)) : 0
            color: root.isError
              ? Util.alpha(root.urgentColor, 0.18)
              : ((root.isBusy || root.isJobDone) ? Util.alpha(Commons.Color.accent, 0.18) : Style.normalFillFor(root.foregroundColor, Commons.Color.accent))
            border.width: 1
            border.color: root.isError
              ? Util.alpha(root.urgentColor, 0.55)
              : ((root.isBusy || root.isJobDone) ? Util.alpha(Commons.Color.accent, 0.50) : Util.alpha(root.foregroundColor, 0.22))
            implicitWidth: stateBadgeLabel.implicitWidth + Style.space(12)
            implicitHeight: stateBadgeLabel.implicitHeight + Style.space(6)

            PlainText {
              id: stateBadgeLabel
              anchors.centerIn: parent
              text: root.isJobAnnouncementError
                ? root.strings.t("pill.jobFailed")
                : root.strings.t(Model.stateLabelKey(root.currentState))
              color: root.isError ? root.urgentColor : ((root.isBusy || root.isJobDone) ? Commons.Color.accent : root.foregroundColor)
              font.family: root.fontFamily
              font.pixelSize: Style.font.caption
              font.bold: true
            }
          }
        }

        // ---------- Telemetry Stats Strip ----------
        Row {
          id: statsRow
          width: parent.width
          spacing: Style.space(8)
          readonly property real tileWidth: Math.floor((width - spacing * 2) / 3)

          Ui.BorderSurface {
            width: statsRow.tileWidth
            implicitHeight: ttfaCol.implicitHeight + Style.space(12)
            radius: Style.cornerRadius
            color: Style.normalFillFor(root.foregroundColor, Commons.Color.accent)
            borderSpec: Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)

            Column {
              id: ttfaCol
              anchors.centerIn: parent
              width: parent.width - Style.space(12)
              spacing: Style.space(2)

              PlainText {
                text: root.strings.t("stat.p50Ttfa")
                color: root.dimColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                width: parent.width
                elide: Text.ElideRight
              }

              PlainText {
                text: root.formatP50Ttfa()
                color: root.foregroundColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.subtitle
                font.bold: true
                width: parent.width
                elide: Text.ElideRight
              }
            }
          }

          Ui.BorderSurface {
            width: statsRow.tileWidth
            implicitHeight: t0Col.implicitHeight + Style.space(12)
            radius: Style.cornerRadius
            color: Style.normalFillFor(root.foregroundColor, Commons.Color.accent)
            borderSpec: Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)

            Column {
              id: t0Col
              anchors.centerIn: parent
              width: parent.width - Style.space(12)
              spacing: Style.space(2)

              PlainText {
                text: root.strings.t("stat.localHitRate")
                color: root.dimColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                width: parent.width
                elide: Text.ElideRight
              }

              PlainText {
                text: root.formatT0Rate()
                color: Commons.Color.accent
                font.family: root.fontFamily
                font.pixelSize: Style.font.subtitle
                font.bold: true
                width: parent.width
                elide: Text.ElideRight
              }
            }
          }

          Ui.BorderSurface {
            width: statsRow.width - statsRow.tileWidth * 2 - statsRow.spacing * 2
            implicitHeight: turnsCol.implicitHeight + Style.space(12)
            radius: Style.cornerRadius
            color: Style.normalFillFor(root.foregroundColor, Commons.Color.accent)
            borderSpec: Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)

            Column {
              id: turnsCol
              anchors.centerIn: parent
              width: parent.width - Style.space(12)
              spacing: Style.space(2)

              PlainText {
                text: root.strings.t("stat.turns")
                color: root.dimColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                width: parent.width
                elide: Text.ElideRight
              }

              PlainText {
                text: root.formatTotalTurns()
                color: root.foregroundColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.subtitle
                font.bold: true
                width: parent.width
                elide: Text.ElideRight
              }
            }
          }
        }

        // ---------- Action Row ----------
        Row {
          id: actionRow
          width: parent.width
          spacing: Style.space(8)
          readonly property real primaryW: Math.floor((width - spacing * 2) * 0.42)
          readonly property real secondaryW: Math.floor((width - spacing * 2) * 0.28)
          readonly property real wakeW: width - primaryW - secondaryW - spacing * 2

          Ui.Button {
            width: actionRow.primaryW
            bordered: true
            selected: root.isListening
            hasCursor: root.cursorActive && root.cursorRow === 0 && root.cursorCol === 0
            foreground: root.foregroundColor
            accent: Commons.Color.accent
            fontFamily: root.fontFamily
            iconText: root.isListening ? "󰓛" : "󰍬"
            text: root.isListening ? root.strings.t("action.stop") : root.strings.t("action.listen")
            onHovered: function(on) { if (on) { root.cursorActive = true; root.cursorRow = 0; root.cursorCol = 0 } }
            onClicked: root.triggerListenToggle()
          }

          Ui.Button {
            width: actionRow.secondaryW
            bordered: true
            enabled: root.isBusy
            opacity: root.isBusy ? 1.0 : 0.45
            hasCursor: root.cursorActive && root.cursorRow === 0 && root.cursorCol === 1
            foreground: root.isBusy ? root.urgentColor : root.foregroundColor
            accent: root.urgentColor
            fontFamily: root.fontFamily
            iconText: "󰜺"
            text: root.strings.t("action.cancel")
            onHovered: function(on) { if (on) { root.cursorActive = true; root.cursorRow = 0; root.cursorCol = 1 } }
            onClicked: root.triggerCancel()
          }

          Ui.Button {
            width: actionRow.wakeW
            bordered: true
            enabled: root.wakeAvailable
            selected: root.wakeAvailable && root.wakeEnabled
            opacity: root.wakeAvailable ? 1.0 : 0.45
            hasCursor: root.cursorActive && root.cursorRow === 0 && root.cursorCol === 2
            foreground: root.foregroundColor
            accent: Commons.Color.accent
            fontFamily: root.fontFamily
            iconText: root.wakeEnabled ? "󰂞" : "󰂛"
            text: root.wakeEnabled ? root.strings.t("action.wakeOn") : root.strings.t("action.wakeOff")
            tooltipText: Model.sanitizeForSharedUi(
              root.wakeAvailable ? root.strings.t("tooltip.wakeToggle") : root.strings.t("tooltip.wakeUnavailable"),
              140
            )
            onHovered: function(on) { if (on) { root.cursorActive = true; root.cursorRow = 0; root.cursorCol = 2 } }
            onClicked: root.triggerWakeToggle()
          }
        }

        // ---------- Conversation Mode / Full-Duplex Controls Row ----------
        Row {
          id: duplexControlRow
          width: parent.width
          spacing: Style.space(8)

          Ui.Button {
            id: conversationModeButton
            bordered: true
            selected: root.conversationMode
            hasCursor: root.cursorActive && root.cursorRow === 0 && root.cursorCol === 3
            horizontalPadding: Style.space(10)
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
            onHovered: function(on) { if (on) { root.cursorActive = true; root.cursorRow = 0; root.cursorCol = 3 } }
            onClicked: root.triggerDuplexToggle()
          }

          Rectangle {
            id: duplexAecBadge
            visible: root.duplexBargeInArmed
            anchors.verticalCenter: parent.verticalCenter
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

        // ---------- Compact Usage Metrics Strip & Quick Trigger ----------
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
                onClicked: root.triggerUsageCard()
              }
            }
          }
        }

        // ---------- Active Thread Context Indicator & Reset Pill ----------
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
                text: root.strings.tn("thread.activeTurns", root.activeThreadTurns)
                  .arg(Commons.I18n.formatNumber(root.activeThreadTurns))
                color: root.foregroundColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                font.bold: true
                anchors.verticalCenter: parent.verticalCenter
              }

              Rectangle {
                visible: root.discourseModeLabel !== ""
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
              onClicked: root.triggerNewTopic()
            }
          }
        }

        // ---------- Live Turn / Announcement Banner (when active) ----------
        Ui.BorderSurface {
          visible: root.currentState !== "idle"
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
                active: root.open && (root.isListening || root.currentState === "speaking")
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
                text: root.store ? ("· " + root.store.toolName) : ""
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

        Ui.PanelSeparator {
          foreground: root.foregroundColor
        }

        // ---------- Pending A2UI Action & Rich Info Cards ----------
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
                  interactive: root.open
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

        Ui.PanelSeparator {
          visible: root.hasDrawerSurfaces
          foreground: root.foregroundColor
        }

        // ---------- Background Jobs Section (active + recent) ----------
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
          Ui.BorderSurface {
            id: openJobErrorBanner
            visible: root.openJobErrorText !== ""
            width: parent.width
            implicitHeight: openJobErrorRow.implicitHeight + Style.space(12) + borderTop + borderBottom
            radius: Style.cornerRadius
            color: Util.alpha(root.urgentColor, 0.12)
            borderSpec: Border.flat(Util.alpha(root.urgentColor, 0.55), 1)

            Item {
              id: openJobErrorRow
              anchors.left: parent.left
              anchors.right: parent.right
              anchors.verticalCenter: parent.verticalCenter
              anchors.leftMargin: openJobErrorBanner.borderLeft + Style.space(10)
              anchors.rightMargin: openJobErrorBanner.borderRight + Style.space(6)
              implicitHeight: Math.max(openJobErrorMsg.implicitHeight, openJobErrorDismiss.implicitHeight)

              PlainText {
                id: openJobErrorIcon
                anchors.left: parent.left
                anchors.top: parent.top
                anchors.topMargin: Style.space(1)
                text: "󰀪"
                color: root.urgentColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.iconSmall
              }

              PlainText {
                id: openJobErrorMsg
                anchors.left: openJobErrorIcon.right
                anchors.leftMargin: Style.space(6)
                anchors.right: openJobErrorDismiss.left
                anchors.rightMargin: Style.space(6)
                anchors.verticalCenter: parent.verticalCenter
                text: root.openJobErrorText
                color: root.urgentColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                font.bold: true
                wrapMode: Text.WordWrap
                maximumLineCount: 3
                elide: Text.ElideRight
              }

              Ui.PanelActionButton {
                id: openJobErrorDismiss
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                iconText: "󰅖"
                tooltipText: Model.sanitizeForSharedUi(root.strings.t("tooltip.dismiss"), 60)
                foreground: root.urgentColor
                hoverColor: root.foregroundColor
                fontFamily: root.fontFamily
                fontSize: Style.font.iconSmall
                onClicked: root.clearOpenJobError()
              }
            }
          }

          Repeater {
            model: root.jobs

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
              hasCursor: root.cursorActive && root.cursorRow === (index + 1)

              MouseArea {
                anchors.fill: parent
                hoverEnabled: true
                acceptedButtons: Qt.NoButton
                onEntered: {
                  root.cursorActive = true
                  root.cursorRow = jobCard.index + 1
                  root.cursorCol = 0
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
                            running: jobCard.isRunning && root.open && !Style.reduceMotion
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
                        : root.strings.t("job.action.open")
                      tooltipText: Model.sanitizeForSharedUi(
                        jobCard.hasConversation
                          ? root.strings.t("tooltip.jobOpen")
                          : root.strings.t("tooltip.jobOpenFolder"),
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
          visible: root.hasJobs
          foreground: root.foregroundColor
        }

        // ---------- Recent Turns Section ----------
        Column {
          id: turnsColumn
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

          // Empty state
          Ui.BorderSurface {
            visible: root.turns.length === 0
            width: parent.width
            implicitHeight: emptyLabel.implicitHeight + Style.space(22)
            radius: Style.cornerRadius
            color: Style.normalFillFor(root.foregroundColor, Commons.Color.accent)
            borderSpec: Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)

            PlainText {
              id: emptyLabel
              anchors.left: parent.left
              anchors.right: parent.right
              anchors.verticalCenter: parent.verticalCenter
              anchors.leftMargin: Style.space(12)
              anchors.rightMargin: Style.space(12)
              text: root.strings.t("empty.recentTurns")
              color: root.dimColor
              font.family: root.fontFamily
              font.pixelSize: Style.font.bodySmall
              horizontalAlignment: Text.AlignHCenter
              wrapMode: Text.WordWrap
            }
          }

          // Inline error banner when "Ask Again" fails (auto-clears after 5s)
          Ui.BorderSurface {
            id: turnActionErrorBanner
            visible: root.turnActionErrorText !== ""
            width: parent.width
            implicitHeight: turnActionErrorRow.implicitHeight + Style.space(12) + borderTop + borderBottom
            radius: Style.cornerRadius
            color: Util.alpha(root.urgentColor, 0.12)
            borderSpec: Border.flat(Util.alpha(root.urgentColor, 0.55), 1)

            Item {
              id: turnActionErrorRow
              anchors.left: parent.left
              anchors.right: parent.right
              anchors.verticalCenter: parent.verticalCenter
              anchors.leftMargin: turnActionErrorBanner.borderLeft + Style.space(10)
              anchors.rightMargin: turnActionErrorBanner.borderRight + Style.space(6)
              implicitHeight: Math.max(turnActionErrorMsg.implicitHeight, turnActionErrorDismiss.implicitHeight)

              PlainText {
                id: turnActionErrorIcon
                anchors.left: parent.left
                anchors.top: parent.top
                anchors.topMargin: Style.space(1)
                text: "󰀪"
                color: root.urgentColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.iconSmall
              }

              PlainText {
                id: turnActionErrorMsg
                anchors.left: turnActionErrorIcon.right
                anchors.leftMargin: Style.space(6)
                anchors.right: turnActionErrorDismiss.left
                anchors.rightMargin: Style.space(6)
                anchors.verticalCenter: parent.verticalCenter
                text: root.turnActionErrorText
                color: root.urgentColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                font.bold: true
                wrapMode: Text.WordWrap
                maximumLineCount: 3
                elide: Text.ElideRight
              }

              Ui.PanelActionButton {
                id: turnActionErrorDismiss
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                iconText: "󰅖"
                tooltipText: Model.sanitizeForSharedUi(root.strings.t("tooltip.dismiss"), 60)
                foreground: root.urgentColor
                hoverColor: root.foregroundColor
                fontFamily: root.fontFamily
                fontSize: Style.font.iconSmall
                onClicked: root.clearTurnActionError()
              }
            }
          }

          // Turn cards (up to 8, newest-first; click to expand/collapse full reply)
          Repeater {
            model: root.turns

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
              hasCursor: root.cursorActive && root.cursorRow === (root.jobs.length + index + 1)

              MouseArea {
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onEntered: {
                  root.cursorActive = true
                  root.cursorRow = root.jobs.length + turnCard.index + 1
                  root.cursorCol = 0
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
                      enabled: turnCard.turn.reply !== "" || turnCard.turn.transcript !== ""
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
                  text: "› " + turnCard.turn.transcript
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

                // Expanded inline actions: Copy + Ask Again with instant visible feedback
                Row {
                  id: expandedTurnActions
                  visible: turnCard.isExpanded
                  width: parent.width
                  spacing: Style.space(6)
                  topPadding: Style.space(2)

                  Ui.Button {
                    visible: turnCard.turn.reply !== "" || turnCard.turn.transcript !== ""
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
                    enabled: root.askingTurnKey === ""
                    selected: turnCard.isAsking || turnCard.isSent
                    opacity: turnCard.isAsking ? 0.78 : (root.askingTurnKey !== "" ? 0.45 : 1.0)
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
                    tooltipText: Model.sanitizeForSharedUi(root.strings.t("tooltip.askAgain"), 100)
                    onClicked: root.askTurnAgain(turnCard.turn, turnCard.index)
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
