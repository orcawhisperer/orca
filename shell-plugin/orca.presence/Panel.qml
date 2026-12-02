import QtQuick
import QtQuick.Controls
import Quickshell
import Quickshell.Io
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui
import "Model.js" as Model

// Orca Drawer built on Omarchy's KeyboardPanel.
// Organized into a pinned compact header + 3-tab workspace (Now | Activity | System)
// keeping live state, A2UI surfaces, jobs/turns history, and system controls calm and uncluttered.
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
  readonly property var fileIndexSummary: store ? store.fileIndexSummary : null
  readonly property bool hasFileIndexSummary: fileIndexSummary !== null
  readonly property bool isFileIndexScanning: !!fileIndexSummary && fileIndexSummary.state === "scanning"
  readonly property bool isFileIndexReady: !!fileIndexSummary && fileIndexSummary.state === "ready"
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

  // Active drawer tab ("now" | "activity" | "system") and smart auto-focus tracking.
  property string activeTab: "now"
  property var _lastDrawerSurfaceSigs: []
  property bool _focusNowOnCardArrival: false

  // Pinned header + tab-scoped keyboard cursor row mappings (-1 = pinned header, -2 = absent).
  readonly property int headerCursorRow: -1
  readonly property int nowThreadRow: hasActiveThread ? 0 : -2
  readonly property int nowJobsGlanceRow: hasActiveJobs ? (hasActiveThread ? 1 : 0) : -2
  readonly property int nowMaxRow: nowJobsGlanceRow >= 0 ? nowJobsGlanceRow : (nowThreadRow >= 0 ? nowThreadRow : headerCursorRow)
  readonly property int systemBrainRow: hasAvailableBrainOption ? 1 : -2
  readonly property int systemGlowRow: hasAvailableBrainOption ? 2 : 1
  readonly property int systemFileIndexRow: hasFileIndexSummary ? (systemGlowRow + 1) : -2
  readonly property int systemUsageRow: hasUsageSummary ? (systemFileIndexRow >= 0 ? systemFileIndexRow + 1 : systemGlowRow + 1) : -2
  readonly property int systemMaxRow: systemUsageRow >= 0
    ? systemUsageRow
    : (systemFileIndexRow >= 0 ? systemFileIndexRow : systemGlowRow)

  function clearFocusNowPending() {
    _focusNowOnCardArrival = false
    focusNowArrivalTimer.stop()
  }

  function selectTab(tab) {
    activeTab = Model.normalizeDrawerTab(tab)
    clearFocusNowPending()
    cursorActive = false
    cursorRow = headerCursorRow
    cursorCol = 0
    Qt.callLater(resetScroll)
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

  function formatFileIndexSummaryText() {
    if (!root.hasFileIndexSummary) return ""
    return Model.formatFileIndexSummary(
      root.fileIndexSummary,
      root.strings,
      function(n) { return Commons.I18n.formatNumber(n) }
    )
  }

  function nowStatusWhisper() {
    var stateLabel = strings.t("state.idle")
    var convLabel = conversationMode
      ? strings.t("whisper.conversationOn")
      : strings.t("whisper.conversationOff")
    if (wakeAvailable) {
      var wakeLabel = wakeEnabled ? strings.t("action.wakeOn") : strings.t("action.wakeOff")
      return strings.t("whisper.triple").arg(stateLabel).arg(wakeLabel).arg(convLabel)
    }
    return strings.t("whisper.pair").arg(stateLabel).arg(convLabel)
  }

  // Live clock for elapsed time on running jobs (active ONLY while open + jobs running).
  property double nowMs: Date.now()

  // Keyboard cursor spanning the pinned header + active tab:
  // - All tabs: row -1 (headerCursorRow) = pinned header Listen (col 0) / Cancel (col 1)
  // - Now:      row 0.. = optional Thread New Topic, optional Active Jobs chip
  // - Activity: row 0..jobs.length-1 = job cards, row jobs.length..end = recent turn cards
  // - System:   row 0 = Wake / Conversation toggles, optional Brain chips, Presence Glow 3-way, optional File Index Details, optional Usage Card
  property bool cursorActive: false
  property int cursorRow: -1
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
  property bool requestingFileIndexCard: false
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

  Component.onCompleted: {
    syncPanelOpenToStore()
    _lastDrawerSurfaceSigs = Model.surfaceSignatureList(drawerSurfaces)
  }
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
      activeTab = "now"
      _lastDrawerSurfaceSigs = Model.surfaceSignatureList(drawerSurfaces)
      clearFocusNowPending()
      nowMs = Date.now()
      cursorActive = false
      cursorRow = headerCursorRow
      cursorCol = 0
      expandedTurnKey = ""
      clearOpenJobError()
      clearTurnActionError()
      pruneCancellingIds()
      Qt.callLater(resetScroll)
    } else {
      clearFocusNowPending()
      expandedTurnKey = ""
      clearOpenJobError()
      clearTurnActionError()
    }
  }

  onIsBusyChanged: {
    if (!isBusy && cursorRow === headerCursorRow && cursorCol > 0) {
      cursorCol = 0
    }
  }

  onSystemMaxRowChanged: {
    if (activeTab === "system" && cursorActive) {
      if (cursorRow > systemMaxRow) cursorRow = systemMaxRow
      if (systemBrainRow >= 0 && cursorRow === systemBrainRow) {
        if (cursorCol < 0 || cursorCol >= brainOptions.length || !brainOptions[cursorCol] || brainOptions[cursorCol].available !== true) {
          cursorCol = Model.findInitialBrainCursorCol(brainOptions, brainProvider, brainModel)
        }
      } else {
        cursorCol = Math.max(0, Math.min(systemRowMaxCol(cursorRow), cursorCol))
      }
    }
  }

  onBrainOptionsChanged: {
    if (activeTab === "system" && cursorActive && systemBrainRow >= 0 && cursorRow === systemBrainRow) {
      if (cursorCol < 0 || cursorCol >= brainOptions.length || !brainOptions[cursorCol] || brainOptions[cursorCol].available !== true) {
        cursorCol = Model.findInitialBrainCursorCol(brainOptions, brainProvider, brainModel)
      }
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
    var list = Model.asList(drawerSurfaces)
    var shouldFocus = Model.shouldAutoFocusNowTab(
      root.open,
      _lastDrawerSurfaceSigs,
      list,
      _focusNowOnCardArrival
    )
    _lastDrawerSurfaceSigs = Model.surfaceSignatureList(list)
    if (shouldFocus) {
      clearFocusNowPending()
      if (root.activeTab !== "now") {
        root.selectTab("now")
      } else {
        Qt.callLater(resetScroll)
      }
    } else if (list.length === 0) {
      clearFocusNowPending()
    }
    if (uiActionSurfaceId !== "" && !uiActionProcess.running) {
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
        if (Model.shouldCloseDrawerAfterUiAction(aid)) {
          root.clearUiActionState()
          root.close()
          return
        }
        uiActionSuccessResetTimer.restart()
      }
    }

    // Bounded arrival window so _focusNowOnCardArrival can never stay stuck
    // and unexpectedly yank tabs if no new surface snapshot arrives.
    Timer {
      id: focusNowArrivalTimer
      interval: 3500
      repeat: false
      onTriggered: root._focusNowOnCardArrival = false
    }

    Timer {
      id: usageCardTimeoutTimer
      interval: 8000
      repeat: false
      onTriggered: {
        if (usageCardProcess.running) usageCardProcess.running = false
        root.requestingUsageCard = false
        if (!fileIndexCardProcess.running) root.clearFocusNowPending()
      }
    }

    Process {
      id: usageCardProcess
      running: false
      onExited: function(exitCode, exitStatus) {
        usageCardTimeoutTimer.stop()
        root.requestingUsageCard = false
        if (exitCode !== 0) {
          if (!fileIndexCardProcess.running) root.clearFocusNowPending()
        } else if (root._focusNowOnCardArrival) {
          focusNowArrivalTimer.restart()
        }
      }
    }

    Timer {
      id: fileIndexCardTimeoutTimer
      interval: 8000
      repeat: false
      onTriggered: {
        if (fileIndexCardProcess.running) fileIndexCardProcess.running = false
        root.requestingFileIndexCard = false
        if (!usageCardProcess.running) root.clearFocusNowPending()
      }
    }

    Process {
      id: fileIndexCardProcess
      running: false
      onExited: function(exitCode, exitStatus) {
        fileIndexCardTimeoutTimer.stop()
        root.requestingFileIndexCard = false
        if (exitCode !== 0) {
          if (!usageCardProcess.running) root.clearFocusNowPending()
        } else if (root._focusNowOnCardArrival) {
          focusNowArrivalTimer.restart()
        }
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

  function triggerBrainSet(opt) {
    if (!opt || opt.available !== true) return
    if (!Model.isSafeBrainProvider(opt.provider) || !Model.isSafeBrainModel(opt.model)) return
    if (Model.isBrainOptionActive(opt, brainProvider, brainModel)) return
    Util.execArgv(["orca-ctl", "brain", "set", opt.provider, opt.model])
  }

  function triggerGlowSet(mode) {
    if (!Model.isSafeGlowMode(mode)) return
    if (mode === glowMode) return
    Util.execArgv(["orca-ctl", "glow", "set", mode])
  }

  function cycleGlowMode() {
    triggerGlowSet(Model.nextGlowMode(glowMode))
  }

  function systemRowMaxCol(row) {
    if (row === headerCursorRow) return isBusy ? 1 : 0
    if (row === 0) return 1
    if (systemBrainRow >= 0 && row === systemBrainRow) return Math.max(0, brainOptions.length - 1)
    if (row === systemGlowRow) return 2
    return 0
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
    _focusNowOnCardArrival = true
    focusNowArrivalTimer.stop()
    usageCardTimeoutTimer.restart()
    usageCardProcess.command = ["orca-ctl", "usage", "--card"]
    usageCardProcess.running = true
  }

  function triggerFileIndexCard() {
    if (requestingFileIndexCard || fileIndexCardProcess.running) return
    requestingFileIndexCard = true
    _focusNowOnCardArrival = true
    focusNowArrivalTimer.stop()
    fileIndexCardTimeoutTimer.restart()
    fileIndexCardProcess.command = ["orca-ctl", "files", "stats", "--card"]
    fileIndexCardProcess.running = true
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
    var argv = Model.buildCopyArgv(Model.copyTextForTurn(turn))
    if (!argv) return
    Quickshell.execDetached(argv)
    copiedTurnKey = Model.turnCardKey(turn, index)
    if (root.loadedContent && root.loadedContent.copiedResetTimer) {
      root.loadedContent.copiedResetTimer.restart()
    }
  }

  function askTurnAgain(turn, index) {
    if (!turn || askAgainProcess.running || askingTurnKey !== "") return
    var replayText = Model.replayTranscriptForTurn(turn)
    var argv = Model.buildAskAgainArgv(replayText)
    if (!argv) {
      showTurnActionError(root.strings.t("turn.askUnavailable"))
      return
    }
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

  function copySelectedTurn() {
    var idx = Model.selectedActivityTurnIndex(activeTab, cursorActive, cursorRow, jobs.length, turns.length)
    if (idx < 0 || idx >= turns.length) return false
    copyTurnText(turns[idx], idx)
    return true
  }

  function askSelectedTurnAgain() {
    var idx = Model.selectedActivityTurnIndex(activeTab, cursorActive, cursorRow, jobs.length, turns.length)
    if (idx < 0 || idx >= turns.length) return false
    askTurnAgain(turns[idx], idx)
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

  function moveCursor(dx, dy) {
    var maxHeaderCol = isBusy ? 1 : 0

    if (activeTab === "activity") {
      var totalRows = jobs.length + turns.length
      var maxActRow = totalRows - 1
      if (!cursorActive) {
        cursorActive = true
        cursorRow = totalRows > 0 ? 0 : headerCursorRow
        cursorCol = 0
        return
      }
      if (dy !== 0) {
        cursorRow = Math.max(headerCursorRow, Math.min(maxActRow, cursorRow + dy))
        cursorCol = cursorRow === headerCursorRow ? Math.min(cursorCol, maxHeaderCol) : 0
      } else if (dx !== 0 && cursorRow === headerCursorRow) {
        cursorCol = Math.max(0, Math.min(maxHeaderCol, cursorCol + dx))
      }
      return
    }

    if (activeTab === "system") {
      var maxSysRow = systemMaxRow
      if (!cursorActive) {
        cursorActive = true
        cursorRow = 0
        cursorCol = 0
        return
      }
      if (dy !== 0) {
        cursorRow = Math.max(headerCursorRow, Math.min(maxSysRow, cursorRow + dy))
        if (cursorRow === headerCursorRow) {
          cursorCol = Math.min(cursorCol, maxHeaderCol)
        } else if (systemBrainRow >= 0 && cursorRow === systemBrainRow) {
          cursorCol = Model.findInitialBrainCursorCol(brainOptions, brainProvider, brainModel)
        } else if (cursorRow === systemGlowRow) {
          cursorCol = Model.glowModeIndex(glowMode)
        } else {
          cursorCol = Math.min(cursorCol, systemRowMaxCol(cursorRow))
        }
      } else if (dx !== 0) {
        if (cursorRow === headerCursorRow) {
          cursorCol = Math.max(0, Math.min(maxHeaderCol, cursorCol + dx))
        } else if (cursorRow === 0) {
          cursorCol = Math.max(0, Math.min(1, cursorCol + dx))
        } else if (systemBrainRow >= 0 && cursorRow === systemBrainRow) {
          cursorCol = Model.stepAvailableBrainOption(brainOptions, cursorCol, dx)
        } else if (cursorRow === systemGlowRow) {
          cursorCol = Math.max(0, Math.min(2, cursorCol + dx))
        }
      }
      return
    }

    // Active tab: "now"
    var maxNRow = nowMaxRow
    if (!cursorActive) {
      cursorActive = true
      cursorRow = headerCursorRow
      cursorCol = 0
      return
    }
    if (dy !== 0) {
      cursorRow = Math.max(headerCursorRow, Math.min(maxNRow, cursorRow + dy))
      cursorCol = cursorRow === headerCursorRow ? Math.min(cursorCol, maxHeaderCol) : 0
    } else if (dx !== 0 && cursorRow === headerCursorRow) {
      cursorCol = Math.max(0, Math.min(maxHeaderCol, cursorCol + dx))
    }
  }

  function activateCursor() {
    if (!cursorActive) return
    if (cursorRow === headerCursorRow) {
      if (cursorCol === 0) triggerListenToggle()
      else if (cursorCol === 1 && isBusy) triggerCancel()
      return
    }

    if (activeTab === "activity") {
      if (cursorRow >= 0 && cursorRow < jobs.length) {
        var job = jobs[cursorRow]
        if (job && Model.canOpenJob(job)) {
          openJob(job)
        }
        return
      }
      var idx = cursorRow - jobs.length
      if (idx >= 0 && idx < turns.length) {
        toggleTurnExpanded(turns[idx], idx)
      }
      return
    }

    if (activeTab === "system") {
      if (cursorRow === 0) {
        if (cursorCol === 0) triggerWakeToggle()
        else if (cursorCol === 1) triggerDuplexToggle()
        return
      }
      if (systemBrainRow >= 0 && cursorRow === systemBrainRow) {
        if (cursorCol >= 0 && cursorCol < brainOptions.length) {
          triggerBrainSet(brainOptions[cursorCol])
        }
        return
      }
      if (cursorRow === systemGlowRow) {
        var mode = Model.glowModeAt(cursorCol)
        if (mode !== "") triggerGlowSet(mode)
        return
      }
      if (systemFileIndexRow >= 0 && cursorRow === systemFileIndexRow) {
        triggerFileIndexCard()
        return
      }
      if (systemUsageRow >= 0 && cursorRow === systemUsageRow) {
        triggerUsageCard()
      }
      return
    }

    // Active tab: "now"
    if (nowThreadRow >= 0 && cursorRow === nowThreadRow) {
      triggerNewTopic()
      return
    }
    if (nowJobsGlanceRow >= 0 && cursorRow === nowJobsGlanceRow) {
      selectTab("activity")
    }
  }

  content: Ui.PanelKeyCatcher {
    id: keyCatcher
    property alias scrollArea: scrollArea
    property alias copiedResetTimer: copiedResetTimer
    anchors.fill: parent
    implicitHeight: pinnedHeader.implicitHeight + Style.space(10) + panelColumn.implicitHeight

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
      var turnAction = Model.activityTurnActionForKey(
        t,
        root.activeTab,
        root.cursorActive,
        root.cursorRow,
        root.jobs.length,
        root.turns.length
      )
      if (turnAction) {
        if (turnAction.action === "copy") root.copySelectedTurn()
        else if (turnAction.action === "ask_again") root.askSelectedTurnAgain()
        return
      }
      if (t === "1") root.selectTab("now")
      else if (t === "2") root.selectTab("activity")
      else if (t === "3") root.selectTab("system")
      // Ui.PanelKeyCatcher intercepts lowercase h/j/k/l for vim cursor nav,
      // so t/T (Talk) provides an unambiguous lowercase shortcut alongside Shift+L.
      else if (t === "t" || t === "T" || t === "L") root.triggerListenToggle()
      else if (t === "c" || t === "C") root.triggerCancel()
      else if (t === "w" || t === "W") root.triggerWakeToggle()
      else if (t === "d" || t === "D") root.triggerDuplexToggle()
      else if (t === "n" || t === "N") root.triggerNewTopic()
      else if (t === "u" || t === "U") root.triggerUsageCard()
      else if (t === "f" || t === "F") root.triggerFileIndexCard()
      else if (root.activeTab === "system" && (t === "g" || t === "G")) root.cycleGlowMode()
    }

    // ---------- Pinned Compact Top Chrome (never scrolls out of sight) ----------
    Column {
      id: pinnedHeader
      anchors.top: parent.top
      anchors.left: parent.left
      anchors.right: parent.right
      spacing: Style.space(10)

      // Slim Header Row: Voice Orb + Orca + Live State Pill | Primary Listen/Stop + Compact Cancel
      Item {
        id: heroSection
        width: parent.width
        implicitHeight: Math.max(heroOrb.height, heroTextCol.implicitHeight, headerActionsRow.implicitHeight)

        Rectangle {
          id: heroOrb
          width: Style.space(28)
          height: Style.space(28)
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
            spacing: Style.space(2)
            Repeater {
              model: Model.asList([0.48, 0.92, 0.48])
              Rectangle {
                required property real modelData
                width: Math.max(2, Style.space(2))
                height: Math.round(Style.space(11) * modelData)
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
          anchors.leftMargin: Style.space(9)
          anchors.right: headerActionsRow.left
          anchors.rightMargin: Style.space(8)
          anchors.verticalCenter: parent.verticalCenter
          spacing: Style.space(2)

          Row {
            id: heroTitleRow
            width: parent.width
            spacing: Style.space(6)
            clip: true

            PlainText {
              id: appNameText
              text: root.strings.t("app.name")
              color: root.foregroundColor
              font.family: root.fontFamily
              font.pixelSize: Style.font.title
              font.bold: true
              anchors.verticalCenter: parent.verticalCenter
            }

            Rectangle {
              id: stateBadge
              anchors.verticalCenter: parent.verticalCenter
              radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(5)) : 0
              color: root.isError
                ? Util.alpha(root.urgentColor, 0.18)
                : ((root.isBusy || root.isJobDone) ? Util.alpha(Commons.Color.accent, 0.18) : Style.normalFillFor(root.foregroundColor, Commons.Color.accent))
              border.width: 1
              border.color: root.isError
                ? Util.alpha(root.urgentColor, 0.55)
                : ((root.isBusy || root.isJobDone) ? Util.alpha(Commons.Color.accent, 0.50) : Util.alpha(root.foregroundColor, 0.22))
              readonly property real maxBadgeWidth: Math.max(
                Style.space(48),
                heroTitleRow.width - appNameText.implicitWidth - heroTitleRow.spacing
              )
              implicitWidth: Math.min(stateBadgeLabel.implicitWidth + Style.space(10), maxBadgeWidth)
              implicitHeight: stateBadgeLabel.implicitHeight + Style.space(4)

              PlainText {
                id: stateBadgeLabel
                anchors.centerIn: parent
                width: Math.min(implicitWidth, Math.max(0, parent.width - Style.space(8)))
                text: root.isJobAnnouncementError
                  ? root.strings.t("pill.jobFailed")
                  : root.strings.t(Model.stateLabelKey(root.currentState))
                color: root.isError ? root.urgentColor : ((root.isBusy || root.isJobDone) ? Commons.Color.accent : root.foregroundColor)
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                font.bold: true
                elide: Text.ElideRight
                maximumLineCount: 1
              }
            }
          }

          // Subtle 1-line subtitle ONLY when browser activity is live
          Row {
            id: headerBrowserRow
            visible: root.isBrowserActive
            width: parent.width
            spacing: Style.space(5)

            Rectangle {
              id: headerBrowserDot
              width: Style.space(5)
              height: Style.space(5)
              radius: width / 2
              color: Commons.Color.accent
              anchors.verticalCenter: parent.verticalCenter
            }

            PlainText {
              width: Math.max(0, headerBrowserRow.width - headerBrowserDot.width - headerBrowserRow.spacing)
              text: root.strings.t("browser.activity").arg(root.browserActivity)
              color: Commons.Color.accent
              font.family: root.fontFamily
              font.pixelSize: Style.font.caption
              font.bold: true
              elide: Text.ElideRight
              maximumLineCount: 1
              anchors.verticalCenter: parent.verticalCenter
            }
          }
        }

        Row {
          id: headerActionsRow
          anchors.right: parent.right
          anchors.verticalCenter: parent.verticalCenter
          spacing: Style.space(5)

          Ui.Button {
            id: headerListenButton
            bordered: true
            selected: root.isListening
            hasCursor: root.cursorActive && root.cursorRow === root.headerCursorRow && root.cursorCol === 0
            horizontalPadding: Style.space(9)
            verticalPadding: Style.space(4)
            fontSize: Style.font.bodySmall
            iconSize: Style.font.iconSmall
            foreground: root.foregroundColor
            accent: Commons.Color.accent
            fontFamily: root.fontFamily
            iconText: root.isListening ? "󰓛" : "󰍬"
            text: root.isListening ? root.strings.t("action.stopShort") : root.strings.t("action.listen")
            tooltipText: Model.sanitizeForSharedUi(
              root.isListening ? root.strings.t("action.stop") : root.strings.t("action.listen"),
              80
            )
            onHovered: function(on) {
              if (on) {
                root.cursorActive = true
                root.cursorRow = root.headerCursorRow
                root.cursorCol = 0
              }
            }
            onClicked: root.triggerListenToggle()
          }

          Ui.Button {
            id: headerCancelButton
            visible: root.isBusy
            bordered: true
            hasCursor: root.cursorActive && root.cursorRow === root.headerCursorRow && root.cursorCol === 1
            horizontalPadding: Style.space(6)
            verticalPadding: Style.space(4)
            fontSize: Style.font.bodySmall
            iconSize: Style.font.iconSmall
            foreground: root.urgentColor
            accent: root.urgentColor
            fontFamily: root.fontFamily
            iconText: "󰜺"
            tooltipText: Model.sanitizeForSharedUi(root.strings.t("tooltip.cancel"), 80)
            onHovered: function(on) {
              if (on) {
                root.cursorActive = true
                root.cursorRow = root.headerCursorRow
                root.cursorCol = 1
              }
            }
            onClicked: root.triggerCancel()
          }
        }
      }

      // Segmented 3-Tab Bar: Now | Activity | System
      Ui.BorderSurface {
        id: tabBarContainer
        width: parent.width
        implicitHeight: tabBarRow.implicitHeight + Style.space(6) + borderTop + borderBottom
        radius: Style.cornerRadius
        color: Style.normalFillFor(root.foregroundColor, Commons.Color.accent)
        borderSpec: Border.controlSpec("normal", root.foregroundColor, Commons.Color.accent)

        Row {
          id: tabBarRow
          anchors.left: parent.left
          anchors.right: parent.right
          anchors.verticalCenter: parent.verticalCenter
          anchors.leftMargin: tabBarContainer.borderLeft + Style.space(3)
          anchors.rightMargin: tabBarContainer.borderRight + Style.space(3)
          spacing: Style.space(3)
          readonly property real segmentWidth: Math.floor((width - spacing * 2) / 3)

          // Tab 1: Now
          Ui.BorderSurface {
            id: nowTabButton
            readonly property bool selected: root.activeTab === "now"
            readonly property bool hovered: nowTabMouse.containsMouse
            width: tabBarRow.segmentWidth
            implicitHeight: nowTabContent.implicitHeight + Style.space(10)
            radius: Style.cornerRadius > 0 ? Math.max(0, Style.cornerRadius - Style.space(2)) : 0
            color: nowTabMouse.pressed
              ? Style.pressedFillFor(root.foregroundColor, Commons.Color.accent)
              : (selected
                ? Style.selectedFillFor(root.foregroundColor, Commons.Color.accent)
                : (hovered ? Style.hoverFillFor(root.foregroundColor, Commons.Color.accent) : "transparent"))
            borderSpec: selected
              ? (Border.controlHasWidth("selected")
                ? Border.controlSpec("selected", root.foregroundColor, Commons.Color.accent)
                : Border.flat(Util.alpha(Commons.Color.accent, 0.36), 1))
              : (hovered ? Border.controlSpec("hover-cursor", root.foregroundColor, Commons.Color.accent) : Border.none())

            Behavior on color {
              ColorAnimation { duration: Style.duration(120) }
            }

            Row {
              id: nowTabContent
              anchors.centerIn: parent
              spacing: Style.space(5)

              PlainText {
                text: root.strings.t("tab.now")
                color: nowTabButton.selected
                  ? Style.selectedStateColor(root.foregroundColor, Commons.Color.accent)
                  : (nowTabButton.hovered ? root.foregroundColor : root.dimColor)
                font.family: root.fontFamily
                font.pixelSize: Style.font.bodySmall
                font.bold: nowTabButton.selected
                anchors.verticalCenter: parent.verticalCenter
              }

              Rectangle {
                visible: root.drawerSurfaces.length > 0
                anchors.verticalCenter: parent.verticalCenter
                radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(6)) : 0
                color: Util.alpha(Commons.Color.accent, 0.18)
                border.width: 1
                border.color: Util.alpha(Commons.Color.accent, 0.44)
                implicitWidth: Math.max(nowBadgeText.implicitWidth + Style.space(7), Style.space(15))
                implicitHeight: nowBadgeText.implicitHeight + Style.space(2)

                PlainText {
                  id: nowBadgeText
                  anchors.centerIn: parent
                  text: Commons.I18n.formatNumber(root.drawerSurfaces.length)
                  color: Commons.Color.accent
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  font.bold: true
                }
              }
            }

            MouseArea {
              id: nowTabMouse
              anchors.fill: parent
              hoverEnabled: true
              cursorShape: Qt.PointingHandCursor
              onClicked: root.selectTab("now")
            }
          }

          // Tab 2: Activity
          Ui.BorderSurface {
            id: activityTabButton
            readonly property bool selected: root.activeTab === "activity"
            readonly property bool hovered: activityTabMouse.containsMouse
            width: tabBarRow.segmentWidth
            implicitHeight: activityTabContent.implicitHeight + Style.space(10)
            radius: Style.cornerRadius > 0 ? Math.max(0, Style.cornerRadius - Style.space(2)) : 0
            color: activityTabMouse.pressed
              ? Style.pressedFillFor(root.foregroundColor, Commons.Color.accent)
              : (selected
                ? Style.selectedFillFor(root.foregroundColor, Commons.Color.accent)
                : (hovered ? Style.hoverFillFor(root.foregroundColor, Commons.Color.accent) : "transparent"))
            borderSpec: selected
              ? (Border.controlHasWidth("selected")
                ? Border.controlSpec("selected", root.foregroundColor, Commons.Color.accent)
                : Border.flat(Util.alpha(Commons.Color.accent, 0.36), 1))
              : (hovered ? Border.controlSpec("hover-cursor", root.foregroundColor, Commons.Color.accent) : Border.none())

            Behavior on color {
              ColorAnimation { duration: Style.duration(120) }
            }

            Row {
              id: activityTabContent
              anchors.centerIn: parent
              spacing: Style.space(5)

              PlainText {
                text: root.strings.t("tab.activity")
                color: activityTabButton.selected
                  ? Style.selectedStateColor(root.foregroundColor, Commons.Color.accent)
                  : (activityTabButton.hovered ? root.foregroundColor : root.dimColor)
                font.family: root.fontFamily
                font.pixelSize: Style.font.bodySmall
                font.bold: activityTabButton.selected
                anchors.verticalCenter: parent.verticalCenter
              }

              Rectangle {
                id: activityTabPulseDot
                visible: root.hasActiveJobs
                width: Style.space(5)
                height: Style.space(5)
                radius: width / 2
                color: Commons.Color.accent
                anchors.verticalCenter: parent.verticalCenter

                SequentialAnimation on opacity {
                  running: root.hasActiveJobs && root.open && !Style.reduceMotion
                  loops: Animation.Infinite
                  onRunningChanged: if (!running) activityTabPulseDot.opacity = 1.0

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

              Rectangle {
                visible: root.hasActiveJobs
                anchors.verticalCenter: parent.verticalCenter
                radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(6)) : 0
                color: Util.alpha(Commons.Color.accent, 0.18)
                border.width: 1
                border.color: Util.alpha(Commons.Color.accent, 0.44)
                implicitWidth: Math.max(activityBadgeText.implicitWidth + Style.space(7), Style.space(15))
                implicitHeight: activityBadgeText.implicitHeight + Style.space(2)

                PlainText {
                  id: activityBadgeText
                  anchors.centerIn: parent
                  text: Commons.I18n.formatNumber(root.activeJobs.length)
                  color: Commons.Color.accent
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  font.bold: true
                }
              }
            }

            MouseArea {
              id: activityTabMouse
              anchors.fill: parent
              hoverEnabled: true
              cursorShape: Qt.PointingHandCursor
              onClicked: root.selectTab("activity")
            }
          }

          // Tab 3: System
          Ui.BorderSurface {
            id: systemTabButton
            readonly property bool selected: root.activeTab === "system"
            readonly property bool hovered: systemTabMouse.containsMouse
            width: tabBarRow.width - tabBarRow.segmentWidth * 2 - tabBarRow.spacing * 2
            implicitHeight: systemTabContent.implicitHeight + Style.space(10)
            radius: Style.cornerRadius > 0 ? Math.max(0, Style.cornerRadius - Style.space(2)) : 0
            color: systemTabMouse.pressed
              ? Style.pressedFillFor(root.foregroundColor, Commons.Color.accent)
              : (selected
                ? Style.selectedFillFor(root.foregroundColor, Commons.Color.accent)
                : (hovered ? Style.hoverFillFor(root.foregroundColor, Commons.Color.accent) : "transparent"))
            borderSpec: selected
              ? (Border.controlHasWidth("selected")
                ? Border.controlSpec("selected", root.foregroundColor, Commons.Color.accent)
                : Border.flat(Util.alpha(Commons.Color.accent, 0.36), 1))
              : (hovered ? Border.controlSpec("hover-cursor", root.foregroundColor, Commons.Color.accent) : Border.none())

            Behavior on color {
              ColorAnimation { duration: Style.duration(120) }
            }

            Row {
              id: systemTabContent
              anchors.centerIn: parent
              spacing: Style.space(5)

              PlainText {
                text: root.strings.t("tab.system")
                color: systemTabButton.selected
                  ? Style.selectedStateColor(root.foregroundColor, Commons.Color.accent)
                  : (systemTabButton.hovered ? root.foregroundColor : root.dimColor)
                font.family: root.fontFamily
                font.pixelSize: Style.font.bodySmall
                font.bold: systemTabButton.selected
                anchors.verticalCenter: parent.verticalCenter
              }

              Rectangle {
                id: systemTabScanDot
                visible: root.isFileIndexScanning
                width: Style.space(5)
                height: Style.space(5)
                radius: width / 2
                color: Commons.Color.accent
                anchors.verticalCenter: parent.verticalCenter

                SequentialAnimation on opacity {
                  running: root.isFileIndexScanning && root.open && !Style.reduceMotion
                  loops: Animation.Infinite
                  onRunningChanged: if (!running) systemTabScanDot.opacity = 1.0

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

              Rectangle {
                visible: root.activeTimersCount > 0
                anchors.verticalCenter: parent.verticalCenter
                radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(6)) : 0
                color: Util.alpha(Commons.Color.accent, 0.18)
                border.width: 1
                border.color: Util.alpha(Commons.Color.accent, 0.44)
                implicitWidth: Math.max(systemTimersBadgeText.implicitWidth + Style.space(7), Style.space(15))
                implicitHeight: systemTimersBadgeText.implicitHeight + Style.space(2)

                PlainText {
                  id: systemTimersBadgeText
                  anchors.centerIn: parent
                  text: Commons.I18n.formatNumber(root.activeTimersCount)
                  color: Commons.Color.accent
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  font.bold: true
                }
              }
            }

            MouseArea {
              id: systemTabMouse
              anchors.fill: parent
              hoverEnabled: true
              cursorShape: Qt.PointingHandCursor
              onClicked: root.selectTab("system")
            }
          }
        }
      }

      Ui.PanelSeparator {
        id: headerSeparator
        foreground: root.foregroundColor
      }
    }

    // ---------- Scrollable Active Tab Viewport ----------
    ScrollView {
      id: scrollArea
      anchors.top: pinnedHeader.bottom
      anchors.topMargin: Style.space(10)
      anchors.left: parent.left
      anchors.right: parent.right
      anchors.bottom: parent.bottom
      clip: true
      ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
      ScrollBar.vertical.policy: panelColumn.implicitHeight > height ? ScrollBar.AsNeeded : ScrollBar.AlwaysOff

      Binding {
        target: scrollArea.contentItem
        property: "interactive"
        value: panelColumn.implicitHeight > scrollArea.height
      }

      Item {
        id: panelColumn
        width: scrollArea.availableWidth
        implicitHeight: root.activeTab === "activity"
          ? activityTabColumn.implicitHeight
          : (root.activeTab === "system" ? systemTabColumn.implicitHeight : nowTabColumn.implicitHeight)
        height: implicitHeight

        // =====================================================================
        // TAB 1: NOW
        // =====================================================================
        Column {
          id: nowTabColumn
          visible: root.activeTab === "now"
          width: parent.width
          spacing: Style.space(10)

          // Live Turn / Announcement Banner (when active)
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
                  active: root.open && root.activeTab === "now" && (root.isListening || root.currentState === "speaking")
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
                    interactive: root.open && root.activeTab === "now"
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
                hasCursor: root.activeTab === "now" && root.cursorActive && root.nowThreadRow >= 0 && root.cursorRow === root.nowThreadRow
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
                  if (on && root.activeTab === "now" && root.nowThreadRow >= 0) {
                    root.cursorActive = true
                    root.cursorRow = root.nowThreadRow
                    root.cursorCol = 0
                  }
                }
                onClicked: root.triggerNewTopic()
              }
            }
          }

          // Compact Active-Jobs Glance Chip -> jumps directly to Activity tab
          Ui.BorderSurface {
            id: activeJobsGlanceChip
            visible: root.hasActiveJobs
            readonly property bool hot: activeJobsGlanceMouse.containsMouse
              || (root.activeTab === "now" && root.cursorActive && root.nowJobsGlanceRow >= 0 && root.cursorRow === root.nowJobsGlanceRow)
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
                if (root.activeTab === "now" && root.nowJobsGlanceRow >= 0) {
                  root.cursorActive = true
                  root.cursorRow = root.nowJobsGlanceRow
                  root.cursorCol = 0
                }
              }
              onClicked: root.selectTab("activity")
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
                    running: root.hasActiveJobs && root.open && root.activeTab === "now" && !Style.reduceMotion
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
                  text: root.strings.tn("now.activeJobsGlance", root.activeJobs.length)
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

          // Serene Empty State when idle with no cards, active thread, or active jobs
          Item {
            id: nowEmptyState
            visible: root.currentState === "idle" && !root.hasDrawerSurfaces && !root.hasActiveThread && !root.hasActiveJobs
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
                  text: root.strings.t("empty.recentTurns")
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
            }
          }
        }

        // =====================================================================
        // TAB 2: ACTIVITY (Background Jobs + Recent Turns)
        // =====================================================================
        Column {
          id: activityTabColumn
          visible: root.activeTab === "activity"
          width: parent.width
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
                hasCursor: root.activeTab === "activity" && root.cursorActive && root.cursorRow === index

                MouseArea {
                  anchors.fill: parent
                  hoverEnabled: true
                  acceptedButtons: Qt.NoButton
                  onEntered: {
                    if (root.activeTab === "activity") {
                      root.cursorActive = true
                      root.cursorRow = jobCard.index
                      root.cursorCol = 0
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
                              running: jobCard.isRunning && root.open && root.activeTab === "activity" && !Style.reduceMotion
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
                hasCursor: root.activeTab === "activity" && root.cursorActive && root.cursorRow === (root.jobs.length + index)

                MouseArea {
                  anchors.fill: parent
                  hoverEnabled: true
                  cursorShape: Qt.PointingHandCursor
                  onEntered: {
                    if (root.activeTab === "activity") {
                      root.cursorActive = true
                      root.cursorRow = root.jobs.length + turnCard.index
                      root.cursorCol = 0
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

        // =====================================================================
        // TAB 3: SYSTEM (Voice & Presence, Brain, Presence Glow, Local File Index, Usage & Telemetry)
        // =====================================================================
        Column {
          id: systemTabColumn
          visible: root.activeTab === "system"
          width: parent.width
          spacing: Style.space(12)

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
                    hasCursor: root.activeTab === "system" && root.cursorActive && root.cursorRow === 0 && root.cursorCol === 0
                    horizontalPadding: Style.space(8)
                    verticalPadding: Style.space(4)
                    fontSize: Style.font.bodySmall
                    iconSize: Style.font.iconSmall
                    foreground: root.foregroundColor
                    accent: Commons.Color.accent
                    fontFamily: root.fontFamily
                    iconText: root.wakeEnabled ? "󰂞" : "󰂛"
                    text: root.wakeEnabled ? root.strings.t("action.wakeOn") : root.strings.t("action.wakeOff")
                    tooltipText: Model.sanitizeForSharedUi(
                      root.wakeAvailable ? root.strings.t("tooltip.wakeToggle") : root.strings.t("tooltip.wakeUnavailable"),
                      140
                    )
                    onHovered: function(on) {
                      if (on && root.activeTab === "system") {
                        root.cursorActive = true
                        root.cursorRow = 0
                        root.cursorCol = 0
                      }
                    }
                    onClicked: root.triggerWakeToggle()
                  }

                  Ui.Button {
                    id: conversationModeButton
                    width: duplexControlRow.width - duplexControlRow.toggleW - duplexControlRow.spacing
                    bordered: true
                    selected: root.conversationMode
                    hasCursor: root.activeTab === "system" && root.cursorActive && root.cursorRow === 0 && root.cursorCol === 1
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
                      if (on && root.activeTab === "system") {
                        root.cursorActive = true
                        root.cursorRow = 0
                        root.cursorCol = 1
                      }
                    }
                    onClicked: root.triggerDuplexToggle()
                  }
                }

                // Full-duplex AEC armed badge
                Rectangle {
                  id: duplexAecBadge
                  visible: root.duplexBargeInArmed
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
                      && root.activeTab === "system"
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
                        if (brainChip.isAvailable && root.activeTab === "system" && root.systemBrainRow >= 0) {
                          root.cursorActive = true
                          root.cursorRow = root.systemBrainRow
                          root.cursorCol = brainChip.index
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
                      readonly property bool hasCursor: root.activeTab === "system"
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
                          if (root.activeTab === "system") {
                            root.cursorActive = true
                            root.cursorRow = root.systemGlowRow
                            root.cursorCol = glowSegment.index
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
                || (root.activeTab === "system" && root.cursorActive && root.systemFileIndexRow >= 0 && root.cursorRow === root.systemFileIndexRow)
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
                  if (root.activeTab === "system" && root.systemFileIndexRow >= 0) {
                    root.cursorActive = true
                    root.cursorRow = root.systemFileIndexRow
                    root.cursorCol = 0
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
                      running: root.isFileIndexScanning && root.open && root.activeTab === "system" && !Style.reduceMotion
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
                  hasCursor: root.activeTab === "system" && root.cursorActive && root.systemFileIndexRow >= 0 && root.cursorRow === root.systemFileIndexRow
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
                    if (on && root.activeTab === "system" && root.systemFileIndexRow >= 0) {
                      root.cursorActive = true
                      root.cursorRow = root.systemFileIndexRow
                      root.cursorCol = 0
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
                    hasCursor: root.activeTab === "system" && root.cursorActive && root.systemUsageRow >= 0 && root.cursorRow === root.systemUsageRow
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
                      if (on && root.activeTab === "system" && root.systemUsageRow >= 0) {
                        root.cursorActive = true
                        root.cursorRow = root.systemUsageRow
                        root.cursorCol = 0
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
    }
  }
}
