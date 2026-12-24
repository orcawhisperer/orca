import QtQuick
import Quickshell
import Quickshell.Io
import "Model.js" as Model

// Reactive state store for orca.presence.
// Watches $XDG_STATE_HOME/orca/ui_state.json via FileView (zero polling), and
// watches $XDG_RUNTIME_DIR/orca/level ONLY while listening or speaking.
Item {
  id: root
  visible: false

  readonly property string homeDir: Quickshell.env("HOME") || ""
  readonly property string stateHome: Quickshell.env("XDG_STATE_HOME") || (homeDir + "/.local/state")
  readonly property string runtimeDir: Quickshell.env("XDG_RUNTIME_DIR") || "/tmp"

  readonly property string statePath: stateHome + "/orca/ui_state.json"
  readonly property string levelPath: runtimeDir + "/orca/level"

  property var snapshot: Model.defaultState()
  property bool stateLoaded: false
  property real audioLevel: 0.0

  readonly property string state: snapshot.state
  readonly property string triggerMode: snapshot.trigger_mode
  readonly property string transcript: snapshot.transcript
  readonly property string reply: snapshot.reply
  readonly property string route: snapshot.route
  readonly property string locality: snapshot.locality
  readonly property string modelId: snapshot.model_id
  readonly property string toolName: snapshot.tool_name
  readonly property string errorMessage: snapshot.error_message
  readonly property var ttfaMs: snapshot.ttfa_ms
  readonly property var totalMs: snapshot.total_ms
  readonly property string ttsEngine: snapshot.tts_engine
  readonly property bool wakeEnabled: snapshot.wake_enabled
  readonly property bool wakeFullAssistant: snapshot.wake_full_assistant
  readonly property bool wakeAvailable: snapshot.wake_available
  readonly property string wakePhrase: snapshot.wake_phrase || ""
  readonly property int statsTurnsTotal: snapshot.stats_turns_total
  readonly property real statsT0HitRatePct: snapshot.stats_t0_hit_rate_pct
  readonly property var statsP50TtfaMs: snapshot.stats_p50_ttfa_ms
  readonly property double updatedAtMs: snapshot.updated_at_ms
  readonly property double seq: snapshot.seq
  readonly property double draftEpoch: snapshot.draft_epoch
  readonly property var controlGuide: snapshot.control_guide
  readonly property double memoryEpoch: snapshot.memory_epoch
  readonly property var recentTurns: snapshot.recent_turns
  readonly property var activeJobs: snapshot.active_jobs
  readonly property var recentJobs: snapshot.recent_jobs
  readonly property int activeJobCount: activeJobs ? activeJobs.length : 0
  readonly property var jobAnnouncement: snapshot.job_announcement
  // Preserved across unrelated ui_state.json snapshots (e.g. speaking -> done -> idle
  // or background job ticks) so ApprovalOverlay, GlanceCard, and Drawer SurfaceRenderer
  // buttons never flicker or tear down mid-interaction when surface_id + nonce are unchanged.
  property var activeOverlay: null
  property var activeGlance: null
  property var drawerSurfaces: []
  property var usageSummary: Model.defaultUsageSummary()
  property var fileIndexSummary: null
  property int _openPanelCount: 0
  readonly property bool panelOpen: _openPanelCount > 0
  readonly property int drawerSurfaceCount: drawerSurfaces ? drawerSurfaces.length : 0
  readonly property bool hasPendingAttention: activeOverlay !== null || drawerSurfaceCount > 0
  readonly property int activeThreadTurns: snapshot.active_thread_turns
  readonly property var discourseMode: snapshot.discourse_mode
  readonly property bool browserConnected: snapshot.browser_connected === true
  readonly property string browserActivity: snapshot.browser_activity || ""
  readonly property bool browserActive: Model.isBrowserActive(snapshot)
  readonly property bool conversationMode: snapshot.conversation_mode === true
  readonly property bool duplexBargeInArmed: snapshot.duplex_barge_in_armed === true
  readonly property bool awaitingFollowup: snapshot.awaiting_followup === true
  readonly property string brainProvider: snapshot.brain_provider || ""
  readonly property string brainModel: snapshot.brain_model || ""
  readonly property string brainLabel: snapshot.brain_label || ""
  property var brainOptions: []
  readonly property string glowMode: snapshot.glow_mode || "pill"
  signal previewRequested()
  readonly property string runtimeMode: Model.normalizeRuntimeMode(snapshot.runtime_mode)
  readonly property string runtimeModeLabel: snapshot.runtime_mode_label || ""
  readonly property bool localAvailable: snapshot.local_available === true
  readonly property bool cloudLiveAvailable: snapshot.cloud_live_available === true
  readonly property bool pillVisible: Model.pillVisible(snapshot)
  readonly property bool pillGlowActive: Model.pillGlowActive(snapshot)
  readonly property bool edgeGlowActive: Model.edgeGlowActive(snapshot)

  readonly property bool active: state !== "idle"
  readonly property bool busy: Model.isBusyState(state)
  readonly property bool watchLevel: state === "listening" || state === "speaking" || awaitingFollowup

  function registerPanelOpen(isOpen) {
    _openPanelCount = Math.max(0, _openPanelCount + (isOpen ? 1 : -1))
  }

  function applyStateJson(rawText) {
    var next = Model.parseUiState(rawText)
    if (!Model.shouldApplySnapshot(snapshot, next, stateLoaded)) {
      return
    }
    snapshot = next
    if (!Model.isSameSurface(activeOverlay, next.active_overlay)) {
      activeOverlay = next.active_overlay
    }
    if (!Model.isSameSurface(activeGlance, next.active_glance)) {
      activeGlance = next.active_glance
    }
    if (!Model.areSameSurfaceLists(drawerSurfaces, next.drawer_surfaces)) {
      drawerSurfaces = next.drawer_surfaces
    }
    if (!Model.isSameUsageSummary(usageSummary, next.usage_summary)) {
      usageSummary = next.usage_summary
    }
    if (!Model.isSameFileIndexSummary(fileIndexSummary, next.file_index_summary)) {
      fileIndexSummary = next.file_index_summary
    }
    if (!Model.isSameBrainOptions(brainOptions, next.brain_options)) {
      brainOptions = next.brain_options
    }
    stateLoaded = true
    if (!watchLevel && audioLevel !== 0.0) {
      audioLevel = 0.0
    }
  }

  function resetMissingState() {
    snapshot = Model.defaultState()
    if (activeOverlay !== null) activeOverlay = null
    if (activeGlance !== null) activeGlance = null
    if (drawerSurfaces.length > 0) drawerSurfaces = []
    usageSummary = Model.defaultUsageSummary()
    if (fileIndexSummary !== null) fileIndexSummary = null
    if (brainOptions.length > 0) brainOptions = []
    stateLoaded = false
    audioLevel = 0.0
  }

  onWatchLevelChanged: {
    if (!watchLevel) {
      audioLevel = 0.0
    } else {
      levelFile.reload()
    }
  }

  Component.onCompleted: {
    var initial = stateFile.text()
    if (initial && initial.length > 0) {
      applyStateJson(initial)
    }
  }

  FileView {
    id: stateFile
    path: root.statePath
    watchChanges: true
    blockLoading: true
    printErrors: false
    onLoaded: root.applyStateJson(text())
    onFileChanged: reload()
    onLoadFailed: root.resetMissingState()
  }

  FileView {
    id: levelFile
    path: root.watchLevel ? root.levelPath : ""
    watchChanges: root.watchLevel
    printErrors: false
    onLoaded: {
      if (root.watchLevel) root.audioLevel = Model.parseLevel(text())
      else root.audioLevel = 0.0
    }
    onFileChanged: {
      if (root.watchLevel) reload()
    }
    onLoadFailed: root.audioLevel = 0.0
  }
}
