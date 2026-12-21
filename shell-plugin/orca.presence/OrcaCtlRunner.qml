import QtQuick
import Quickshell.Io
import "Model.js" as Model

// Reusable single-flight runner for argv-only `orca-ctl <args>` invocations.
// Encapsulates Process execution, double-click/overlap guard, watchdog timeout,
// stdout/stderr error extraction, optional auto-clearing inline error state,
// and optional post-success hold/badge state.
Item {
  id: root
  visible: false
  width: 0
  height: 0

  // Configuration
  property int timeoutMs: 8000
  property int errorClearMs: 5000
  property int successHoldMs: 0
  property bool reportErrors: false
  property string errorFallbackTemplate: ""
  property string timeoutMessage: ""

  // Observable state
  readonly property string output: _stdoutBuf || String(stdoutCollector.text || "")
  readonly property bool running: proc.running
  readonly property bool busy: proc.running
  property string activeKey: ""
  property var activeContext: null
  property string lastSucceededKey: ""
  property var lastSucceededContext: null
  property string errorText: ""
  property bool lastTimedOut: false

  // Internal stream & completion tracking
  property string _stdoutBuf: ""
  property string _stderrBuf: ""
  property bool _lastFailed: false
  property int _lastExitCode: 0
  property bool _timedOutPending: false

  signal started(string key, var context)
  signal succeeded(string key, var context)
  signal failed(string key, int exitCode, string message, var context)
  signal timedOut(string key, var context)
  signal finished(string key, int exitCode, bool didTimeout, string message, var context)

  function _formatFallbackError(exitCode) {
    if (errorFallbackTemplate === "") return ""
    return errorFallbackTemplate.indexOf("%1") >= 0
      ? errorFallbackTemplate.arg(exitCode)
      : errorFallbackTemplate
  }

  function _refreshErrorFromBuffers() {
    var stderrText = _stderrBuf !== "" ? _stderrBuf : String(stderrCollector.text || "")
    var stdoutText = _stdoutBuf !== "" ? _stdoutBuf : String(stdoutCollector.text || "")
    var reason = Model.extractProcessError(stderrText, stdoutText)
    var msg = reason !== "" ? reason : _formatFallbackError(_lastExitCode)
    if (reportErrors && msg !== "") {
      showError(msg)
    }
    return msg
  }

  function clearError() {
    errorClearTimer.stop()
    errorText = ""
    _lastFailed = false
  }

  function showError(message) {
    var clean = Model.boundedString(message, Model.MAX_PROCESS_ERROR)
    errorText = clean !== "" ? clean : _formatFallbackError(1)
    if (errorText !== "" && errorClearMs > 0) {
      errorClearTimer.restart()
    }
  }

  function clearSuccessHold() {
    successHoldTimer.stop()
    lastSucceededKey = ""
    lastSucceededContext = null
  }

  function runArgv(argv, key, context) {
    var list = Model.asList(argv)
    if (list.length < 2 || list[0] !== "orca-ctl") return false
    var args = []
    for (var i = 1; i < list.length; i++) {
      args.push(list[i])
    }
    return run(args, key, context)
  }

  function run(args, key, context) {
    if (proc.running) return false
    var argList = Model.asList(args)
    if (argList.length === 0) return false

    var cmd = ["orca-ctl"]
    for (var i = 0; i < argList.length; i++) {
      var item = argList[i]
      if (typeof item !== "string" || item.indexOf("\x00") !== -1) return false
      cmd.push(item)
    }

    clearError()
    clearSuccessHold()
    _stdoutBuf = ""
    _stderrBuf = ""
    _lastFailed = false
    _lastExitCode = 0
    _timedOutPending = false
    lastTimedOut = false

    activeKey = typeof key === "string" ? key : ""
    activeContext = context !== undefined ? context : null

    if (timeoutMs > 0) {
      timeoutTimer.restart()
    }
    proc.command = cmd
    proc.running = true
    started(activeKey, activeContext)
    return true
  }

  Timer {
    id: timeoutTimer
    interval: Math.max(100, root.timeoutMs)
    repeat: false
    onTriggered: {
      var key = root.activeKey
      var ctx = root.activeContext
      if (proc.running) {
        root._timedOutPending = true
        proc.running = false
      } else {
        root._timedOutPending = false
      }
      root.activeKey = ""
      root.activeContext = null
      root._lastFailed = false
      root.lastTimedOut = true
      if (root.reportErrors && root.timeoutMessage !== "") {
        root.showError(root.timeoutMessage)
      }
      root.timedOut(key, ctx)
      root.finished(key, -1, true, root.timeoutMessage, ctx)
    }
  }

  Timer {
    id: errorClearTimer
    interval: Math.max(100, root.errorClearMs)
    repeat: false
    onTriggered: root.clearError()
  }

  Timer {
    id: successHoldTimer
    interval: Math.max(100, root.successHoldMs)
    repeat: false
    onTriggered: root.clearSuccessHold()
  }

  Process {
    id: proc
    running: false

    stdout: StdioCollector {
      id: stdoutCollector
      waitForEnd: true
      onStreamFinished: {
        root._stdoutBuf = String(text || "")
        if (root._lastFailed && root.reportErrors) root._refreshErrorFromBuffers()
      }
    }

    stderr: StdioCollector {
      id: stderrCollector
      waitForEnd: true
      onStreamFinished: {
        root._stderrBuf = String(text || "")
        if (root._lastFailed && root.reportErrors) root._refreshErrorFromBuffers()
      }
    }

    onExited: function(exitCode, exitStatus) {
      timeoutTimer.stop()
      var key = root.activeKey
      var ctx = root.activeContext
      root.activeKey = ""
      root.activeContext = null

      if (root._timedOutPending) {
        root._timedOutPending = false
        return
      }

      if (exitCode === 0) {
        root._lastFailed = false
        root.clearError()
        if (root.successHoldMs > 0) {
          root.lastSucceededKey = key
          root.lastSucceededContext = ctx
          successHoldTimer.restart()
        }
        root.succeeded(key, ctx)
        root.finished(key, 0, false, "", ctx)
        return
      }

      root._lastFailed = true
      root._lastExitCode = exitCode
      var msg = root._refreshErrorFromBuffers()
      root.failed(key, exitCode, msg, ctx)
      root.finished(key, exitCode, false, msg, ctx)
    }
  }
}
