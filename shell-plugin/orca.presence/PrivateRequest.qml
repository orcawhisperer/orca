import QtQuick
import Quickshell.Io

// A short-lived process per request. User text travels through stdin.
// Unload the stream collectors as soon as the caller consumes a reply.
Item {
  id: root
  visible: false
  property var request: null
  readonly property bool busy: request !== null
  signal finished(string action, var result, bool success, double started)

  function run(action, args, input) {
    if (busy) return false
    request = { action: action, args: args, input: input, started: Date.now() }
    return true
  }

  function complete(pending, data, success) {
    if (!pending || request !== pending) return
    var reply = null
    try { reply = JSON.parse(data) } catch (_) {}
    request = null
    finished(pending.action, reply, success && reply !== null, pending.started)
  }

  Loader {
    active: root.busy
    sourceComponent: Component {
      Item {
        id: job
        readonly property var pending: root.request
        Timer {
          running: true
          interval: job.pending && job.pending.action === "ask" ? 62000 : 42000
          onTriggered: Qt.callLater(root.complete, job.pending, "", false)
        }
        Process {
          id: client
          command: ["orca-ctl", "--json"].concat(job.pending ? job.pending.args : [])
          stdinEnabled: job.pending !== null && job.pending.input !== undefined
          stdout: StdioCollector { id: output; waitForEnd: true }
          stderr: StdioCollector { waitForEnd: true }
          running: true
          onStarted: {
            if (stdinEnabled && job.pending) {
              write(job.pending.input)
              stdinEnabled = false
            }
          }
          onExited: function(code) {
            Qt.callLater(root.complete, job.pending, String(output.text || ""), code === 0)
          }
        }
      }
    }
  }
}
