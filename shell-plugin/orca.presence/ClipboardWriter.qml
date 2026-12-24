import QtQuick
import Quickshell.Io
import "Model.js" as Model

// A Qt client without an input serial can see its own clipboard text while
// other Wayland clients see nothing. Let wl-copy own the selection and report
// its exit status. No displayed text in argv, process output or persistent UI.
Item {
  id: root
  visible: false
  property var request: null
  readonly property bool busy: request !== null
  signal finished(string key, bool success)

  function copy(value, key) {
    if (busy) return
    if (!Model.validCopyText(value)) {
      finished(key, false)
      return
    }
    request = { text: value, key: key }
  }

  function finish(job, success) {
    if (!job || job !== request) return
    request = null
    finished(job.key, success)
  }

  Loader {
    active: root.busy
    sourceComponent: Component {
      Item {
        id: worker
        readonly property var job: root.request
        Timer {
          running: true
          interval: 3000
          onTriggered: Qt.callLater(root.finish, worker.job, false)
        }
        Process {
          command: ["wl-copy", "--type", "text/plain;charset=utf-8"]
          stdinEnabled: true
          running: true
          onStarted: {
            if (worker.job) write(worker.job.text)
            stdinEnabled = false
          }
          onExited: function(code) {
            Qt.callLater(root.finish, worker.job, code === 0)
          }
        }
      }
    }
  }
}
