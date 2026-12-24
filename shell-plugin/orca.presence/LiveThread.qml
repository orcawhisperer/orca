import QtQuick
import Quickshell.Io
import "Model.js" as Model

// Owned by the open Now tab. A one-shot read never renews the conversation.
// Destroy the reader (including stdout) on completion. Never send copy in argv.
Item {
  id: root
  visible: false
  required property string phase
  property var view: null
  property double now: Date.now()
  readonly property int seconds: view ? Math.max(0, Math.ceil((view.until - now) / 1000)) : 0
  readonly property string draft: seconds > 0 ? view.draft : ""
  property double started: 0
  property bool dirty: false

  function refresh() {
    if (reader.active) {
      dirty = true
      return
    }
    started = Date.now()
    reader.active = true
  }

  function finish(data) {
    reader.active = false
    now = Date.now()
    if (dirty) {
      dirty = false
      Qt.callLater(root.refresh)
      return
    }
    view = Model.readLiveThread(data, started, now)
  }

  Component.onCompleted: refresh()
  onPhaseChanged: settle.restart()
  Timer { id: settle; interval: 100; onTriggered: root.refresh() }
  Timer {
    running: root.view !== null
    repeat: true
    interval: root.view ? Math.max(1, Math.min(1000, root.view.until - root.now)) : 1000
    onTriggered: {
      root.now = Date.now()
      if (!root.seconds) root.view = null
    }
  }
  Loader {
    id: reader
    active: false
    sourceComponent: Component {
      Item {
        Timer { interval: 2500; running: true; onTriggered: root.finish("") }
        Process {
          command: ["orca-ctl", "--json", "thread"]
          running: true
          stdout: StdioCollector { id: result; waitForEnd: true }
          onExited: function(code) { root.finish(code === 0 ? result.text : "") }
        }
      }
    }
  }
}
