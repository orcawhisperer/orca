import QtQuick
import QtQuick.Controls as Controls
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui

// Instantiated only after pressing Memories. No memory list, content or
// approval is ever read from or written to the persistent shell snapshot.
Column {
  id: root
  required property var strings
  required property color foreground
  required property color warning
  required property string family
  required property double epoch
  required property string automaticMemory
  readonly property string scopeNotice: {
    if (automaticMemory === "pinned") return tr("usePinned")
    if (automaticMemory === "relevant") return tr("useRelevant")
    if (automaticMemory === "off") return tr("onRequest")
    return tr("summary")
  }
  signal closeRequested()
  signal releaseKeyboard()
  signal dismissReview(string approval)
  property bool loaded: false
  property var entries: []
  property var found: []
  property string requested: ""
  property string applied: ""
  readonly property bool searching: applied !== "" && applied === search.text.trim()
  property var selected: null
  property var review: null
  property int page: 0
  property bool pinned: false
  property bool confirming: false
  property bool outdated: false
  property bool refreshPending: false
  property string notice: ""
  property string problem: ""
  property string answer: ""
  readonly property bool editing: selected !== null
  readonly property bool existing: editing && !!selected.id
  readonly property bool reviewing: !!review
  readonly property bool typing: search.activeFocus || field.activeFocus || question.activeFocus
  readonly property bool sending: client.busy && client.request.action === "answer"
  readonly property bool dirty: editing && (field.text !== selected.content || pinned !== selected.pinned)
  readonly property int length: Array.from(field.text.trim()).length
  readonly property int pageSize: 5
  readonly property var matches: {
    if (searching) return found
    var filter = search.text.trim().toLowerCase()
    if (!filter) return entries
    return entries.filter(function(entry) {
      return (entry.category + " " + entry.content).toLowerCase().indexOf(filter) !== -1
    })
  }
  spacing: Style.space(8)

  function tr(key) {
    return strings.t("memories." + key)
  }

  function startTyping() {
    if (reviewing) question.forceActiveFocus()
    else if (editing) field.forceActiveFocus()
    else search.forceActiveFocus()
  }

  function forgetReview() {
    expiry.stop()
    if (review && review.approval) dismissReview(String(review.approval))
    review = null
    question.clear()
    answer = ""
  }

  function showList() {
    forgetReview()
    selected = null
    field.clear()
    pinned = false
    confirming = false
    outdated = false
    notice = ""
    problem = ""
    releaseKeyboard()
    idle.restart()
  }

  function reload() {
    if (client.busy) {
      refreshPending = true
      return
    }
    refreshPending = false
    client.run("list", ["memory", "list", "--limit", "200"])
  }

  // Typing filters the existing list. The explicit Find action can
  // use the on-device index. Never put the query
  // in process arguments, the persistent snapshot or a chat turn.
  function findFacts() {
    var text = search.text.trim()
    if (!text || client.busy) return
    problem = ""
    notice = ""
    if (client.run("search", ["memory", "search"], text)) {
      requested = text
      idle.restart()
    }
  }

  function clearSearch() {
    requested = ""
    applied = ""
    found = []
    page = 0
  }

  function checkSelection(items) {
    if (!existing) return
    var current = items.find(function(item) { return item.id === root.selected.id })
    if (!current || current.updated_ts_utc !== selected.updated_ts_utc) {
      if (current && dirty) {
        outdated = true
        confirming = false
      } else showList()
      problem = tr("changed")
    }
  }

  function choose(entry) {
    if (client.busy) return
    showList()
    selected = entry || { content: "", pinned: false, id: "" }
    field.text = selected.content
    pinned = selected.pinned
    if (!entry) field.forceActiveFocus()
  }

  function save() {
    if (!editing || !dirty || outdated || length < 1 || length > 400 || client.busy) return
    var args = existing
      ? ["memory", "edit", selected.id, "--if-updated", selected.updated_ts_utc, pinned ? "--pin" : "--unpin"]
      : ["memory", "add"]
    if (!existing && pinned) args.push("--pin")
    args.push("--stdin")
    client.run("save", args, field.text)
  }

  function remove() {
    if (!existing || dirty || outdated || client.busy) return
    if (!confirming) {
      confirming = true
      idle.restart()
      return
    }
    client.run("forget", ["memory", "forget", selected.id, "--if-updated", selected.updated_ts_utc])
  }

  function prepare() {
    if (existing && !dirty && !outdated && !client.busy) {
      confirming = false
      client.run("review", ["memory", "review", selected.id, "--if-updated", selected.updated_ts_utc])
    }
  }

  function ask() {
    if (!review || client.busy || !question.text.trim()) return
    problem = ""
    if (client.run("answer", ["memory", "ask", review.approval], question.text)) {
      question.clear()
      expiry.stop()
    }
  }

  function receive(key, reply, success, started) {
    idle.restart()
    if (key === "search" && (!requested || requested !== search.text.trim())) {
      if (refreshPending) reload()
      return
    }
    if (!success) {
      if (key === "answer") forgetReview()
      if (key === "list") entries = []
      if (key === "search" || key === "list") clearSearch()
      problem = String((reply && reply.message) || strings.t("desk.failed")).slice(0, 400)
      confirming = false
      notice = ""
    } else if (key === "list") {
      entries = reply.items || []
      page = Math.max(0, Math.min(page, Math.ceil(matches.length / pageSize) - 1))
      if (searching) {
        findFacts()
        return
      }
      checkSelection(entries)
    } else if (key === "search") {
      found = reply.items || []
      applied = requested
      requested = ""
      page = 0
      checkSelection(found)
    } else if (key === "review") {
      if (!existing || selected.id !== reply.item.id || selected.updated_ts_utc !== reply.item.updated_ts_utc) {
        dismissReview(reply.approval)
        showList()
        problem = tr("changed")
      } else {
        problem = ""
        notice = ""
        review = reply
        expiry.interval = Math.max(1, Math.ceil(started + reply.remaining_ms - Date.now()))
        expiry.restart()
        question.forceActiveFocus()
      }
    } else if (key === "answer") {
      if (review) {
        answer = String(reply.text || "")
        review = null
        releaseKeyboard()
      }
    } else {
      showList()
      entries = []
      page = 0
      search.clear()
      notice = tr(key === "forget" ? "removed" : "saved")
      refreshPending = true
    }
    if (refreshPending) reload()
  }

  Component.onCompleted: { loaded = true; reload() }
  onEpochChanged: {
    if (!loaded) return
    if (reviewing || answer) {
      showList()
      notice = tr("refreshed")
    }
    reload()
  }
  Timer { id: idle; running: true; interval: 120000; onTriggered: root.closeRequested() }
  Timer { id: expiry; onTriggered: { root.showList(); root.notice = root.tr("expired") } }
  PrivateRequest {
    id: client
    onFinished: function(key, reply, success, started) { root.receive(key, reply, success, started) }
  }

  component Label: PlainText {
    width: parent.width
    color: root.foreground
    font.family: root.family
    font.pixelSize: Style.font.body
    wrapMode: Text.Wrap
  }
  component Action: Ui.Button {
    bordered: true
    focusable: true
    foreground: root.foreground
    accent: Commons.Color.accent
    horizontalPadding: Style.space(9)
    verticalPadding: Style.space(5)
    fontFamily: root.family
    fontSize: Style.font.bodySmall
    enabled: !client.busy
    opacity: enabled ? 1 : 0.55
  }
  component Input: Ui.TextField {
    width: parent.width
    foreground: root.foreground
    placeholderTextColor: Util.alpha(root.foreground, 0.74)
    Accessible.name: placeholderText
    font.family: root.family
    font.pixelSize: Style.font.body
    selectByMouse: true
    onTextChanged: idle.restart()
    Keys.onEscapePressed: root.releaseKeyboard()
  }

  Row {
    width: parent.width
    spacing: Style.space(6)
    Label {
      width: parent.width - closeButton.width - parent.spacing
      anchors.verticalCenter: parent.verticalCenter
      font.bold: true
      text: root.tr(root.answer ? "answered" : root.reviewing ? "use" : root.editing ? (root.existing ? "edit" : "add") : "title")
    }
    Action {
      id: closeButton
      enabled: true
      text: root.strings.t("desk.hide")
      onClicked: root.closeRequested()
    }
  }
  Label {
    visible: !!root.problem || !!root.notice
    text: root.problem || root.notice
    color: root.problem ? Qt.tint(root.foreground, Util.alpha(root.warning, 0.3)) : Commons.Color.accent
  }

  Column {
    width: parent.width
    visible: !root.editing
    spacing: Style.space(8)
    Label {
      text: root.searching ? root.tr("possible") : root.scopeNotice
      font.pixelSize: Style.font.bodySmall
      opacity: 0.9
    }
    Row {
      width: parent.width
      spacing: Style.space(7)
      Input {
        id: search
        width: parent.width - findButton.width - addButton.width - 2 * parent.spacing
        placeholderText: root.tr("search")
        maximumLength: 400
        onTextChanged: {
          root.clearSearch()
          idle.restart()
        }
        onAccepted: root.findFacts()
      }
      Action {
        id: findButton
        height: search.implicitHeight
        enabled: !client.busy && search.text.trim().length > 0
        text: root.tr("find")
        onClicked: root.findFacts()
      }
      Action {
        id: addButton
        height: search.implicitHeight
        text: root.tr("add")
        onClicked: root.choose(null)
      }
    }
    Label {
      visible: !root.matches.length && !client.busy && !root.problem
      text: root.tr(root.searching ? "noResults" : search.text.trim() ? "tryFind" : "empty")
    }
    Repeater {
      id: rows
      model: root.matches.slice(root.page * root.pageSize, (root.page + 1) * root.pageSize)
      delegate: Rectangle {
        required property var modelData
        width: root.width
        implicitHeight: Math.max(openButton.implicitHeight, excerpt.implicitHeight) + Style.space(16)
        radius: Style.cornerRadius
        color: Util.alpha(Commons.Color.accent, 0.05)
        border.width: 1
        border.color: Util.alpha(root.foreground, 0.18)
        Label {
          id: excerpt
          anchors.left: parent.left
          anchors.leftMargin: Style.space(9)
          anchors.verticalCenter: parent.verticalCenter
          width: parent.width - openButton.width - Style.space(28)
          text: (parent.modelData.pinned ? "★ " : "") + parent.modelData.content
          maximumLineCount: 2
          elide: Text.ElideRight
        }
        Action {
          id: openButton
          anchors.right: parent.right
          anchors.rightMargin: Style.space(8)
          anchors.verticalCenter: parent.verticalCenter
          text: root.tr("open")
          onClicked: root.choose(parent.modelData)
        }
      }
    }
    Row {
      visible: root.matches.length > root.pageSize
      spacing: Style.space(8)
      Action {
        enabled: !client.busy && root.page > 0
        text: root.tr("previous")
        onClicked: { root.page--; idle.restart() }
      }
      Label {
        width: implicitWidth
        anchors.verticalCenter: parent.verticalCenter
        text: (root.page + 1) + " / " + Math.ceil(root.matches.length / root.pageSize)
      }
      Action {
        enabled: !client.busy && (root.page + 1) * root.pageSize < root.matches.length
        text: root.tr("next")
        onClicked: { root.page++; idle.restart() }
      }
    }
  }

  Column {
    width: parent.width
    visible: root.editing
    spacing: Style.space(8)
    Rectangle {
      width: parent.width
      radius: Style.cornerRadius
      height: Math.max(Style.space(72), Math.min(Style.space(178), field.implicitHeight + Style.space(4)))
      color: Util.alpha(Commons.Color.accent, 0.06)
      border.width: 1
      border.color: Util.alpha(Commons.Color.accent, field.activeFocus ? 0.85 : 0.35)
      Controls.ScrollView {
        anchors.fill: parent
        clip: true
        contentWidth: availableWidth
        Controls.ScrollBar.horizontal.policy: Controls.ScrollBar.AlwaysOff
        Controls.TextArea {
          id: field
          Accessible.name: root.tr("fact")
          placeholderText: root.tr("example")
          placeholderTextColor: Util.alpha(root.foreground, 0.7)
          selectByMouse: true
          wrapMode: TextEdit.Wrap
          textFormat: TextEdit.PlainText
          font.family: root.family
          font.pixelSize: Style.font.body
          padding: Style.space(10)
          color: root.foreground
          selectionColor: Util.alpha(Commons.Color.accent, 0.4)
          selectedTextColor: root.foreground
          readOnly: root.reviewing || root.answer !== "" || client.busy || root.outdated
          background: null
          onTextChanged: { root.confirming = false; idle.restart() }
          Keys.onEscapePressed: root.releaseKeyboard()
          Keys.onPressed: function(event) {
            if (event.modifiers & Qt.ControlModifier && event.key === Qt.Key_S && root.dirty) {
              event.accepted = true
              root.save()
            }
          }
        }
      }
    }
    Label {
      visible: !root.reviewing && !root.answer
      font.pixelSize: Style.font.bodySmall
      color: root.length > 400 ? root.warning : root.foreground
      text: (root.length + " / 400   ·   ") + root.tr(root.pinned ? "pinned" : "relevant")
    }
    Label {
      visible: !root.reviewing && !root.answer
      font.pixelSize: Style.font.bodySmall
      opacity: 0.9
      text: root.scopeNotice
    }
    Flow {
      visible: !root.reviewing && !root.answer
      width: parent.width
      spacing: Style.space(6)
      Action {
        id: pinButton
        text: root.tr(root.pinned ? "unpin" : "pin")
        enabled: !client.busy && !root.outdated
        onClicked: { root.pinned = !root.pinned; root.confirming = false; idle.restart() }
      }
      Action {
        id: saveButton
        visible: root.dirty || !root.existing
        enabled: !client.busy && !root.outdated && root.dirty && root.length > 0 && root.length <= 400
        selected: enabled
        text: root.tr("save")
        onClicked: root.save()
      }
      Action {
        id: shareButton
        visible: root.existing && !root.dirty && !root.confirming
        enabled: !client.busy && !root.outdated
        text: root.tr("use")
        onClicked: root.prepare()
      }
      Action {
        id: forgetButton
        visible: root.existing && !root.dirty
        enabled: !client.busy && !root.outdated
        text: root.tr(root.confirming ? "confirm" : "forget")
        foreground: root.confirming ? root.warning : root.foreground
        onClicked: root.remove()
      }
    }
    Label {
      visible: root.confirming
      text: root.tr("confirmHint")
    }
    Label {
      visible: root.reviewing
      color: Commons.Color.accent
      text: root.review ? root.tr(root.review.local ? "onDevice" : "toNetwork")
        .arg(root.review.model).arg(root.review.origin) : ""
    }
    Input {
      id: question
      visible: root.reviewing && !root.sending
      placeholderText: root.tr("question")
      maximumLength: 2048
      onAccepted: root.ask()
    }
    Label {
      visible: root.answer !== ""
      color: Commons.Color.accent
      font.bold: true
      text: root.tr("reply")
    }
    Label {
      visible: root.sending || root.answer !== ""
      text: root.sending ? root.tr("waiting") : root.answer
    }
    Label {
      visible: root.answer !== "" || root.dirty
      opacity: 0.86
      font.pixelSize: Style.font.bodySmall
      text: root.tr(root.dirty ? "unsaved" : "temporary")
    }
    Flow {
      width: parent.width
      spacing: Style.space(6)
      Action {
        id: onceButton
        visible: root.reviewing && !root.sending
        enabled: !client.busy && question.text.trim().length > 0
        text: root.tr(root.review && root.review.local ? "ask" : "send")
        selected: enabled
        onClicked: root.ask()
      }
      Action {
        id: backButton
        enabled: root.sending || !client.busy
        text: root.tr(root.sending ? "stop" : root.dirty ? "discard" : "back")
        onClicked: root.showList()
      }
    }
  }
}
