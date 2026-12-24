import QtQuick
import QtQuick.Controls as Controls
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui
import "Model.js" as Model

// Created only inside the open Now tab. The shared UI snapshot never carries
// note text, approval identifiers or the document. Reveal these on demand.
Column {
  id: root
  required property var strings
  required property color foreground
  required property color warning
  required property string family
  required property string phase
  required property string mode
  required property var editBuffer
  required property double epoch
  required property double memoryEpoch
  property bool memoryOpen: false
  property var info: null
  property var review: null
  property var result: null
  readonly property bool reading: result !== null
  readonly property bool canRead: !!info && info.result_ms > 0 && !!info.result_id
  property string document: ""
  property string revision: ""
  property string answer: ""
  property string answerRule: ""
  readonly property bool hasChatNote: !!info && info.chat_note_ms > 0
  property double noteUntil: 0
  property int noteSeconds: 0
  property string stagedNote: ""
  readonly property bool canStageNote: hasChatNote && noteSeconds > 0 && !client.busy && prompt.text === ""
  property string problem: ""
  property double until: 0
  property bool confirmingClear: false
  readonly property bool editing: revision !== ""
  readonly property bool typing: memory.item ? memory.item.typing : (prompt.activeFocus || editor.activeFocus)
  readonly property bool reviewing: review !== null
  readonly property bool reviewingEdit: reviewing && !!review.edit_instruction
  readonly property bool viewing: reading || reviewing || editing
  readonly property bool expanded: memoryOpen || viewing || answer !== "" || problem !== ""
  readonly property bool canReview: !!info && info.review_ms > 0
  readonly property bool canEdit: !!info && info.draft_ms > 0
  readonly property bool canRestore: editing && canEdit && info.undo_ms > 0 && revision === info.revision
    && !dirty && !canReview && !confirmingClear
  readonly property bool canResume: canEdit && editBuffer.matches(info.revision)
  readonly property bool waiting: client.busy && client.request.action !== "status"
  readonly property bool conflict: editing && !!info && revision !== info.revision && dirty
  readonly property bool dirty: editing && editor.text !== document
  readonly property bool canSuggest: !!info && !client.busy && !expanded && prompt.text === ""
  readonly property string destination: {
    if (!info || !mode) return strings.t("desk.unknown")
    if (!info.configured) return strings.t("desk.setup")
    if (mode === "cloud") return strings.t("desk.cloud").arg(info.model)
    if (mode === "local" && info.local) return strings.t("desk.local").arg(info.model)
    if (mode !== "hybrid") return strings.t("desk.unknown")
    return strings.t(info.local ? "desk.hybridLocal" : "desk.hybridRemote").arg(info.model)
  }
  signal releaseKeyboard()
  spacing: Style.space(7)

  // Stage a request for editing. Never overwrite typed text, submit on
  // selection or create a tool call without a separate Ask or Enter.
  function stageExample(value) {
    if (!canSuggest || !value) return
    prompt.text = value
    prompt.forceActiveFocus()
    prompt.selectAll()
  }

  // Fill a request for the user to review. Never clear a note on a
  // shortcut click, or replace anything the user is already composing.
  function stageNote(remove) {
    if (!canStageNote || Date.now() >= noteUntil) return
    prompt.text = remove ? "Forget my chat note." : "Read my chat note."
    stagedNote = prompt.text
    prompt.forceActiveFocus()
    prompt.selectAll()
  }

  function expireNote() {
    noteUntil = 0
    noteSeconds = 0
    if (stagedNote && stagedNote === prompt.text) prompt.clear()
    stagedNote = ""
    if (answerRule === "chat_note_read") answer = ""
  }

  function startTyping() {
    if (memory.item) memory.item.startTyping()
    else if (editing) editor.forceActiveFocus()
    else if (!viewing) prompt.forceActiveFocus()
  }

  function openMemories() {
    if (client.busy || viewing) return
    answer = ""
    problem = ""
    releaseKeyboard()
    memoryOpen = true
  }

  function closeMemories() {
    if (memory.item) memory.item.forgetReview()
    memoryOpen = false
    releaseKeyboard()
    refresh()
  }

  function refresh() {
    if (client.busy || metadata.busy) {
      settle.restart()
      return
    }
    metadata.run("status", ["draft", "status"])
  }

  function send() {
    if (!prompt.text.trim() || client.busy) return
    if (stagedNote && Date.now() >= noteUntil) {
      expireNote()
      refresh()
      return
    }
    if (client.run("ask", ["ask", "--no-tts", "--stdin"], prompt.text)) {
      prompt.clear()
      problem = ""
      answer = ""
    }
  }

  function action(key) {
    if (client.busy) return
    var args = ["draft", key]
    var input
    if (key === "result" || key === "discard") {
      if (!canRead || (key === "discard" && (!reading || result.revision !== info.result_id))) return
      args = ["result", "--if-revision", info.result_id]
      if (key === "discard") args.push("--discard")
    } else if (key === "approve" || key === "dismiss") {
      if (!review || Date.now() >= until) {
        hideText()
        refresh()
        return
      }
      args.push(review.approval)
    } else if (key === "replace" || key === "clear" || key === "undo") {
      if (key === "undo" && !canRestore) return
      if (!editing || conflict || Date.now() >= until) return
      if (key === "clear" && !confirmingClear) {
        confirmingClear = true
        return
      }
      args.push("--if-revision", revision)
      if (key === "replace") input = editor.text
    }
    if (client.run(key, args, input)) {
      answer = ""
      problem = ""
      confirmingClear = false
    }
  }

  function copyVisibleText() {
    if (!visible || (!editing && !reading) || client.busy || Date.now() >= until) return
    confirmingClear = false
    if (problem === strings.t("desk.copyFailed")) problem = ""
    copied.stop()
    clipboard.copy(editor.text, "desk")
  }

  ClipboardWriter {
    id: clipboard
    onFinished: function(key, success) {
      if (!root.viewing) return
      if (success) {
        copied.restart()
      } else {
        copied.stop()
        root.problem = root.strings.t("desk.copyFailed")
        forget.restart()
      }
    }
  }

  function rememberEdit() {
    if (!editing || conflict || waiting) return
    if (editor.text !== document) editBuffer.keep(revision, editor.text, until)
    else if (editBuffer.matches(revision)) editBuffer.discard()
  }

  function hideText() {
    if (editing) editBuffer.discard()
    if (problem === strings.t("desk.copyFailed")) problem = ""
    expiry.stop()
    review = null
    result = null
    revision = ""
    document = ""
    editor.clear()
    until = 0
    confirmingClear = false
    releaseKeyboard()
  }

  function setExpiry(when) {
    until = when
    if (editing && dirty && !conflict) editBuffer.keep(revision, editor.text, until)
    expiry.interval = Math.max(1, Math.ceil(until - Date.now()))
    expiry.restart()
  }

  function receive(key, reply, success, started) {
    if (key === "status") {
      var previous = info && info.chat_revision
      info = success && reply.kind === "draft_status" ? reply : null
      if ((previous && (!info || previous !== info.chat_revision) && answerRule !== "chat_note_forget")
          || (answerRule === "chat_note_read" && !info)) answer = ""
      if ((noteUntil > 0 && !hasChatNote) || (previous && (!info || previous !== info.chat_revision))) expireNote()
      if (info) editBuffer.validate(info)
      if (reading && (!canRead || result.revision !== info.result_id)) hideText()
      if (reviewing && (!canReview || review.review_id !== info.review_id)) hideText()
      if (editing && info && (!canEdit || (!conflict && revision !== info.revision))) {
        hideText()
        problem = strings.t("desk.changed")
        forget.restart()
      }
      if (editing && canEdit && !conflict) setExpiry(started + info.draft_ms)
      if (hasChatNote) {
        noteUntil = started + info.chat_note_ms
        noteSeconds = Math.max(0, Math.ceil((noteUntil - Date.now()) / 1000))
        noteExpiry.interval = Math.max(1, Math.ceil(noteUntil - Date.now()))
        noteExpiry.restart()
      } else noteExpiry.stop()
      if (canRead || canReview || canEdit) {
        metadataExpiry.interval = Math.max(1, Math.min(info.review_ms || Infinity, info.draft_ms || Infinity,
          info.undo_ms || Infinity, info.result_ms || Infinity))
        metadataExpiry.restart()
      } else {
        metadataExpiry.stop()
      }
      return
    }
    if (!success) {
      if (reviewing || reading) hideText()
      problem = String((reply && (reply.error_text || reply.message)) || strings.t("desk.failed")).slice(0, 512)
    } else if (reply.kind === "local_result") {
      if (canRead && info.result_id === reply.revision && started + reply.remaining_ms > Date.now()) {
        result = reply
        editor.text = result.text
        setExpiry(started + reply.remaining_ms)
      }
    } else if (reply.kind === "draft_preview" && reply.remaining_ms > 0) {
      review = reply
      editor.text = review.excerpt
      setExpiry(started + reply.remaining_ms)
    } else if (reply.kind === "draft" && reply.text) {
      review = null
      revision = reply.revision
      document = reply.text
      // Resumption requires both an explicit open and a fresh daemon read
      // of the same revision. Never silently overwrite a newer version.
      editor.text = key === "show" && editBuffer.matches(revision)
        ? editBuffer.pending.text : document
      // Replace this conservative deadline with fresh metadata immediately.
      setExpiry(started + Math.min(5000, key === "show" && info ? info.draft_ms : 5000))
      if (key === "replace") {
        answer = strings.t("desk.saved")
        hideText()
      }
    } else if (key === "ask") {
      answerRule = String(reply.matched_rule || "")
      // Keep private draft text in the dedicated editor and out of chat.
      answer = reply.matched_rule === "unsent_draft" && reply.model_id
        ? strings.t("desk.ready") : String(reply.reply_text || reply.message || "")
    } else {
      hideText()
      answer = String(reply.message || "")
    }
    if (answer || problem) forget.restart()
    settle.restart()
  }

  Component.onCompleted: refresh()
  onEpochChanged: settle.restart()
  onModeChanged: {
    expireNote()
    answer = ""
    info = null
    settle.restart()
  }
  onPhaseChanged: if (phase === "idle" || phase === "done" || phase === "cancelled") settle.restart()
  // A background refresh must not disable a button or swallow Return.
  PrivateRequest {
    id: metadata
    onFinished: function(key, reply, success, started) {
      if (client.busy || settle.running) settle.restart()
      else root.receive(key, reply, success, started)
    }
  }
  PrivateRequest { id: client; onFinished: function(key, reply, success, started) { root.receive(key, reply, success, started) } }
  Timer { id: copied; interval: 1800 }
  Timer {
    id: noteExpiry
    onTriggered: {
      root.expireNote()
      root.refresh()
    }
  }
  Timer {
    interval: 1000
    running: root.hasChatNote && root.noteUntil > 0
    repeat: true
    onTriggered: root.noteSeconds = Math.max(0, Math.ceil((root.noteUntil - Date.now()) / 1000))
  }
  Timer { id: metadataExpiry; onTriggered: root.refresh() }
  Timer { id: settle; interval: 150; onTriggered: root.refresh() }
  Timer { id: forget; interval: 60000; onTriggered: { root.answer = ""; root.problem = "" } }
  Timer { id: expiry; onTriggered: { root.hideText(); root.refresh() } }

  component Caption: PlainText {
    width: parent.width
    color: root.foreground
    font.family: root.family
    font.pixelSize: Style.font.body
    wrapMode: Text.Wrap
  }
  component Action: Ui.Button {
    focusable: true
    bordered: true
    foreground: root.foreground
    accent: Commons.Color.accent
    horizontalPadding: Style.space(9)
    verticalPadding: Style.space(5)
    fontFamily: root.family
    fontSize: Style.font.bodySmall
    enabled: !client.busy
    opacity: enabled ? 1 : 0.55
  }

  PrivateRequest { id: dismiss }
  Loader {
    id: memory
    width: parent.width
    active: root.memoryOpen
    sourceComponent: MemoryDesk {
      strings: root.strings
      foreground: root.foreground
      warning: root.warning
      family: root.family
      epoch: root.memoryEpoch
      automaticMemory: root.info && root.mode ? (root.info.automatic_memory || "") : ""
      onReleaseKeyboard: root.releaseKeyboard()
      onCloseRequested: root.closeMemories()
      onDismissReview: function(approval) { dismiss.run("dismiss", ["memory", "dismiss", approval]) }
    }
  }

  Row {
    width: parent.width
    visible: !root.memoryOpen && !root.viewing
    spacing: Style.space(7)
    Ui.TextField {
      id: prompt
      width: parent.width - submit.width - parent.spacing
      foreground: root.foreground
      placeholderText: root.strings.t("desk.prompt")
      placeholderTextColor: Util.alpha(root.foreground, 0.74)
      Accessible.name: root.strings.t("desk.ask")
      font.family: root.family
      font.pixelSize: Style.font.body
      maximumLength: 8192
      selectByMouse: true
      onTextChanged: if (text !== root.stagedNote) root.stagedNote = ""
      onAccepted: root.send()
      Keys.onEscapePressed: root.releaseKeyboard()
    }
    Action {
      id: submit
      height: prompt.implicitHeight
      selected: enabled
      enabled: !client.busy && prompt.text.trim().length > 0
      text: root.strings.t("desk.ask")
      onClicked: root.send()
    }
  }

  Row {
    width: parent.width
    spacing: Style.space(7)
    visible: !root.memoryOpen && !root.viewing
    Caption {
      width: parent.width - memoryButton.width - recentButton.width - 2 * parent.spacing
      anchors.verticalCenter: parent.verticalCenter
      text: root.destination
      font.pixelSize: Style.font.bodySmall
      opacity: 0.9
      maximumLineCount: 2
      elide: Text.ElideMiddle
    }
    Action {
      id: recentButton
      text: root.strings.t("desk.recent")
      enabled: !client.busy && (root.phase === "idle" || root.phase === "done")
      onClicked: {
        root.problem = ""
        root.answer = ""
        client.run("ask", ["ask", "--no-tts", "--stdin"], "Show recent actions")
      }
    }
    Action {
      id: memoryButton
      iconText: "󰧑"
      text: root.strings.t("memories.title")
      onClicked: root.openMemories()
    }
  }
  Caption {
    visible: root.problem !== "" || root.waiting
    color: root.problem ? Qt.tint(root.foreground, Util.alpha(root.warning, 0.32)) : Commons.Color.accent
    text: root.waiting ? root.strings.t("state.toolRunning") : root.problem
  }
  Caption {
    visible: root.answer !== ""
    text: root.answer
  }
  Column {
    visible: root.hasChatNote && root.noteSeconds > 0 && !root.memoryOpen && !root.viewing
    width: parent.width
    spacing: Style.space(6)
    Caption {
      text: root.strings.t("desk.chatNote").arg(Model.formatThreadTime(root.noteSeconds))
      font.pixelSize: Style.font.bodySmall
    }
    Flow {
      width: parent.width
      spacing: Style.space(6)
      Action {
        id: readNoteButton
        text: root.strings.t("desk.readNote")
        enabled: root.canStageNote
        onClicked: root.stageNote(false)
      }
      Action {
        id: forgetNoteButton
        text: root.strings.t("desk.forgetNote")
        enabled: root.canStageNote
        onClicked: root.stageNote(true)
      }
    }
  }
  Flow {
    width: parent.width
    spacing: Style.space(6)
    visible: !root.memoryOpen && !root.viewing && (root.canRead || root.canReview || root.canEdit)
    Action {
      visible: root.canRead
      text: root.strings.t("desk.result")
      onClicked: root.action("result")
    }
    Action {
      visible: root.canReview
      text: root.strings.t(root.info && root.info.review_edit ? "desk.reviewEdit" : "desk.review")
      onClicked: root.action("preview")
    }
    Action {
      visible: root.canEdit
      text: root.strings.t(root.canResume ? "desk.resume" : "desk.edit")
      onClicked: root.action("show")
    }
  }

  Column {
    width: parent.width
    spacing: Style.space(7)
    visible: root.viewing
    Caption {
      visible: root.reviewingEdit
      text: root.strings.t("desk.editRequest")
      font.bold: true
    }
    Caption {
      visible: root.reviewingEdit
      text: root.reviewingEdit ? root.review.edit_instruction : ""
    }
    Caption {
      text: root.reading ? root.result.label : root.strings.t(root.reviewing && !root.reviewingEdit ? "desk.source" : "desk.draft")
      font.bold: true
      color: Commons.Color.accent
    }
    Caption {
      visible: root.reviewing && !root.reviewingEdit
      text: root.review && root.review.path ? root.review.path : ""
      maximumLineCount: 3
      elide: Text.ElideMiddle
    }
    Rectangle {
      width: parent.width
      radius: Style.cornerRadius
      height: Math.max(Style.space(66), Math.min(Style.space(192), editor.implicitHeight + Style.space(4)))
      color: Util.alpha(Commons.Color.accent, 0.06)
      border.width: 1
      border.color: Util.alpha(Commons.Color.accent, editor.activeFocus ? 0.85 : 0.35)
      Controls.ScrollView {
        anchors.fill: parent
        clip: true
        contentWidth: availableWidth
        Controls.ScrollBar.horizontal.policy: Controls.ScrollBar.AlwaysOff
        Controls.TextArea {
          id: editor
          selectByMouse: true
          Accessible.name: root.reading ? root.result.label : root.strings.t(root.reviewing ? "desk.source" : "desk.draft")
          onTextChanged: {
            clipboard.request = null
            copied.stop()
            root.confirmingClear = false
            root.rememberEdit()
          }
          wrapMode: TextEdit.Wrap
          textFormat: TextEdit.PlainText
          font.family: root.family
          font.pixelSize: Style.font.body
          padding: Style.space(9)
          color: root.foreground
          selectionColor: Util.alpha(Commons.Color.accent, 0.42)
          selectedTextColor: root.foreground
          readOnly: !root.editing || root.waiting
          background: null
          Keys.onEscapePressed: root.releaseKeyboard()
          Keys.onPressed: function(event) {
            if (event.modifiers & Qt.ControlModifier && event.key === Qt.Key_S && root.dirty) {
              event.accepted = true
              root.action("replace")
            }
          }
        }
      }
    }
    Caption {
      font.pixelSize: Style.font.bodySmall
      text: root.reading ? root.strings.t("desk.untrusted") : root.review
        ? root.strings.t(root.reviewingEdit ? "desk.shareEdit" : root.review.local ? "desk.use" : "desk.share").arg(root.review.model)
          + (root.review.origin ? " " + root.review.origin : "")
          + (root.review.truncated ? " " + root.strings.t("desk.excerpt") : "")
        : root.strings.t(root.conflict ? "desk.conflict" : root.dirty ? "desk.unsaved" : "desk.private")
    }
    Caption {
      visible: root.editing || root.reading
      font.pixelSize: Style.font.bodySmall
      text: root.strings.t("desk.history")
    }
    Flow {
      width: parent.width
      spacing: Style.space(6)
      Action {
        id: copyButton
        visible: root.editing || root.reading
        enabled: !client.busy && !clipboard.busy && editor.text.trim() !== ""
        text: root.strings.t(copied.running ? "thread.copied" : "thread.copy")
        onClicked: root.copyVisibleText()
      }
      Action {
        visible: root.reading
        text: root.strings.t("desk.discard")
        onClicked: root.action("discard")
      }
      Action {
        visible: root.reviewing
        selected: true
        text: root.strings.t("desk.approve")
        onClicked: root.action("approve")
      }
      Action {
        visible: root.reviewing
        text: root.strings.t(root.reviewingEdit ? "desk.declineEdit" : "desk.dismiss")
        onClicked: root.action("dismiss")
      }
      Action {
        visible: root.editing
        text: root.strings.t("desk.save")
        enabled: !client.busy && root.dirty && !root.conflict && editor.text.trim().length > 0
        selected: enabled
        onClicked: root.action("replace")
      }
      Action {
        visible: root.canRestore
        enabled: !client.busy
        text: root.strings.t("desk.restore")
        onClicked: root.action("undo")
      }
      Action {
        visible: root.editing
        enabled: !client.busy && !root.conflict
        text: root.strings.t(root.confirmingClear ? "desk.confirm" : "desk.clear")
        onClicked: root.action("clear")
      }
      Action {
        text: root.strings.t(root.dirty ? "desk.undo" : "desk.hide")
        onClicked: root.hideText()
      }
    }
  }
}
