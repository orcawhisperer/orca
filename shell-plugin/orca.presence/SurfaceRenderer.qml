import QtQuick
import Quickshell
import Quickshell.Io
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui
import "Model.js" as Model

// Audited A2UI v1.1 Declarative QML Catalog Renderer ("Data, Not Code").
//
// Security & stability invariants:
// - Strictly renders ONLY the 13 audited catalog primitives:
//   card, column, row, text, badge, key_value, code_block, divider, button,
//   progress_bar, metric_tile, list_row, copy_button.
// - Strictly static declarative QML components with zero dynamic QML
//   evaluation. Only plain text, including selectable review fields.
// - Unknown component types are safely ignored.
// - Recursion depth (<= 6) and total component count (<= 64) are enforced in
//   Model.js before rendering and guarded again here.
// - Button and hotkey actions validate surfaceId, actionId, and nonce via
//   Model.isSafeSurfaceId / isSafeActionId / isSafeNonce and execute argv-only
//   ["orca-ctl", "ui-action", surfaceId, actionId, nonce] with a single-flight
//   double-click guard that resets immediately on non-zero exit or timeout.
// - copy_button executes purely client-side clipboard access with
//   sanitized text (zero daemon roundtrip, zero nonce required).
Item {
  id: root

  property var surface: null
  property color foregroundColor: Commons.Color.foreground
  property color backgroundColor: Commons.Color.popups.background
  property color accentColor: Commons.Color.accent
  property color urgentColor: Commons.Color.urgent
  property color mutedColor: Qt.darker(foregroundColor, 1.4)
  property string fontFamily: Style.font.family
  property string monoFontFamily: Style.font.family
  property string copiedLabel: "Copied!"
  property string copyFailedLabel: "Copy failed"
  property bool compact: false
  property bool interactive: true
  property Item reviewKeys: null
  property bool browserReview: false
  readonly property bool reviewing: !!surface && surface.placement === "overlay"
  // Optional external dispatcher (e.g. Panel.qml runtimeHelpers Process) so
  // Repeater teardown when a card is consumed mid-flight never kills orca-ctl.
  property var externalDispatcher: null
  property bool externalBusy: false
  property string externalPendingActionId: ""

  property bool actionInFlight: false
  property string inFlightActionId: ""
  property string inFlightSurfaceId: ""
  property string inFlightNonce: ""

  readonly property bool effectiveBusy: actionInFlight || externalBusy
  readonly property string effectivePendingActionId: actionInFlight ? inFlightActionId : externalPendingActionId

  signal actionDispatched(string surfaceId, string actionId)
  signal actionCompleted(string surfaceId, string actionId, int exitCode)

  implicitHeight: rootColumn.implicitHeight

  readonly property color mediumToneColor: Qt.rgba(
    (accentColor.r + urgentColor.r) * 0.5,
    (accentColor.g + urgentColor.g) * 0.5,
    (accentColor.b + urgentColor.b) * 0.5,
    1.0
  )

  function toneColor(tone) {
    if (tone === "accent" || tone === "success" || tone === "low") return accentColor
    if (tone === "error" || tone === "high") return urgentColor
    if (tone === "medium") return mediumToneColor
    if (tone === "muted") return mutedColor
    return foregroundColor
  }

  function componentForType(nodeType) {
    if (nodeType === "card") return cardComp
    if (nodeType === "column") return columnComp
    if (nodeType === "row") return rowComp
    if (nodeType === "text") return textComp
    if (nodeType === "badge") return badgeComp
    if (nodeType === "key_value") return keyValueComp
    if (nodeType === "code_block") return codeBlockComp
    if (nodeType === "divider") return dividerComp
    if (nodeType === "button") return buttonComp
    if (nodeType === "progress_bar") return progressBarComp
    if (nodeType === "metric_tile") return metricTileComp
    if (nodeType === "list_row") return listRowComp
    if (nodeType === "copy_button") return copyButtonComp
    return null
  }

  function resetActionState() {
    actionInFlight = false
    inFlightActionId = ""
    inFlightSurfaceId = ""
    inFlightNonce = ""
    actionTimeoutTimer.stop()
    successUnlockTimer.stop()
  }

  function triggerAction(actionId) {
    if (!interactive || effectiveBusy || actionProcess.running) return false
    if (!surface || typeof surface !== "object") return false

    var surfaceId = typeof surface.surface_id === "string" ? surface.surface_id : ""
    var nonce = typeof surface.nonce === "string" ? surface.nonce : ""
    if (!Model.isSafeSurfaceId(surfaceId) || !Model.isSafeActionId(actionId) || !Model.isSafeNonce(nonce)) {
      return false
    }

    var argv = Model.buildUiActionArgv(surfaceId, actionId, nonce)
    if (!argv) return false

    if (typeof externalDispatcher === "function") {
      actionDispatched(surfaceId, actionId)
      return externalDispatcher(surfaceId, actionId, nonce) === true
    }

    actionInFlight = true
    inFlightActionId = actionId
    inFlightSurfaceId = surfaceId
    inFlightNonce = nonce
    successUnlockTimer.stop()
    actionTimeoutTimer.restart()
    actionDispatched(surfaceId, actionId)

    actionProcess.command = ["orca-ctl", "ui-action", surfaceId, actionId, nonce]
    actionProcess.running = true
    return true
  }

  onSurfaceChanged: {
    // Unlock immediately whenever the daemon swaps in a new surface or new nonce.
    if (!surface || surface.surface_id !== inFlightSurfaceId || surface.nonce !== inFlightNonce) {
      if (!actionProcess.running) {
        resetActionState()
      } else {
        actionInFlight = false
        inFlightActionId = ""
      }
    }
  }

  Timer {
    id: actionTimeoutTimer
    interval: 8000
    repeat: false
    onTriggered: {
      var sid = root.inFlightSurfaceId
      var aid = root.inFlightActionId
      if (actionProcess.running) actionProcess.running = false
      root.resetActionState()
      if (sid !== "" && aid !== "") {
        root.actionCompleted(sid, aid, -1)
      }
    }
  }

  Timer {
    id: successUnlockTimer
    interval: 2200
    repeat: false
    onTriggered: root.resetActionState()
  }

  Process {
    id: actionProcess
    running: false
    onExited: function(exitCode, exitStatus) {
      actionTimeoutTimer.stop()
      var sid = root.inFlightSurfaceId
      var aid = root.inFlightActionId
      if (exitCode !== 0) {
        // Non-zero exit resets the double-click guard immediately so the user
        // can retry or choose another action cleanly.
        root.resetActionState()
      } else if (!root.surface || root.surface.surface_id !== sid || root.surface.nonce !== root.inFlightNonce) {
        root.resetActionState()
      } else {
        // Keep disabled briefly while ui_state.json catches up, with a bounded fallback.
        successUnlockTimer.restart()
      }
      root.actionCompleted(sid, aid, exitCode)
    }
  }

  // Root vertical container for top-level surface components (depth = 1).
  // Uses Model.asList() so Qt 6 QVariantList/V4Sequence lists normalize cleanly.
  Column {
    id: rootColumn
    width: root.width
    spacing: root.compact ? Style.space(6) : Style.space(8)

    Repeater {
      model: root.surface ? Model.asList(root.surface.components) : []

      Loader {
        required property var modelData
        readonly property var nodeData: modelData
        readonly property int nodeDepth: 1
        readonly property bool inFlowRow: false
        readonly property real availableWidth: rootColumn.width

        active: !!nodeData && typeof nodeData === "object"
        sourceComponent: active ? root.componentForType(nodeData.type) : null
        width: rootColumn.width
        height: item ? item.implicitHeight : 0
        visible: active && item !== null
      }
    }
  }

  // ------------------------------------------------------------------
  // 1. card
  // ------------------------------------------------------------------
  Component {
    id: cardComp

    Ui.BorderSurface {
      id: cardBox
      readonly property var node: parent ? parent.nodeData : null
      readonly property int depth: parent ? parent.nodeDepth : 1
      readonly property real hostWidth: parent ? parent.availableWidth : 0
      readonly property real padX: root.compact ? Style.space(9) : Style.space(12)
      readonly property real padY: root.compact ? Style.space(8) : Style.space(10)

      width: hostWidth
      implicitWidth: hostWidth
      implicitHeight: cardInnerCol.implicitHeight + padY * 2 + borderTop + borderBottom
      radius: root.browserReview ? Style.space(13) : Style.cornerRadius
      color: Style.normalFillFor(root.foregroundColor, root.accentColor)
      borderSpec: root.browserReview ? Border.flat(Util.alpha(root.foregroundColor, 0.16), 1)
        : Border.controlSpec("normal", root.foregroundColor, root.accentColor)

      Column {
        id: cardInnerCol
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.leftMargin: cardBox.borderLeft + cardBox.padX
        anchors.rightMargin: cardBox.borderRight + cardBox.padX
        anchors.topMargin: cardBox.borderTop + cardBox.padY
        spacing: root.compact ? Style.space(5) : Style.space(7)

        PlainText {
          visible: !!cardBox.node && cardBox.node.title !== ""
          width: parent.width
          text: cardBox.node ? cardBox.node.title : ""
          color: root.mutedColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          font.bold: true
          elide: Text.ElideRight
          maximumLineCount: 1
        }

        Repeater {
          model: cardBox.depth < Model.A2UI_MAX_DEPTH && cardBox.node
            ? Model.asList(cardBox.node.children)
            : []

          Loader {
            required property var modelData
            readonly property var nodeData: modelData
            readonly property int nodeDepth: cardBox.depth + 1
            readonly property bool inFlowRow: false
            readonly property real availableWidth: cardInnerCol.width

            active: !!nodeData && nodeDepth <= Model.A2UI_MAX_DEPTH
            sourceComponent: active ? root.componentForType(nodeData.type) : null
            width: cardInnerCol.width
            height: item ? item.implicitHeight : 0
            visible: active && item !== null
          }
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // 2. column
  // ------------------------------------------------------------------
  Component {
    id: columnComp

    Item {
      id: colWrap
      readonly property var node: parent ? parent.nodeData : null
      readonly property int depth: parent ? parent.nodeDepth : 1
      readonly property real hostWidth: parent ? parent.availableWidth : 0

      width: hostWidth
      implicitWidth: hostWidth
      implicitHeight: colItem.implicitHeight

      Column {
        id: colItem
        width: colWrap.hostWidth
        spacing: colWrap.node && colWrap.node.spacing !== null && colWrap.node.spacing !== undefined
          ? Style.space(colWrap.node.spacing)
          : (root.compact ? Style.space(6) : Style.space(8))

        Repeater {
          model: colWrap.depth < Model.A2UI_MAX_DEPTH && colWrap.node
            ? Model.asList(colWrap.node.children)
            : []

          Loader {
            required property var modelData
            readonly property var nodeData: modelData
            readonly property int nodeDepth: colWrap.depth + 1
            readonly property bool inFlowRow: false
            readonly property real availableWidth: colItem.width

            active: !!nodeData && nodeDepth <= Model.A2UI_MAX_DEPTH
            sourceComponent: active ? root.componentForType(nodeData.type) : null
            width: colItem.width
            height: item ? item.implicitHeight : 0
            visible: active && item !== null
          }
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // 3. row (wrapping Flow so multi-button drawer bars never clip, with
  //    equal-column grid sizing for pure metric_tile KPI rows)
  // ------------------------------------------------------------------
  Component {
    id: rowComp

    Item {
      id: flowWrap
      readonly property var node: parent ? parent.nodeData : null
      readonly property int depth: parent ? parent.nodeDepth : 1
      readonly property real hostWidth: parent ? parent.availableWidth : 0
      readonly property var childNodes: flowWrap.depth < Model.A2UI_MAX_DEPTH && flowWrap.node
        ? Model.asList(flowWrap.node.children)
        : []
      readonly property real flowGap: flowWrap.node && flowWrap.node.spacing !== null && flowWrap.node.spacing !== undefined
        ? Style.space(flowWrap.node.spacing)
        : Style.space(6)
      readonly property bool allMetricTiles: {
        if (childNodes.length === 0) return false
        for (var i = 0; i < childNodes.length; i++) {
          if (!childNodes[i] || childNodes[i].type !== "metric_tile") return false
        }
        return true
      }
      readonly property real equalTileWidth: {
        if (!allMetricTiles || childNodes.length === 0) return 0
        var count = childNodes.length
        var cols = count
        if (count >= 4) {
          var fourColW = Math.floor((hostWidth - flowGap * 3) / 4)
          cols = fourColW >= Style.space(76) ? 4 : 2
        } else if (count === 3) {
          var threeColW = Math.floor((hostWidth - flowGap * 2) / 3)
          cols = threeColW >= Style.space(76) ? 3 : 2
        }
        return Math.max(Style.space(72), Math.floor((hostWidth - flowGap * (cols - 1)) / cols))
      }

      width: hostWidth
      implicitWidth: hostWidth
      implicitHeight: flowItem.implicitHeight

      Flow {
        id: flowItem
        width: flowWrap.hostWidth
        spacing: flowWrap.flowGap

        Repeater {
          model: flowWrap.childNodes

          Loader {
            required property var modelData
            readonly property var nodeData: modelData
            readonly property int nodeDepth: flowWrap.depth + 1
            readonly property bool inFlowRow: true
            readonly property real availableWidth: flowItem.width
            readonly property real preferredTileWidth: flowWrap.equalTileWidth

            active: !!nodeData && nodeDepth <= Model.A2UI_MAX_DEPTH
            sourceComponent: active ? root.componentForType(nodeData.type) : null
            width: item ? Math.min(item.implicitWidth, flowItem.width) : 0
            height: item ? item.implicitHeight : 0
            visible: active && item !== null
          }
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // 4. Read-only plain text. Selection in the review window must leave
  // Escape and the armed action hotkeys with the approval handler.
  // ------------------------------------------------------------------
  component ReviewText: TextEdit {
    textFormat: TextEdit.PlainText
    readOnly: true
    selectByMouse: root.reviewing
    activeFocusOnPress: root.reviewing
    activeFocusOnTab: false
    persistentSelection: true
    wrapMode: TextEdit.Wrap
    selectionColor: Util.alpha(root.accentColor, 0.35)
    selectedTextColor: root.foregroundColor
    Keys.forwardTo: root.reviewKeys ? [root.reviewKeys] : []
  }

  Component {
    id: textComp

    Item {
      id: textWrap
      readonly property var node: parent ? parent.nodeData : null
      readonly property bool inRow: parent ? parent.inFlowRow === true : false
      readonly property real hostWidth: parent ? parent.availableWidth : 0
      readonly property int textSize: root.browserReview ? Style.font.title : (root.compact ? Style.font.bodySmall : Style.font.body)

      TextMetrics {
        id: textMetrics
        font.family: root.fontFamily
        font.pixelSize: textWrap.textSize
        font.bold: !!textWrap.node && textWrap.node.weight === "bold"
        text: textWrap.node ? textWrap.node.text : ""
      }

      readonly property real targetW: inRow
        ? Math.min(Math.ceil(textMetrics.advanceWidth) + 2, hostWidth)
        : hostWidth

      width: targetW
      implicitWidth: targetW
      implicitHeight: labelText.implicitHeight

      ReviewText {
        id: labelText
        width: textWrap.targetW
        text: textWrap.node ? textWrap.node.text : ""
        color: root.toneColor(textWrap.node ? textWrap.node.tone : "default")
        font.family: root.fontFamily
        font.pixelSize: textWrap.textSize
        font.bold: !!textWrap.node && textWrap.node.weight === "bold"
      }
    }
  }

  // ------------------------------------------------------------------
  // 5. badge
  // ------------------------------------------------------------------
  Component {
    id: badgeComp

    Item {
      id: badgeWrap
      readonly property var node: parent ? parent.nodeData : null
      readonly property real hostWidth: parent ? parent.availableWidth : 0
      readonly property string tone: node ? node.tone : "default"
      readonly property color fgColor: root.toneColor(tone)
      readonly property bool neutralTone: tone === "default" || tone === "muted"

      implicitWidth: Math.min(badgePill.implicitWidth, Math.max(Style.space(24), hostWidth))
      implicitHeight: badgePill.implicitHeight

      Rectangle {
        id: badgePill
        anchors.left: parent.left
        anchors.verticalCenter: parent.verticalCenter
        width: Math.min(implicitWidth, Math.max(Style.space(24), badgeWrap.hostWidth))
        implicitWidth: badgeText.implicitWidth + Style.space(10)
        implicitHeight: badgeText.implicitHeight + Style.space(4)
        radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
        color: badgeWrap.neutralTone
          ? Util.alpha(root.foregroundColor, 0.08)
          : Util.alpha(badgeWrap.fgColor, 0.16)
        border.width: 1
        border.color: badgeWrap.neutralTone
          ? Util.alpha(root.foregroundColor, 0.22)
          : Util.alpha(badgeWrap.fgColor, 0.48)

        PlainText {
          id: badgeText
          anchors.centerIn: parent
          width: Math.min(implicitWidth, Math.max(0, badgePill.width - Style.space(8)))
          horizontalAlignment: Text.AlignHCenter
          text: badgeWrap.node ? badgeWrap.node.label : ""
          color: badgeWrap.fgColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          font.bold: true
          elide: Text.ElideRight
          maximumLineCount: 1
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // 6. key_value (RTL-safe Row layout)
  // ------------------------------------------------------------------
  Component {
    id: keyValueComp

    Item {
      id: kvWrap
      readonly property var node: parent ? parent.nodeData : null
      readonly property real hostWidth: parent ? parent.availableWidth : 0
      readonly property real keyW: Math.min(
        root.compact ? Style.space(82) : Style.space(96),
        Math.max(Style.space(52), Math.floor(hostWidth * 0.28))
      )
      readonly property real valW: Math.max(Style.space(40), hostWidth - keyW - kvRow.spacing)

      width: hostWidth
      implicitWidth: hostWidth
      implicitHeight: Math.max(kvKey.implicitHeight, kvVal.implicitHeight)

      Row {
        id: kvRow
        width: kvWrap.hostWidth
        spacing: Style.space(8)

        PlainText {
          id: kvKey
          width: kvWrap.keyW
          text: kvWrap.node ? kvWrap.node.key : ""
          color: root.mutedColor
          font.family: root.fontFamily
          font.pixelSize: root.compact ? Style.font.caption : Style.font.bodySmall
          font.bold: true
          wrapMode: Text.Wrap
          maximumLineCount: root.reviewing ? 12 : 1
          elide: root.reviewing ? Text.ElideNone : Text.ElideRight
        }

        ReviewText {
          id: kvVal
          width: kvWrap.valW
          text: kvWrap.node ? kvWrap.node.value : ""
          color: root.foregroundColor
          font.family: root.fontFamily
          font.pixelSize: root.reviewing ? Style.font.body : (root.compact ? Style.font.caption : Style.font.bodySmall)
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // 7. code_block (recessed monospace PlainText, bounded scrollable)
  // ------------------------------------------------------------------
  Component {
    id: codeBlockComp

    Ui.BorderSurface {
      id: codeBox
      readonly property var node: parent ? parent.nodeData : null
      readonly property real hostWidth: parent ? parent.availableWidth : 0
      readonly property int maxLines: node && node.max_lines ? Math.max(2, Math.min(20, node.max_lines)) : (root.compact ? 10 : 14)
      readonly property real linePx: Math.max(12, Math.round(Style.font.caption * 1.42))
      readonly property real padX: Style.space(8)
      readonly property real padY: Style.space(6)
      readonly property real maxViewportH: Math.min(root.compact ? Style.space(184) : Style.space(240), maxLines * linePx)
      readonly property real contentH: Math.max(linePx, codeText.implicitHeight)
      readonly property real viewportH: Math.min(maxViewportH, contentH)

      width: hostWidth
      implicitWidth: hostWidth
      implicitHeight: Math.ceil(viewportH + padY * 2 + borderTop + borderBottom)
      radius: Style.cornerRadius
      color: Util.alpha(Qt.darker(root.backgroundColor, 1.2), 0.72)
      borderSpec: Border.flat(Util.alpha(root.foregroundColor, 0.16), 1)
      clip: true

      Flickable {
        id: codeFlick
        anchors.fill: parent
        anchors.leftMargin: codeBox.borderLeft + codeBox.padX
        anchors.rightMargin: codeBox.borderRight + codeBox.padX
        anchors.topMargin: codeBox.borderTop + codeBox.padY
        anchors.bottomMargin: codeBox.borderBottom + codeBox.padY
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        contentWidth: Math.max(width, codeText.implicitWidth)
        contentHeight: codeText.implicitHeight
        interactive: contentHeight > height || contentWidth > width

        PlainText {
          id: codeText
          text: codeBox.node ? codeBox.node.text : ""
          color: Util.alpha(root.foregroundColor, 0.92)
          font.family: root.monoFontFamily
          font.pixelSize: Style.font.caption
          wrapMode: Text.NoWrap
        }
      }

      // Subtle vertical scroll thumb when code exceeds bounded viewport height
      Rectangle {
        visible: codeFlick.contentHeight > codeFlick.height + 2
        anchors.right: parent.right
        anchors.rightMargin: Style.space(2)
        y: codeBox.borderTop + codeBox.padY
          + (codeFlick.contentY / Math.max(1, codeFlick.contentHeight - codeFlick.height))
          * Math.max(0, codeFlick.height - height)
        width: Style.space(3)
        height: Math.max(Style.space(16), codeFlick.height * (codeFlick.height / Math.max(1, codeFlick.contentHeight)))
        radius: width / 2
        color: Util.alpha(root.foregroundColor, 0.28)
      }
    }
  }

  // ------------------------------------------------------------------
  // 8. divider
  // ------------------------------------------------------------------
  Component {
    id: dividerComp

    Rectangle {
      readonly property real hostWidth: parent ? parent.availableWidth : 0
      width: hostWidth
      implicitWidth: hostWidth
      height: 1
      implicitHeight: 1
      color: Util.alpha(root.foregroundColor, 0.14)
    }
  }

  // ------------------------------------------------------------------
  // 9. button (100% PlainText, semantic style, hotkey cap, double-click guard)
  // ------------------------------------------------------------------
  Component {
    id: buttonComp

    Item {
      id: btnWrap
      readonly property var node: parent ? parent.nodeData : null
      readonly property real hostWidth: parent ? parent.availableWidth : 0
      readonly property string actionId: node ? node.action_id : ""
      readonly property string btnStyle: node ? node.style : "secondary"
      readonly property string hotkeyText: node ? Model.a2uiHotkeyLabel(node.hotkey) : ""
      readonly property bool isPrimary: btnStyle === "primary"
      readonly property bool isDanger: btnStyle === "danger"
      readonly property bool isGhost: btnStyle === "ghost"
      readonly property bool isPendingThis: root.effectiveBusy && root.effectivePendingActionId === actionId
      readonly property bool isEnabled: root.interactive && !root.effectiveBusy && actionId !== ""

      readonly property bool solid: isPrimary && root.browserReview
      readonly property color fgColor: solid ? root.backgroundColor : isPrimary
        ? root.accentColor
        : (isDanger ? root.urgentColor : root.foregroundColor)
      readonly property color idleFill: solid ? root.accentColor : isPrimary
        ? Util.alpha(root.accentColor, 0.18)
        : (isDanger ? Util.alpha(root.urgentColor, 0.15) : (isGhost ? "transparent" : Style.normalFillFor(root.foregroundColor, root.accentColor)))
      readonly property color hoverFill: solid ? Util.mix(root.accentColor, root.foregroundColor, 0.22) : isPrimary
        ? Util.alpha(root.accentColor, 0.28)
        : (isDanger ? Util.alpha(root.urgentColor, 0.25) : Style.hoverFillFor(root.foregroundColor, root.accentColor))
      readonly property color pressFill: solid ? Util.mix(root.accentColor, root.backgroundColor, 0.16) : isPrimary
        ? Util.alpha(root.accentColor, 0.36)
        : (isDanger ? Util.alpha(root.urgentColor, 0.34) : Style.pressedFillFor(root.foregroundColor, root.accentColor))
      readonly property var btnBorder: isPrimary
        ? Border.flat(Util.alpha(root.accentColor, btnMouse.containsMouse ? 0.85 : 0.58), 1)
        : (isDanger
          ? Border.flat(Util.alpha(root.urgentColor, btnMouse.containsMouse ? 0.85 : 0.55), 1)
          : (isGhost && !btnMouse.containsMouse
            ? Border.none()
            : Border.controlSpec(btnMouse.containsMouse ? "hover-cursor" : "normal", root.foregroundColor, root.accentColor)))

      readonly property real padX: root.compact ? Style.space(9) : Style.space(12)
      readonly property real padY: root.browserReview ? Style.space(10) : (root.compact ? Style.space(5) : Style.space(7))
      readonly property int labelSize: root.browserReview ? Style.font.body : (root.compact ? Style.font.caption : Style.font.bodySmall)
      readonly property real keycapReserve: hotkeyText !== "" ? (hotkeyMetrics.advanceWidth + Style.space(16)) : 0
      readonly property real maxLabelW: Math.max(Style.space(28), hostWidth - padX * 2 - keycapReserve - Style.space(4))
      readonly property real desiredLabelW: Math.min(Math.ceil(btnLabelMetrics.advanceWidth) + 2, maxLabelW)

      TextMetrics {
        id: btnLabelMetrics
        font.family: root.fontFamily
        font.pixelSize: btnWrap.labelSize
        font.bold: btnWrap.isPrimary || btnWrap.isDanger
        text: btnWrap.node ? btnWrap.node.label : ""
      }

      TextMetrics {
        id: hotkeyMetrics
        font.family: root.fontFamily
        font.pixelSize: Style.font.caption
        text: btnWrap.hotkeyText
      }

      implicitWidth: Math.min(btnSurface.implicitWidth, Math.max(Style.space(40), hostWidth))
      implicitHeight: btnSurface.implicitHeight

      Ui.BorderSurface {
        id: btnSurface
        Accessible.role: Accessible.Button
        Accessible.name: btnLabel.text
        Accessible.description: btnWrap.hotkeyText
        Accessible.onPressAction: if (btnWrap.isEnabled) root.triggerAction(btnWrap.actionId)
        anchors.left: parent.left
        anchors.verticalCenter: parent.verticalCenter
        width: btnWrap.implicitWidth
        implicitWidth: Math.ceil(btnRow.implicitWidth + btnWrap.padX * 2 + borderLeft + borderRight)
        implicitHeight: Math.ceil(btnRow.implicitHeight + btnWrap.padY * 2 + borderTop + borderBottom)
        radius: root.browserReview ? Style.space(11) : Style.cornerRadius
        opacity: btnWrap.isEnabled ? 1.0 : (btnWrap.isPendingThis ? 0.72 : 0.45)
        color: !btnWrap.isEnabled
          ? btnWrap.idleFill
          : (btnMouse.pressed ? btnWrap.pressFill : (btnMouse.containsMouse ? btnWrap.hoverFill : btnWrap.idleFill))
        borderSpec: btnWrap.btnBorder

        scale: (btnWrap.isEnabled && btnMouse.pressed) ? 0.97 : 1.0

        Behavior on color {
          ColorAnimation { duration: Style.duration(120) }
        }

        Behavior on scale {
          NumberAnimation {
            duration: Style.duration(160)
            easing.type: Easing.Bezier
            easing.bezierCurve: Style.easeOut
          }
        }

        Row {
          id: btnRow
          anchors.centerIn: parent
          spacing: Style.space(6)

          PlainText {
            id: btnLabel
            width: btnWrap.desiredLabelW
            text: btnWrap.node ? btnWrap.node.label : ""
            color: btnWrap.fgColor
            font.family: root.fontFamily
            font.pixelSize: btnWrap.labelSize
            font.bold: btnWrap.isPrimary || btnWrap.isDanger
            elide: Text.ElideRight
            maximumLineCount: 1
            anchors.verticalCenter: parent.verticalCenter
          }

          Rectangle {
            visible: btnWrap.hotkeyText !== ""
            radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(3)) : 0
            color: Util.alpha(btnWrap.fgColor, 0.14)
            border.width: 1
            border.color: Util.alpha(btnWrap.fgColor, 0.34)
            implicitWidth: hotkeyLabel.implicitWidth + Style.space(8)
            implicitHeight: hotkeyLabel.implicitHeight + Style.space(2)
            anchors.verticalCenter: parent.verticalCenter

            PlainText {
              id: hotkeyLabel
              anchors.centerIn: parent
              text: btnWrap.hotkeyText
              color: btnWrap.fgColor
              font.family: root.fontFamily
              font.pixelSize: Style.font.caption
              font.bold: true
            }
          }
        }

        MouseArea {
          id: btnMouse
          anchors.fill: parent
          scale: 1 / btnSurface.scale
          hoverEnabled: true
          enabled: btnWrap.isEnabled
          cursorShape: btnWrap.isEnabled ? Qt.PointingHandCursor : Qt.ArrowCursor
          acceptedButtons: Qt.LeftButton
          onClicked: root.triggerAction(btnWrap.actionId)
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // 10. progress_bar (label + right-aligned value_text + themed bar)
  // ------------------------------------------------------------------
  Component {
    id: progressBarComp

    Item {
      id: pbWrap
      readonly property var node: parent ? parent.nodeData : null
      readonly property real hostWidth: parent ? parent.availableWidth : 0
      readonly property real barValue: node ? Math.max(0, Math.min(100, Number(node.value) || 0)) : 0
      readonly property string valueText: node && node.value_text ? node.value_text : ""
      readonly property string tone: node && node.tone ? node.tone : "default"
      readonly property color fillColor: tone === "default" ? root.accentColor : root.toneColor(tone)

      width: hostWidth
      implicitWidth: hostWidth
      implicitHeight: pbCol.implicitHeight

      Column {
        id: pbCol
        width: pbWrap.hostWidth
        spacing: Style.space(4)

        Item {
          width: parent.width
          implicitHeight: Math.max(pbLabel.implicitHeight, pbValText.visible ? pbValText.implicitHeight : 0)

          PlainText {
            id: pbLabel
            anchors.left: parent.left
            anchors.right: pbValText.visible ? pbValText.left : parent.right
            anchors.rightMargin: pbValText.visible ? Style.space(8) : 0
            anchors.verticalCenter: parent.verticalCenter
            text: pbWrap.node ? pbWrap.node.label : ""
            color: root.foregroundColor
            font.family: root.fontFamily
            font.pixelSize: root.compact ? Style.font.caption : Style.font.bodySmall
            font.bold: true
            elide: Text.ElideRight
            maximumLineCount: 1
          }

          PlainText {
            id: pbValText
            visible: pbWrap.valueText !== ""
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            width: Math.min(implicitWidth, Math.floor(parent.width * 0.45))
            horizontalAlignment: Text.AlignRight
            text: pbWrap.valueText
            color: pbWrap.tone === "muted" ? root.mutedColor : pbWrap.fillColor
            font.family: root.monoFontFamily
            font.pixelSize: Style.font.caption
            font.bold: true
            elide: Text.ElideRight
            maximumLineCount: 1
          }
        }

        Rectangle {
          id: pbTrack
          width: parent.width
          height: root.compact ? Style.space(6) : Style.space(7)
          radius: height / 2
          color: Util.alpha(root.foregroundColor, 0.12)
          clip: true

          Rectangle {
            anchors.left: parent.left
            anchors.top: parent.top
            anchors.bottom: parent.bottom
            width: pbWrap.barValue <= 0
              ? 0
              : Math.max(parent.height, Math.round(parent.width * (pbWrap.barValue / 100.0)))
            radius: parent.radius
            color: pbWrap.fillColor

            Behavior on width {
              NumberAnimation {
                duration: Style.duration(220)
                easing.type: Easing.OutCubic
              }
            }
          }
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // 11. metric_tile (compact bordered KPI box; equal-grid inside row)
  // ------------------------------------------------------------------
  Component {
    id: metricTileComp

    Ui.BorderSurface {
      id: tileBox
      readonly property var node: parent ? parent.nodeData : null
      readonly property bool inRow: parent ? parent.inFlowRow === true : false
      readonly property real hostWidth: parent ? parent.availableWidth : 0
      readonly property real preferredW: parent && parent.preferredTileWidth > 0 ? parent.preferredTileWidth : 0
      readonly property string tone: node && node.tone ? node.tone : "default"
      readonly property bool tinted: tone !== "default" && tone !== "muted"
      readonly property color valColor: root.toneColor(tone)
      readonly property real padX: root.compact ? Style.space(8) : Style.space(10)
      readonly property real padY: root.compact ? Style.space(6) : Style.space(8)

      TextMetrics {
        id: tileValueMetrics
        font.family: root.fontFamily
        font.pixelSize: root.compact ? Style.font.subtitle : Style.font.title
        font.bold: true
        text: tileBox.node ? tileBox.node.value : ""
      }

      TextMetrics {
        id: tileLabelMetrics
        font.family: root.fontFamily
        font.pixelSize: Style.font.caption
        text: tileBox.node ? tileBox.node.label : ""
      }

      readonly property real naturalW: Math.max(
        Style.space(84),
        Math.ceil(Math.max(tileValueMetrics.advanceWidth, tileLabelMetrics.advanceWidth) + padX * 2 + borderLeft + borderRight + Style.space(4))
      )
      readonly property real resolvedW: inRow
        ? (preferredW > 0 ? Math.min(preferredW, hostWidth) : Math.min(naturalW, hostWidth))
        : hostWidth

      width: resolvedW
      implicitWidth: resolvedW
      implicitHeight: Math.ceil(tileCol.implicitHeight + padY * 2 + borderTop + borderBottom)
      radius: Style.cornerRadius
      color: tinted
        ? Util.alpha(valColor, 0.08)
        : Style.normalFillFor(root.foregroundColor, root.accentColor)
      borderSpec: tinted
        ? Border.flat(Util.alpha(valColor, 0.36), 1)
        : Border.controlSpec("normal", root.foregroundColor, root.accentColor)
      clip: true

      Column {
        id: tileCol
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.verticalCenter: parent.verticalCenter
        anchors.leftMargin: tileBox.borderLeft + tileBox.padX
        anchors.rightMargin: tileBox.borderRight + tileBox.padX
        spacing: Style.space(2)

        PlainText {
          width: parent.width
          text: tileBox.node ? tileBox.node.label : ""
          color: root.mutedColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          elide: Text.ElideRight
          maximumLineCount: 1
        }

        PlainText {
          width: parent.width
          text: tileBox.node ? tileBox.node.value : ""
          color: tileBox.valColor
          font.family: root.fontFamily
          font.pixelSize: root.compact ? Style.font.subtitle : Style.font.title
          font.bold: true
          fontSizeMode: Text.HorizontalFit
          minimumPixelSize: Style.font.caption
          elide: Text.ElideRight
          maximumLineCount: 1
        }

        PlainText {
          visible: !!tileBox.node && tileBox.node.sublabel !== ""
          width: parent.width
          text: tileBox.node ? tileBox.node.sublabel : ""
          color: root.mutedColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          elide: Text.ElideRight
          maximumLineCount: 1
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // 12. list_row (crisp 2-column row: bold label+sublabel | badge+value)
  // ------------------------------------------------------------------
  Component {
    id: listRowComp

    Item {
      id: lrWrap
      readonly property var node: parent ? parent.nodeData : null
      readonly property real hostWidth: parent ? parent.availableWidth : 0
      readonly property string tone: node && node.tone ? node.tone : "default"
      readonly property color fgToneColor: root.toneColor(tone)
      readonly property bool neutralTone: tone === "default" || tone === "muted"
      readonly property string badgeText: node && node.badge ? node.badge : ""
      readonly property string valueText: node && node.value ? node.value : ""
      readonly property bool hasRight: badgeText !== "" || valueText !== ""

      width: hostWidth
      implicitWidth: hostWidth
      implicitHeight: Math.max(lrLeftCol.implicitHeight, lrRightRow.visible ? lrRightRow.implicitHeight : 0) + Style.space(4)

      Column {
        id: lrLeftCol
        anchors.left: parent.left
        anchors.right: lrRightRow.visible ? lrRightRow.left : parent.right
        anchors.rightMargin: lrRightRow.visible ? Style.space(8) : 0
        anchors.verticalCenter: parent.verticalCenter
        spacing: Style.space(1)

        PlainText {
          width: parent.width
          text: lrWrap.node ? lrWrap.node.label : ""
          color: root.foregroundColor
          font.family: root.fontFamily
          font.pixelSize: root.compact ? Style.font.bodySmall : Style.font.body
          font.bold: true
          wrapMode: Text.WordWrap
          maximumLineCount: 2
          elide: Text.ElideRight
        }

        PlainText {
          visible: !!lrWrap.node && lrWrap.node.sublabel !== ""
          width: parent.width
          text: lrWrap.node ? lrWrap.node.sublabel : ""
          color: root.mutedColor
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          wrapMode: Text.WordWrap
          maximumLineCount: 2
          elide: Text.ElideRight
        }
      }

      Row {
        id: lrRightRow
        visible: lrWrap.hasRight
        anchors.right: parent.right
        anchors.verticalCenter: parent.verticalCenter
        spacing: Style.space(6)

        Rectangle {
          visible: lrWrap.badgeText !== ""
          anchors.verticalCenter: parent.verticalCenter
          radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
          color: lrWrap.neutralTone
            ? Util.alpha(root.foregroundColor, 0.08)
            : Util.alpha(lrWrap.fgToneColor, 0.16)
          border.width: 1
          border.color: lrWrap.neutralTone
            ? Util.alpha(root.foregroundColor, 0.22)
            : Util.alpha(lrWrap.fgToneColor, 0.45)
          implicitWidth: Math.min(lrBadgeLabel.implicitWidth + Style.space(8), Math.max(Style.space(32), Math.floor(lrWrap.hostWidth * 0.34)))
          implicitHeight: lrBadgeLabel.implicitHeight + Style.space(3)

          PlainText {
            id: lrBadgeLabel
            anchors.centerIn: parent
            width: Math.min(implicitWidth, Math.max(0, parent.width - Style.space(6)))
            horizontalAlignment: Text.AlignHCenter
            text: lrWrap.badgeText
            color: lrWrap.fgToneColor
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
            font.bold: true
            elide: Text.ElideRight
            maximumLineCount: 1
          }
        }

        PlainText {
          visible: lrWrap.valueText !== ""
          anchors.verticalCenter: parent.verticalCenter
          width: Math.min(implicitWidth, Math.max(Style.space(32), Math.floor(lrWrap.hostWidth * 0.44)))
          horizontalAlignment: Text.AlignRight
          text: lrWrap.valueText
          color: (!lrWrap.neutralTone && lrWrap.badgeText === "") ? lrWrap.fgToneColor : root.foregroundColor
          font.family: root.monoFontFamily
          font.pixelSize: root.compact ? Style.font.caption : Style.font.bodySmall
          font.bold: !lrWrap.neutralTone && lrWrap.badgeText === ""
          elide: Text.ElideRight
          maximumLineCount: 1
        }
      }
    }
  }

  // ------------------------------------------------------------------
  // 13. copy_button (themed Ui.Button, local clipboard, 1.8s Copied!)
  // ------------------------------------------------------------------
  Component {
    id: copyButtonComp

    Item {
      id: copyWrap
      readonly property var node: parent ? parent.nodeData : null
      readonly property real hostWidth: parent ? parent.availableWidth : 0
      readonly property string btnLabel: node ? node.label : ""
      readonly property string copyText: node ? node.copy_text : ""
      readonly property string btnStyle: node ? node.style : "secondary"
      readonly property bool isGhost: btnStyle === "ghost"
      property bool copied: false
      property bool failed: false
      onCopyTextChanged: { writer.request = null; copied = false; failed = false }
      ClipboardWriter {
        id: writer
        onFinished: function(key, success) {
          copyWrap.copied = success
          copyWrap.failed = !success
          copiedTimer.restart()
        }
      }

      implicitWidth: Math.min(copyBtn.implicitWidth, Math.max(Style.space(40), hostWidth))
      implicitHeight: copyBtn.implicitHeight

      Timer {
        id: copiedTimer
        interval: 1800
        repeat: false
        onTriggered: { copyWrap.copied = false; copyWrap.failed = false }
      }

      Ui.Button {
        id: copyBtn
        anchors.left: parent.left
        anchors.verticalCenter: parent.verticalCenter
        width: copyWrap.implicitWidth
        bordered: !copyWrap.isGhost
        selected: copyWrap.copied
        enabled: root.interactive && !writer.busy && copyWrap.copyText !== ""
        opacity: enabled ? 1.0 : 0.45
        horizontalPadding: root.compact ? Style.space(8) : Style.space(10)
        verticalPadding: root.compact ? Style.space(4) : Style.space(6)
        fontFamily: root.fontFamily
        fontSize: root.compact ? Style.font.caption : Style.font.bodySmall
        iconSize: Style.font.iconSmall
        foreground: copyWrap.copied ? root.accentColor : root.foregroundColor
        accent: root.accentColor
        iconText: copyWrap.copied ? "󰄬" : "󰆏"
        text: Model.sanitizeForSharedUi(copyWrap.copied ? root.copiedLabel : copyWrap.failed ? root.copyFailedLabel : copyWrap.btnLabel, Model.MAX_A2UI_BUTTON_LABEL)
        onClicked: {
          copyWrap.copied = false
          copyWrap.failed = false
          writer.copy(copyWrap.copyText, "surface")
        }
      }
    }
  }
}
