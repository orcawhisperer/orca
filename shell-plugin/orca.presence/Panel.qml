import QtQuick
import QtQuick.Controls
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui
import "Model.js" as Model

// Orca Drawer built on Omarchy's KeyboardPanel.
// Thin top-level shell owning shared theme/store bindings, pinned compact header,
// 3-tab segmented switcher (Now | Activity | System), smart card-arrival focus,
// and keyboard routing delegated cleanly to NowTab, ActivityTab, and SystemTab.
Ui.KeyboardPanel {
  id: root

  required property var store
  required property var strings
  property var hostPanel: null

  readonly property color foregroundColor: bar ? bar.foreground : Commons.Color.foreground
  readonly property color urgentColor: bar ? bar.urgent : Commons.Color.urgent
  readonly property color dimColor: Qt.darker(foregroundColor, 1.4)
  readonly property color mediumRiskColor: Qt.rgba(
    (Commons.Color.accent.r + urgentColor.r) * 0.5,
    (Commons.Color.accent.g + urgentColor.g) * 0.5,
    (Commons.Color.accent.b + urgentColor.b) * 0.5,
    1.0
  )
  readonly property string fontFamily: bar && bar.fontFamily ? bar.fontFamily : Style.font.family

  readonly property string currentState: store ? store.state : "idle"
  readonly property bool isListening: currentState === "listening"
  readonly property bool isBusy: store ? store.busy : false
  readonly property bool isJobDone: currentState === "job_done"
  readonly property bool isJobAnnouncementError: isJobDone && !!store && !!store.jobAnnouncement && store.jobAnnouncement.status === "failed"
  readonly property bool isError: currentState === "error" || isJobAnnouncementError
  readonly property var turns: store ? store.recentTurns : []
  readonly property var activeJobs: store ? store.activeJobs : []
  readonly property var recentJobs: store ? store.recentJobs : []
  readonly property var jobs: Model.combineJobs(activeJobs, recentJobs)
  readonly property bool hasActiveJobs: activeJobs.length > 0
  readonly property var drawerSurfaces: store ? store.drawerSurfaces : []
  readonly property var usageSummary: store ? store.usageSummary : Model.defaultUsageSummary()
  readonly property var fileIndexSummary: store ? store.fileIndexSummary : null
  readonly property bool isFileIndexScanning: !!fileIndexSummary && fileIndexSummary.state === "scanning"
  readonly property int activeTimersCount: usageSummary ? usageSummary.active_timers : 0
  readonly property string browserActivity: store ? store.browserActivity : ""
  readonly property bool isBrowserActive: store ? store.browserActive : false
  readonly property string runtimeMode: store ? store.runtimeMode : "hybrid"
  readonly property string runtimeModeLabel: store ? store.runtimeModeLabel : ""

  // Active drawer tab ("now" | "activity" | "system") and smart auto-focus tracking.
  property string activeTab: "now"
  property var _lastDrawerSurfaceSigs: []
  property bool _focusNowOnCardArrival: false

  // Keyboard cursor spanning the pinned header + active tab:
  // - All tabs: row -1 (headerCursorRow) = pinned header Listen (col 0) / Cancel (col 1)
  // - Now:      row 0.. = optional Thread New Topic, optional Active Jobs chip
  // - Activity: row 0..jobs.length-1 = job cards, row jobs.length..end = recent turn cards
  // - System:   row 0 = Runtime Mode 3-way (Local | Hybrid | Cloud), row 1 = Wake / Conversation toggles,
  //             optional Brain chips, Presence Glow 3-way, optional File Index Details, optional Usage Card
  readonly property int headerCursorRow: -1
  property bool cursorActive: false
  property int cursorRow: -1
  property int cursorCol: 0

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

  function clearFocusNowPending() {
    _focusNowOnCardArrival = false
    focusNowArrivalTimer.stop()
  }

  function beginCardArrivalWindow() {
    _focusNowOnCardArrival = true
    focusNowArrivalTimer.stop()
  }

  function finishCardArrivalWindow(ok) {
    if (!ok) {
      var sysTab = root.loadedContent ? root.loadedContent.systemTab : null
      if (!sysTab || !sysTab.cardRequestBusy) {
        clearFocusNowPending()
      }
    } else if (_focusNowOnCardArrival) {
      focusNowArrivalTimer.restart()
    }
  }

  function focusCursor(row, col) {
    cursorActive = true
    cursorRow = row
    cursorCol = col
  }

  function selectTab(tab) {
    activeTab = Model.normalizeDrawerTab(tab)
    clearFocusNowPending()
    cursorActive = false
    cursorRow = headerCursorRow
    cursorCol = 0
    Qt.callLater(resetScroll)
  }

  function resetScroll() {
    var scrollArea = root.loadedContent ? root.loadedContent.scrollArea : null
    if (!scrollArea) return
    var flick = scrollArea.contentItem
    if (flick && flick.contentY !== undefined) flick.contentY = 0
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
      cursorActive = false
      cursorRow = headerCursorRow
      cursorCol = 0
      Qt.callLater(resetScroll)
    } else {
      clearFocusNowPending()
    }
  }

  onIsBusyChanged: {
    if (!isBusy && cursorRow === headerCursorRow && cursorCol > 0) {
      cursorCol = 0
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
  }

  // Non-visual runtime helper wrapped in an invisible Item because
  // Ui.KeyboardPanel's default property (`contentItem`) aliases QQuickItem
  // `children` and only accepts Item subclasses.
  Item {
    id: runtimeHelpers
    visible: false
    width: 0
    height: 0

    // Bounded arrival window so _focusNowOnCardArrival can never stay stuck
    // and unexpectedly yank tabs if no new surface snapshot arrives.
    Timer {
      id: focusNowArrivalTimer
      interval: 3500
      repeat: false
      onTriggered: root._focusNowOnCardArrival = false
    }
  }

  function triggerListenToggle() {
    Util.execArgv(["orca-ctl", "ptt-toggle"])
  }

  function triggerCancel() {
    if (!isBusy) return
    Util.execArgv(["orca-ctl", "cancel"])
  }

  function triggerWakeToggle() {
    var sysTab = root.loadedContent ? root.loadedContent.systemTab : null
    if (sysTab) sysTab.triggerWakeToggle()
  }

  function triggerDuplexToggle() {
    var sysTab = root.loadedContent ? root.loadedContent.systemTab : null
    if (sysTab) sysTab.triggerDuplexToggle()
  }

  function triggerNewTopic() {
    var nTab = root.loadedContent ? root.loadedContent.nowTab : null
    if (nTab) nTab.triggerNewTopic()
  }

  function triggerUsageCard() {
    var sysTab = root.loadedContent ? root.loadedContent.systemTab : null
    if (sysTab) sysTab.triggerUsageCard()
  }

  function triggerFileIndexCard() {
    var sysTab = root.loadedContent ? root.loadedContent.systemTab : null
    if (sysTab) sysTab.triggerFileIndexCard()
  }

  function cycleGlowMode() {
    var sysTab = root.loadedContent ? root.loadedContent.systemTab : null
    if (sysTab) sysTab.cycleGlowMode()
  }

  function cycleRuntimeMode() {
    var sysTab = root.loadedContent ? root.loadedContent.systemTab : null
    if (sysTab) sysTab.cycleRuntimeMode()
  }

  function copySelectedTurn() {
    var actTab = root.loadedContent ? root.loadedContent.activityTab : null
    if (!actTab) return false
    var idx = Model.selectedActivityTurnIndex(activeTab, cursorActive, cursorRow, jobs.length, turns.length)
    return actTab.copyTurnAt(idx)
  }

  function askSelectedTurnAgain() {
    var actTab = root.loadedContent ? root.loadedContent.activityTab : null
    if (!actTab) return false
    var idx = Model.selectedActivityTurnIndex(activeTab, cursorActive, cursorRow, jobs.length, turns.length)
    return actTab.askTurnAgainAt(idx)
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
      var sysTab = root.loadedContent ? root.loadedContent.systemTab : null
      var maxSysRow = sysTab ? sysTab.systemMaxRow : 0
      if (!cursorActive) {
        cursorActive = true
        cursorRow = 0
        cursorCol = sysTab ? sysTab.initialColForRow(0, 0) : 0
        return
      }
      if (dy !== 0) {
        cursorRow = Math.max(headerCursorRow, Math.min(maxSysRow, cursorRow + dy))
        if (cursorRow === headerCursorRow) {
          cursorCol = Math.min(cursorCol, maxHeaderCol)
        } else if (sysTab) {
          cursorCol = sysTab.initialColForRow(cursorRow, cursorCol)
        }
      } else if (dx !== 0) {
        if (cursorRow === headerCursorRow) {
          cursorCol = Math.max(0, Math.min(maxHeaderCol, cursorCol + dx))
        } else if (sysTab) {
          cursorCol = sysTab.stepColForRow(cursorRow, cursorCol, dx)
        }
      }
      return
    }

    // Active tab: "now"
    var nTab = root.loadedContent ? root.loadedContent.nowTab : null
    var maxNRow = nTab ? nTab.maxRow : headerCursorRow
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
      var actTab = root.loadedContent ? root.loadedContent.activityTab : null
      if (actTab) actTab.activateRow(cursorRow)
      return
    }

    if (activeTab === "system") {
      var sysTab = root.loadedContent ? root.loadedContent.systemTab : null
      if (sysTab) sysTab.activateRow(cursorRow, cursorCol)
      return
    }

    // Active tab: "now"
    var nTab = root.loadedContent ? root.loadedContent.nowTab : null
    if (nTab) nTab.activateRow(cursorRow)
  }

  content: Ui.PanelKeyCatcher {
    id: keyCatcher
    blocked: nowTab.typing
    property alias scrollArea: scrollArea
    property alias nowTab: nowTab
    property alias activityTab: activityTab
    property alias systemTab: systemTab
    anchors.fill: parent
    implicitHeight: pinnedHeader.implicitHeight + Style.space(10) + panelColumn.implicitHeight

    onMoveRequested: function(dx, dy) { root.moveCursor(dx, dy) }
    onActivateRequested: root.activateCursor()
    onCloseRequested: {
      if (nowTab.memoryOpen) nowTab.toggleMemories()
      else root.close()
    }
    onTabRequested: function(direction) {
      if (root.hostPanel && typeof root.hostPanel.switchPanel === "function")
        root.hostPanel.switchPanel(direction)
    }
    onTextKey: function(t) {
      if (root.activeTab === "now" && (t === "m" || t === "M")) {
        nowTab.toggleMemories()
        return
      }
      if (root.activeTab === "now" && t === "/") {
        nowTab.startTyping()
        return
      }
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
      else if (root.activeTab === "system" && (t === "m" || t === "M")) root.cycleRuntimeMode()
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
                heroTitleRow.width
                  - appNameText.implicitWidth
                  - heroTitleRow.spacing
                  - (headerModeBadge.visible ? (headerModeBadge.implicitWidth + heroTitleRow.spacing) : 0)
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

            Rectangle {
              id: headerModeBadge
              visible: !root.isBusy
              anchors.verticalCenter: parent.verticalCenter
              radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(5)) : 0
              color: headerModeMouse.containsMouse
                ? Style.hoverFillFor(root.foregroundColor, Commons.Color.accent)
                : (root.runtimeMode === "local" || root.runtimeMode === "cloud"
                  ? Util.alpha(Commons.Color.accent, 0.14)
                  : Style.normalFillFor(root.foregroundColor, Commons.Color.accent))
              border.width: 1
              border.color: headerModeMouse.containsMouse
                ? Util.alpha(Commons.Color.accent, 0.55)
                : (root.runtimeMode === "local" || root.runtimeMode === "cloud"
                  ? Util.alpha(Commons.Color.accent, 0.42)
                  : Util.alpha(root.foregroundColor, 0.20))
              implicitWidth: headerModeBadgeLabel.implicitWidth + Style.space(10)
              implicitHeight: headerModeBadgeLabel.implicitHeight + Style.space(4)

              PlainText {
                id: headerModeBadgeLabel
                anchors.centerIn: parent
                text: root.strings.t(Model.runtimeModeLabelKey(root.runtimeMode))
                color: (root.runtimeMode === "local" || root.runtimeMode === "cloud" || headerModeMouse.containsMouse)
                  ? Commons.Color.accent
                  : root.dimColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                font.bold: root.runtimeMode === "local" || root.runtimeMode === "cloud"
                maximumLineCount: 1
              }

              MouseArea {
                id: headerModeMouse
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: root.selectTab("system")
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
              if (on) root.focusCursor(root.headerCursorRow, 0)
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
              if (on) root.focusCursor(root.headerCursorRow, 1)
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

          TabSegment {
            id: nowTabButton
            width: tabBarRow.segmentWidth
            tabId: "now"
            label: root.strings.t("tab.now")
            badgeCount: root.drawerSurfaces.length
          }

          TabSegment {
            id: activityTabButton
            width: tabBarRow.segmentWidth
            tabId: "activity"
            label: root.strings.t("tab.activity")
            showPulse: root.hasActiveJobs
            badgeCount: root.activeJobs.length
          }

          TabSegment {
            id: systemTabButton
            width: tabBarRow.width - tabBarRow.segmentWidth * 2 - tabBarRow.spacing * 2
            tabId: "system"
            label: root.strings.t("tab.system")
            showPulse: root.isFileIndexScanning
            badgeCount: root.activeTimersCount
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
          ? activityTab.implicitHeight
          : (root.activeTab === "system" ? systemTab.implicitHeight : nowTab.implicitHeight)
        height: implicitHeight

        NowTab {
          id: nowTab
          onReleaseKeyboard: keyCatcher.forceActiveFocus()
          visible: root.activeTab === "now"
          width: parent.width
          store: root.store
          strings: root.strings
          foregroundColor: root.foregroundColor
          urgentColor: root.urgentColor
          dimColor: root.dimColor
          mediumRiskColor: root.mediumRiskColor
          fontFamily: root.fontFamily
          panelOpen: root.open
          tabActive: root.activeTab === "now"
          cursorActive: root.cursorActive
          cursorRow: root.cursorRow
          cursorCol: root.cursorCol
          onCursorFocused: function(row, col) { root.focusCursor(row, col) }
          onCloseRequested: root.close()
          onSelectTabRequested: function(tab) { root.selectTab(tab) }
        }

        ActivityTab {
          id: activityTab
          visible: root.activeTab === "activity"
          width: parent.width
          store: root.store
          strings: root.strings
          foregroundColor: root.foregroundColor
          urgentColor: root.urgentColor
          dimColor: root.dimColor
          mediumRiskColor: root.mediumRiskColor
          fontFamily: root.fontFamily
          panelOpen: root.open
          tabActive: root.activeTab === "activity"
          cursorActive: root.cursorActive
          cursorRow: root.cursorRow
          cursorCol: root.cursorCol
          onCursorFocused: function(row, col) { root.focusCursor(row, col) }
          onCloseRequested: root.close()
        }

        SystemTab {
          id: systemTab
          visible: root.activeTab === "system"
          width: parent.width
          store: root.store
          strings: root.strings
          foregroundColor: root.foregroundColor
          urgentColor: root.urgentColor
          dimColor: root.dimColor
          fontFamily: root.fontFamily
          panelOpen: root.open
          tabActive: root.activeTab === "system"
          cursorActive: root.cursorActive
          cursorRow: root.cursorRow
          cursorCol: root.cursorCol
          onCursorFocused: function(row, col) { root.focusCursor(row, col) }
          onCardRequestStarted: root.beginCardArrivalWindow()
          onCardRequestFinished: function(ok) { root.finishCardArrivalWindow(ok) }
        }
      }
    }
  }

  component TabSegment: Ui.BorderSurface {
    id: seg
    required property string tabId
    required property string label
    property bool showPulse: false
    property int badgeCount: 0
    readonly property bool selected: root.activeTab === tabId
    readonly property bool hovered: segMouse.containsMouse

    implicitHeight: segContent.implicitHeight + Style.space(10)
    radius: Style.cornerRadius > 0 ? Math.max(0, Style.cornerRadius - Style.space(2)) : 0
    color: segMouse.pressed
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
      id: segContent
      anchors.centerIn: parent
      spacing: Style.space(5)

      PlainText {
        text: seg.label
        color: seg.selected
          ? Style.selectedStateColor(root.foregroundColor, Commons.Color.accent)
          : (seg.hovered ? root.foregroundColor : root.dimColor)
        font.family: root.fontFamily
        font.pixelSize: Style.font.bodySmall
        font.bold: seg.selected
        anchors.verticalCenter: parent.verticalCenter
      }

      Rectangle {
        id: segPulseDot
        visible: seg.showPulse
        width: Style.space(5)
        height: Style.space(5)
        radius: width / 2
        color: Commons.Color.accent
        anchors.verticalCenter: parent.verticalCenter

        SequentialAnimation on opacity {
          running: seg.showPulse && root.open && !Style.reduceMotion
          loops: Animation.Infinite
          onRunningChanged: if (!running) segPulseDot.opacity = 1.0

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
        visible: seg.badgeCount > 0
        anchors.verticalCenter: parent.verticalCenter
        radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(6)) : 0
        color: Util.alpha(Commons.Color.accent, 0.18)
        border.width: 1
        border.color: Util.alpha(Commons.Color.accent, 0.44)
        implicitWidth: Math.max(segBadgeText.implicitWidth + Style.space(7), Style.space(15))
        implicitHeight: segBadgeText.implicitHeight + Style.space(2)

        PlainText {
          id: segBadgeText
          anchors.centerIn: parent
          text: Commons.I18n.formatNumber(seg.badgeCount)
          color: Commons.Color.accent
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          font.bold: true
        }
      }
    }

    MouseArea {
      id: segMouse
      anchors.fill: parent
      hoverEnabled: true
      cursorShape: Qt.PointingHandCursor
      onClicked: root.selectTab(seg.tabId)
    }
  }
}
