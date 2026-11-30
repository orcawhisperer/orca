import QtQuick
import QtQuick.Controls
import Quickshell
import Quickshell.Wayland
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui
import "Model.js" as Model

// Native Polkit-style A2UI Approval Overlay hosted by Service.qml.
//
// Security & focus invariants:
// - Uses Ui.OverlayWindow on WlrLayer.Overlay so it always opens on the active
//   focused monitor (Hyprland.focusedMonitor), tracks live monitor scale,
//   handles screen hotplug/disconnect, and mirrors RTL automatically.
// - Claims WlrKeyboardFocus.Exclusive ONLY while activeOverlay is live and
//   unexpired; immediately releases exclusive keyboard focus and input mask
//   the moment the overlay is consumed, denied, dismissed, or expired.
// - Keyboard-first UX mirroring PolkitAgent.qml: Enter/Return -> hotkey "enter",
//   Escape -> hotkey "escape", 1/2/3 -> matching hotkey button.
// - Smooth Omarchy motion: Style.duration(180/120), 0.97 -> 1.0 scale & opacity.
Item {
  id: root
  visible: false

  required property var store
  required property var strings
  property var shell: null

  property double nowMs: Date.now()
  property string locallyDismissedSurfaceId: ""
  property string locallyDismissedNonce: ""
  property var displayOverlay: null
  readonly property bool visualRevealed: root.overlayActive && overlay.contentRevealed && root.displayOverlay !== null
  property bool exitAnimating: false
  // Anti-accidental-approval arming gate: Enter/1/2/3 require ~500 ms after
  // reveal/surface-swap before firing so a stray keystroke typed into another
  // window can never approve edits. Escape stays instant at all times.
  property bool confirmArmed: false
  property bool escapeRequested: false

  readonly property var activeOverlay: store ? store.activeOverlay : null
  readonly property bool locallyExpired: activeOverlay !== null && Model.isSurfaceExpired(activeOverlay, nowMs)
  readonly property bool locallyDismissed: activeOverlay !== null
    && locallyDismissedSurfaceId !== ""
    && activeOverlay.surface_id === locallyDismissedSurfaceId
    && activeOverlay.nonce === locallyDismissedNonce
  readonly property bool overlayActive: activeOverlay !== null && !locallyExpired && !locallyDismissed

  readonly property string fontFamily: Style.font.menuFamily
  readonly property color accentColor: Commons.Color.polkit.accent
  readonly property color bgColor: Commons.Color.polkit.background
  readonly property color fgColor: Commons.Color.polkit.text
  readonly property color errColor: Commons.Color.polkit.textError
  readonly property color mutedColor: Qt.darker(fgColor, 1.38)
  readonly property color scrimColor: Commons.Color.polkit.scrim
  readonly property color mediumRiskColor: Qt.rgba(
    (accentColor.r + errColor.r) * 0.5,
    (accentColor.g + errColor.g) * 0.5,
    (accentColor.b + errColor.b) * 0.5,
    1.0
  )

  readonly property string currentRisk: displayOverlay ? displayOverlay.risk : ""
  readonly property bool isHighRisk: currentRisk === "high"
  readonly property color riskColor: currentRisk === "high"
    ? errColor
    : (currentRisk === "medium" ? mediumRiskColor : accentColor)
  readonly property string riskLabelKey: Model.a2uiRiskLabelKey(currentRisk)

  readonly property int remainingSeconds: {
    if (!displayOverlay || displayOverlay.expires_at_ms === null || displayOverlay.expires_at_ms === undefined) return -1
    var diff = Math.ceil((displayOverlay.expires_at_ms - nowMs) / 1000)
    return Math.max(0, diff)
  }

  readonly property var cardBorderSpec: Border.surfaceSpec(
    "polkit",
    isHighRisk ? "border-error" : "border",
    isHighRisk ? Commons.Color.polkit.borderError : Commons.Color.polkit.border,
    Math.max(1, Style.space(2)),
    "border-alpha"
  )

  function refocus() {
    if (!root.overlayActive) return
    keyCatcher.forceActiveFocus()
  }

  function dismissLocally(surface) {
    var target = surface || root.displayOverlay || root.activeOverlay
    if (!target || typeof target !== "object") return
    root.locallyDismissedSurfaceId = String(target.surface_id || "")
    root.locallyDismissedNonce = String(target.nonce || "")
  }

  function armConfirmation() {
    confirmArmed = false
    confirmArmTimer.restart()
  }

  function handleHotkey(hotkey) {
    if (!root.overlayActive || !root.displayOverlay) return false
    var actionId = Model.findHotkeyAction(root.displayOverlay, hotkey)

    // Escape is ALWAYS instant and can never trap keyboard/mouse focus even if
    // orcad crashed, hung, or already consumed the surface.
    if (hotkey === "escape") {
      if (actionId === "" || root.escapeRequested || surfaceRenderer.actionInFlight) {
        root.dismissLocally(root.displayOverlay)
        return true
      }
      root.escapeRequested = true
      var dispatched = surfaceRenderer.triggerAction(actionId)
      if (!dispatched) {
        root.dismissLocally(root.displayOverlay)
      }
      return true
    }

    // Confirm / choice hotkeys (enter, 1, 2, 3) wait for the 500 ms post-reveal
    // arming window to prevent accidental single-keystroke approvals.
    if (!root.confirmArmed) return true
    if (actionId !== "") {
      surfaceRenderer.triggerAction(actionId)
      return true
    }
    return false
  }

  function activateSurface(nextOverlay) {
    var sameSurface = root.displayOverlay !== null
      && nextOverlay !== null
      && root.displayOverlay.surface_id === nextOverlay.surface_id
      && root.displayOverlay.nonce === nextOverlay.nonce
    if (sameSurface && !root.exitAnimating) {
      return
    }
    exitTimer.stop()
    exitAnimating = false
    escapeRequested = false
    confirmArmTimer.stop()
    confirmArmed = false
    displayOverlay = nextOverlay
    if (overlay.contentRevealed) {
      armConfirmation()
      Qt.callLater(root.refocus)
    }
  }

  onActiveOverlayChanged: {
    nowMs = Date.now()
    if (activeOverlay !== null && (activeOverlay.surface_id !== locallyDismissedSurfaceId || activeOverlay.nonce !== locallyDismissedNonce)) {
      locallyDismissedSurfaceId = ""
      locallyDismissedNonce = ""
    }
    if (overlayActive) {
      activateSurface(activeOverlay)
    }
  }

  onOverlayActiveChanged: {
    if (overlayActive) {
      activateSurface(activeOverlay)
    } else {
      confirmArmTimer.stop()
      confirmArmed = false
      escapeRequested = false
      var exitMs = Style.duration(120)
      if (exitMs > 0 && displayOverlay !== null && overlay.contentRevealed) {
        exitAnimating = true
        exitTimer.interval = exitMs
        exitTimer.restart()
      } else {
        exitTimer.stop()
        exitAnimating = false
        displayOverlay = null
      }
    }
  }

  Component.onCompleted: {
    if (overlayActive) {
      activateSurface(activeOverlay)
    }
  }

  Timer {
    id: confirmArmTimer
    interval: 500
    repeat: false
    onTriggered: {
      if (root.overlayActive && overlay.contentRevealed) root.confirmArmed = true
    }
  }

  Timer {
    id: ttlClock
    interval: 1000
    repeat: true
    running: root.activeOverlay !== null
    onTriggered: root.nowMs = Date.now()
  }

  Timer {
    id: exitTimer
    interval: Style.duration(120)
    repeat: false
    onTriggered: {
      root.exitAnimating = false
      if (!root.overlayActive) {
        root.displayOverlay = null
      }
    }
  }

  Ui.OverlayWindow {
    id: overlay

    Region {
      id: emptyMask
    }

    shown: root.overlayActive || root.exitAnimating
    shownLayer: WlrLayer.Overlay
    shownKeyboardFocus: root.overlayActive ? WlrKeyboardFocus.Exclusive : WlrKeyboardFocus.None
    WlrLayershell.namespace: "orca-approval-overlay"
    mask: root.overlayActive ? null : emptyMask

    onVisibleChanged: {
      if (visible && root.overlayActive) {
        Qt.callLater(root.refocus)
      }
    }

    onContentRevealedChanged: {
      if (contentRevealed && root.overlayActive && root.displayOverlay !== null) {
        root.armConfirmation()
        Qt.callLater(root.refocus)
      } else if (!contentRevealed) {
        confirmArmTimer.stop()
        root.confirmArmed = false
      }
    }

    // Scrim backdrop matching PolkitAgent.qml
    Rectangle {
      id: scrimRect
      anchors.fill: parent
      color: root.scrimColor
      opacity: root.visualRevealed ? 1.0 : 0.0

      Behavior on opacity {
        NumberAnimation {
          duration: Style.duration(root.visualRevealed ? 180 : 120)
          easing.type: Easing.OutCubic
        }
      }
    }

    MouseArea {
      anchors.fill: parent
      enabled: root.overlayActive
      onClicked: root.refocus()
    }

    Ui.BorderSurface {
      id: card

      readonly property int hostWidth: overlay.width > 0 ? overlay.width : (overlay.targetScreen ? overlay.targetScreen.width : 1920)
      readonly property int hostHeight: overlay.height > 0 ? overlay.height : (overlay.targetScreen ? overlay.targetScreen.height : 1080)
      readonly property int maxCardWidth: Math.min(
        Style.space(520),
        Math.max(Style.space(320), hostWidth - Style.gapsOut * 2 - Style.space(24))
      )
      readonly property int maxCardHeight: Math.max(
        Style.space(180),
        hostHeight - Style.gapsOut * 2 - Style.space(24)
      )
      readonly property int contentNaturalHeight: Math.ceil(
        cardColumn.implicitHeight + contentTopInset + contentBottomInset
      )

      width: maxCardWidth
      height: Math.min(maxCardHeight, contentNaturalHeight)
      anchors.centerIn: parent
      radius: Style.cornerRadius
      color: root.bgColor
      borderSpec: root.cardBorderSpec
      padding: Style.spacing.panelPadding
      clip: true

      opacity: root.visualRevealed ? 1.0 : 0.0
      scale: root.visualRevealed ? 1.0 : 0.97

      Behavior on opacity {
        NumberAnimation {
          duration: Style.duration(root.visualRevealed ? 180 : 120)
          easing.type: Easing.OutCubic
        }
      }

      Behavior on scale {
        NumberAnimation {
          duration: Style.duration(root.visualRevealed ? 180 : 120)
          easing.type: Easing.Bezier
          easing.bezierCurve: Style.easeOut
        }
      }

      MouseArea {
        anchors.fill: parent
        enabled: root.overlayActive
        onClicked: root.refocus()
      }

      Item {
        id: keyCatcher
        anchors.fill: parent
        focus: root.overlayActive

        Keys.priority: Keys.BeforeItem
        Keys.onPressed: function(event) {
          if (!root.overlayActive) return
          if (event.isAutoRepeat) {
            event.accepted = true
            return
          }
          if (event.key === Qt.Key_Return || event.key === Qt.Key_Enter) {
            if (root.handleHotkey("enter")) event.accepted = true
          } else if (event.key === Qt.Key_Escape) {
            if (root.handleHotkey("escape")) event.accepted = true
          } else if (event.key === Qt.Key_1) {
            if (root.handleHotkey("1")) event.accepted = true
          } else if (event.key === Qt.Key_2) {
            if (root.handleHotkey("2")) event.accepted = true
          } else if (event.key === Qt.Key_3) {
            if (root.handleHotkey("3")) event.accepted = true
          }
        }
      }

      ScrollView {
        id: cardScroll
        anchors.fill: parent
        anchors.topMargin: card.contentTopInset
        anchors.rightMargin: card.contentRightInset
        anchors.bottomMargin: card.contentBottomInset
        anchors.leftMargin: card.contentLeftInset
        clip: true
        ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
        ScrollBar.vertical.policy: cardColumn.implicitHeight > height ? ScrollBar.AsNeeded : ScrollBar.AlwaysOff

        Column {
          id: cardColumn
          width: cardScroll.availableWidth
          spacing: Style.space(12)

          // ---------- Overlay Header: emblem + title/subtitle + risk & TTL badges ----------
          Item {
            id: headerRow
            width: parent.width
            implicitHeight: Math.max(headerBadgeRow.implicitHeight, headerTextCol.implicitHeight, shieldIcon.height)

            Rectangle {
              id: shieldIcon
              width: Style.space(32)
              height: Style.space(32)
              radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(6)) : 0
              anchors.left: parent.left
              anchors.top: parent.top
              color: Util.alpha(root.riskColor, 0.16)
              border.width: 1
              border.color: Util.alpha(root.riskColor, 0.48)

              PlainText {
                anchors.centerIn: parent
                text: root.isHighRisk ? "󰀪" : "󰒃"
                color: root.riskColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.icon
              }
            }

            Column {
              id: headerTextCol
              anchors.left: shieldIcon.right
              anchors.leftMargin: Style.space(10)
              anchors.right: headerBadgeRow.left
              anchors.rightMargin: Style.space(8)
              anchors.verticalCenter: parent.verticalCenter
              spacing: Style.space(2)

              PlainText {
                width: parent.width
                text: root.displayOverlay ? root.displayOverlay.title : ""
                color: root.fgColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.title
                font.bold: true
                wrapMode: Text.WordWrap
                maximumLineCount: 2
                elide: Text.ElideRight
              }

              PlainText {
                visible: !!root.displayOverlay && root.displayOverlay.subtitle !== ""
                width: parent.width
                text: root.displayOverlay ? root.displayOverlay.subtitle : ""
                color: root.mutedColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.bodySmall
                wrapMode: Text.WordWrap
                maximumLineCount: 2
                elide: Text.ElideRight
              }
            }

            Row {
              id: headerBadgeRow
              anchors.right: parent.right
              anchors.top: parent.top
              spacing: Style.space(6)

              // Risk level badge (low / medium / high)
              Rectangle {
                visible: root.riskLabelKey !== ""
                radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
                color: Util.alpha(root.riskColor, 0.16)
                border.width: 1
                border.color: Util.alpha(root.riskColor, 0.50)
                implicitWidth: riskBadgeText.implicitWidth + Style.space(10)
                implicitHeight: riskBadgeText.implicitHeight + Style.space(4)

                PlainText {
                  id: riskBadgeText
                  anchors.centerIn: parent
                  text: root.riskLabelKey !== "" ? root.strings.t(root.riskLabelKey) : ""
                  color: root.riskColor
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  font.bold: true
                }
              }

              // TTL countdown badge when expires_at_ms is set
              Rectangle {
                visible: root.remainingSeconds >= 0
                radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
                color: Util.alpha(root.fgColor, 0.08)
                border.width: 1
                border.color: Util.alpha(root.fgColor, 0.22)
                implicitWidth: ttlText.implicitWidth + Style.space(8)
                implicitHeight: ttlText.implicitHeight + Style.space(4)

                PlainText {
                  id: ttlText
                  anchors.centerIn: parent
                  text: root.remainingSeconds >= 0
                    ? root.strings.t("a2ui.overlay.expiresIn").arg(Commons.I18n.formatNumber(root.remainingSeconds))
                    : ""
                  color: root.remainingSeconds <= 15 ? root.errColor : root.mutedColor
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  font.bold: root.remainingSeconds <= 15
                }
              }
            }
          }

          Rectangle {
            width: parent.width
            height: 1
            color: Util.alpha(root.fgColor, 0.14)
          }

          // ---------- Declarative A2UI Component Tree ----------
          SurfaceRenderer {
            id: surfaceRenderer
            width: parent.width
            surface: root.displayOverlay
            compact: false
            interactive: root.overlayActive
            foregroundColor: root.fgColor
            backgroundColor: root.bgColor
            accentColor: root.accentColor
            urgentColor: root.errColor
            mutedColor: root.mutedColor
            fontFamily: root.fontFamily
            monoFontFamily: Style.font.family
            onActionCompleted: function(surfaceId, actionId, exitCode) {
              if (exitCode !== 0 && root.displayOverlay && root.displayOverlay.surface_id === surfaceId) {
                var escapeAction = Model.findHotkeyAction(root.displayOverlay, "escape")
                if (root.escapeRequested || actionId === escapeAction || actionId === "deny" || actionId === "dismiss") {
                  // Prevent exclusive keyboard focus traps if orcad died, hung,
                  // or already consumed the surface.
                  root.dismissLocally(root.displayOverlay)
                }
              }
            }
          }
        }
      }
    }
  }
}
