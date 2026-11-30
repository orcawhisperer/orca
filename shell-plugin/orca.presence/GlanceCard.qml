import QtQuick
import QtQuick.Controls
import Quickshell
import Quickshell.Wayland
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui
import "Model.js" as Model

// Non-blocking Glanceable Response Card hosted by Service.qml.
//
// Focus & UX invariants:
// - Uses Ui.OverlayWindow on WlrLayer.Overlay with WlrKeyboardFocus.None so it
//   NEVER steals keyboard focus from the user's terminal, browser, or editor.
// - Input mask is tightly scoped to the card rectangle only; clicks anywhere
//   else on screen pass straight through.
// - Renders store.activeGlance when non-null, unexpired, no ApprovalOverlay is
//   active, and the Orca Drawer is closed.
// - Pauses auto-hide while the pointer hovers anywhere over the card (including
//   child buttons and scrollable content) via HoverHandler.
// - Renders declarative A2UI v1.1 body strictly via SurfaceRenderer.
Item {
  id: root
  visible: false

  required property var store
  required property var strings
  property var shell: null

  property double nowMs: Date.now()
  property string locallyDismissedSurfaceId: ""
  property string locallyDismissedNonce: ""
  property var displayGlance: null
  property bool exitAnimating: false

  readonly property var activeGlance: store ? store.activeGlance : null
  readonly property bool hasActiveOverlay: !!store && store.activeOverlay !== null
  readonly property bool panelOpen: !!store && store.panelOpen === true
  readonly property bool cardHovered: cardHover.hovered

  readonly property bool activeLocallyDismissed: activeGlance !== null
    && locallyDismissedSurfaceId !== ""
    && activeGlance.surface_id === locallyDismissedSurfaceId
    && activeGlance.nonce === locallyDismissedNonce
  readonly property bool displayLocallyDismissed: displayGlance !== null
    && locallyDismissedSurfaceId !== ""
    && displayGlance.surface_id === locallyDismissedSurfaceId
    && displayGlance.nonce === locallyDismissedNonce

  readonly property bool activeExpired: activeGlance !== null && Model.isSurfaceExpired(activeGlance, nowMs)
  readonly property bool activeEligible: activeGlance !== null && !activeExpired && !activeLocallyDismissed
  // While the user hovers the card, hold it visible even if its TTL elapses or
  // the daemon clears active_glance, until hover leaves or an overlay/drawer opens.
  readonly property bool hoverHeld: cardHovered && displayGlance !== null && !displayLocallyDismissed
  readonly property bool glanceActive: !hasActiveOverlay && !panelOpen && (activeEligible || hoverHeld)
  readonly property bool visualRevealed: root.glanceActive && overlay.contentRevealed && root.displayGlance !== null

  readonly property var barRef: shell && shell.bar ? shell.bar : null
  readonly property string barPosition: barRef ? String(barRef.position || "top") : "top"
  readonly property bool barHidden: barRef ? barRef.barHidden === true : false
  readonly property string activeScreenName: overlay.targetScreen ? String(overlay.targetScreen.name || "") : ""
  readonly property int barThickness: {
    if (barHidden) return 0
    if (barRef) {
      var sz = Number(typeof barRef.barSizeFor === "function" ? barRef.barSizeFor(activeScreenName) : barRef.barSize)
      if (isFinite(sz) && sz > 0) return Math.round(sz)
    }
    return Style.bar.sizeHorizontal
  }
  readonly property int topOffset: (barPosition === "top" ? barThickness : 0) + Style.gapsOut + Style.space(8)
  readonly property int rightOffset: (barPosition === "right" ? barThickness : 0) + Style.gapsOut + Style.space(8)
  readonly property string fontFamily: barRef && barRef.fontFamily ? barRef.fontFamily : Style.font.family

  readonly property color bgColor: Util.alpha(Commons.Color.popups.background, 0.96)
  readonly property color fgColor: Commons.Color.popups.text
  readonly property color mutedColor: Util.alpha(Commons.Color.popups.text, 0.68)
  readonly property color accentColor: Commons.Color.accent
  readonly property color urgentColor: Commons.Color.urgent
  readonly property color mediumRiskColor: Qt.rgba(
    (accentColor.r + urgentColor.r) * 0.5,
    (accentColor.g + urgentColor.g) * 0.5,
    (accentColor.b + urgentColor.b) * 0.5,
    1.0
  )

  readonly property string currentCategory: displayGlance ? displayGlance.category : ""
  readonly property string categoryLabelKey: Model.a2uiCategoryLabelKey(currentCategory)
  readonly property string categoryGlyph: Model.a2uiCategoryGlyph(currentCategory)
  readonly property color cardAccent: {
    if (!displayGlance) return accentColor
    if (displayGlance.risk === "high" || displayGlance.category === "crash_triage") return urgentColor
    if (displayGlance.risk === "medium") return mediumRiskColor
    return accentColor
  }

  function dismissLocally(surface) {
    var target = surface || root.displayGlance || root.activeGlance
    if (!target || typeof target !== "object") return
    root.locallyDismissedSurfaceId = String(target.surface_id || "")
    root.locallyDismissedNonce = String(target.nonce || "")
  }

  function dismissGlance() {
    var target = root.displayGlance || root.activeGlance
    if (!target || typeof target !== "object") return
    root.dismissLocally(target)
    var argv = Model.buildUiActionArgv(target.surface_id, "dismiss", target.nonce)
    if (argv) {
      Util.execArgv(["orca-ctl", "ui-action", target.surface_id, "dismiss", target.nonce])
    }
  }

  function activateSurface(nextGlance) {
    if (!nextGlance) return
    var sameSurface = root.displayGlance !== null
      && root.displayGlance.surface_id === nextGlance.surface_id
      && root.displayGlance.nonce === nextGlance.nonce
    if (sameSurface && !root.exitAnimating) {
      return
    }
    exitTimer.stop()
    exitAnimating = false
    displayGlance = nextGlance
  }

  function cancelImmediately() {
    exitTimer.stop()
    exitAnimating = false
    displayGlance = null
  }

  onActiveGlanceChanged: {
    nowMs = Date.now()
    if (activeGlance !== null && (activeGlance.surface_id !== locallyDismissedSurfaceId || activeGlance.nonce !== locallyDismissedNonce)) {
      locallyDismissedSurfaceId = ""
      locallyDismissedNonce = ""
    }
    if (activeEligible && !hasActiveOverlay && !panelOpen) {
      activateSurface(activeGlance)
    }
  }

  onHasActiveOverlayChanged: {
    if (hasActiveOverlay) {
      cancelImmediately()
    }
  }

  onPanelOpenChanged: {
    if (panelOpen) {
      cancelImmediately()
    }
  }

  onCardHoveredChanged: {
    if (!cardHovered) {
      nowMs = Date.now()
    }
  }

  onGlanceActiveChanged: {
    if (glanceActive) {
      if (activeEligible) {
        activateSurface(activeGlance)
      }
    } else {
      var exitMs = Style.duration(140)
      if (exitMs > 0 && displayGlance !== null && overlay.contentRevealed && !hasActiveOverlay && !panelOpen) {
        exitAnimating = true
        exitTimer.interval = exitMs
        exitTimer.restart()
      } else {
        cancelImmediately()
      }
    }
  }

  Component.onCompleted: {
    if (glanceActive && activeEligible) {
      activateSurface(activeGlance)
    }
  }

  // Tick once per second while a glance surface with a TTL is live and unhovered.
  Timer {
    id: ttlClock
    interval: 1000
    repeat: true
    running: root.activeGlance !== null
      && root.activeGlance.expires_at_ms !== null
      && root.activeGlance.expires_at_ms !== undefined
      && !root.cardHovered
    onTriggered: root.nowMs = Date.now()
  }

  Timer {
    id: exitTimer
    interval: Style.duration(140)
    repeat: false
    onTriggered: {
      root.exitAnimating = false
      if (!root.glanceActive) {
        root.displayGlance = null
      }
    }
  }

  Ui.OverlayWindow {
    id: overlay

    shown: root.glanceActive || root.exitAnimating
    shownLayer: WlrLayer.Overlay
    shownKeyboardFocus: WlrKeyboardFocus.None
    WlrLayershell.namespace: "orca-glance-card"
    // Non-blocking: only the card itself receives pointer events; everything else passes through.
    mask: Region {
      item: root.glanceActive ? card : null
    }

    Ui.BorderSurface {
      id: card

      readonly property int hostWidth: overlay.width > 0 ? overlay.width : (overlay.targetScreen ? overlay.targetScreen.width : 1920)
      readonly property int hostHeight: overlay.height > 0 ? overlay.height : (overlay.targetScreen ? overlay.targetScreen.height : 1080)
      readonly property int maxCardWidth: Math.min(
        Style.space(380),
        Math.max(Style.space(260), hostWidth - Style.gapsOut * 2 - Style.space(16))
      )
      readonly property int maxCardHeight: Math.min(
        Style.space(340),
        Math.max(Style.space(140), hostHeight - root.topOffset - Style.gapsOut - Style.space(16))
      )
      readonly property int contentNaturalHeight: Math.ceil(
        cardColumn.implicitHeight + contentTopInset + contentBottomInset
      )

      width: maxCardWidth
      height: Math.min(maxCardHeight, contentNaturalHeight)
      anchors.right: parent.right
      anchors.rightMargin: root.rightOffset
      anchors.top: parent.top
      anchors.topMargin: root.topOffset

      radius: Style.cornerRadius
      color: root.bgColor
      borderSpec: Border.localOrSurfaceSpec(
        "popups",
        "border",
        root.cardAccent,
        Commons.Color.popups.border,
        Math.max(1, Style.space(1.5))
      )
      padding: Style.space(12)
      clip: true

      opacity: root.visualRevealed ? 1.0 : 0.0
      transform: Translate {
        y: root.visualRevealed ? 0 : -Style.space(8)
        Behavior on y {
          NumberAnimation {
            duration: Style.duration(root.visualRevealed ? 180 : 140)
            easing.type: Easing.Bezier
            easing.bezierCurve: Style.easeOut
          }
        }
      }

      Behavior on opacity {
        NumberAnimation {
          duration: Style.duration(root.visualRevealed ? 180 : 140)
          easing.type: Easing.OutCubic
        }
      }

      HoverHandler {
        id: cardHover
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
          spacing: Style.space(8)

          // ---------- Glance Header: category glyph + title/subtitle + dismiss × ----------
          Item {
            id: headerRow
            width: parent.width
            implicitHeight: Math.max(headerTextCol.implicitHeight, headerRightRow.implicitHeight, glyphBox.height)

            Rectangle {
              id: glyphBox
              width: Style.space(22)
              height: Style.space(22)
              radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
              anchors.left: parent.left
              anchors.top: parent.top
              color: Util.alpha(root.cardAccent, 0.16)
              border.width: 1
              border.color: Util.alpha(root.cardAccent, 0.45)

              PlainText {
                anchors.centerIn: parent
                text: root.categoryGlyph
                color: root.cardAccent
                font.family: root.fontFamily
                font.pixelSize: Style.font.iconSmall
              }
            }

            Column {
              id: headerTextCol
              anchors.left: glyphBox.right
              anchors.leftMargin: Style.space(8)
              anchors.right: headerRightRow.left
              anchors.rightMargin: Style.space(6)
              anchors.verticalCenter: parent.verticalCenter
              spacing: Style.space(2)

              PlainText {
                width: parent.width
                text: root.displayGlance ? root.displayGlance.title : ""
                color: root.fgColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.body
                font.bold: true
                wrapMode: Text.WordWrap
                maximumLineCount: 2
                elide: Text.ElideRight
              }

              PlainText {
                visible: !!root.displayGlance && root.displayGlance.subtitle !== ""
                width: parent.width
                text: root.displayGlance ? root.displayGlance.subtitle : ""
                color: root.mutedColor
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                elide: Text.ElideRight
                maximumLineCount: 1
              }
            }

            Row {
              id: headerRightRow
              anchors.right: parent.right
              anchors.top: parent.top
              spacing: Style.space(4)

              Rectangle {
                visible: root.categoryLabelKey !== ""
                anchors.verticalCenter: parent.verticalCenter
                radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, Style.space(4)) : 0
                color: Util.alpha(root.cardAccent, 0.14)
                border.width: 1
                border.color: Util.alpha(root.cardAccent, 0.36)
                implicitWidth: catLabel.implicitWidth + Style.space(8)
                implicitHeight: catLabel.implicitHeight + Style.space(3)

                PlainText {
                  id: catLabel
                  anchors.centerIn: parent
                  text: root.categoryLabelKey !== "" ? root.strings.t(root.categoryLabelKey) : ""
                  color: root.cardAccent
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  font.bold: true
                }
              }

              Ui.PanelActionButton {
                id: dismissButton
                anchors.verticalCenter: parent.verticalCenter
                iconText: "󰅖"
                tooltipText: Model.sanitizeForSharedUi(root.strings.t("tooltip.dismiss"), 60)
                foreground: root.mutedColor
                hoverColor: root.fgColor
                fontFamily: root.fontFamily
                fontSize: Style.font.iconSmall
                onClicked: root.dismissGlance()
              }
            }
          }

          Rectangle {
            width: parent.width
            height: 1
            color: Util.alpha(root.fgColor, 0.14)
          }

          // ---------- Declarative A2UI v1.1 Component Tree ----------
          SurfaceRenderer {
            id: surfaceRenderer
            width: parent.width
            surface: root.displayGlance
            compact: true
            interactive: root.glanceActive
            copiedLabel: root.strings.t("a2ui.copy.copied")
            foregroundColor: root.fgColor
            backgroundColor: Commons.Color.popups.background
            accentColor: root.accentColor
            urgentColor: root.urgentColor
            mutedColor: root.mutedColor
            fontFamily: root.fontFamily
            monoFontFamily: Style.font.family
            onActionCompleted: function(surfaceId, actionId, exitCode) {
              if (root.displayGlance && root.displayGlance.surface_id === surfaceId) {
                if (actionId === "dismiss" || (exitCode === 0 && (actionId === "open_workdir" || actionId === "open_terminal"))) {
                  root.dismissLocally(root.displayGlance)
                }
              }
            }
          }
        }
      }
    }
  }
}
