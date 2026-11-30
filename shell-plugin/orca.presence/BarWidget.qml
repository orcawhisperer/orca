import QtQuick
import Quickshell
import qs.Commons
import qs.Commons as Commons
import qs.Ui as Ui
import "Model.js" as Model

// Bar widget entry point for orca.presence.
// Renders the compact Orca voice orb (plus active background job badge) in the
// top bar and opens the Orca Drawer (Panel.qml) on click or via
// `omarchy-shell shell toggle orca.presence`.
Ui.Panel {
  id: root
  moduleName: "orca.presence"
  ipcTarget: "orca.presence"

  // Bind to the shared StateStore hosted by Service.qml when available,
  // with a lazy fallback StateStore for non-default bars that don't expose
  // serviceFor().
  property var resolvedService: null

  function resolveService() {
    if (bar && bar.shell && typeof bar.shell.serviceFor === "function") {
      var svc = bar.shell.serviceFor("orca.presence")
      if (svc && svc.stateStore) {
        resolvedService = svc
        return
      }
    }
  }

  Component.onCompleted: {
    resolveService()
    if (!resolvedService) serviceRetryTimer.start()
  }

  onBarChanged: resolveService()

  Timer {
    id: serviceRetryTimer
    interval: 150
    repeat: false
    onTriggered: root.resolveService()
  }

  Loader {
    id: fallbackStoreLoader
    active: !root.resolvedService
    sourceComponent: Component {
      StateStore {}
    }
  }

  readonly property var store: resolvedService ? resolvedService.stateStore : fallbackStoreLoader.item
  readonly property string currentState: store ? store.state : "idle"
  readonly property bool isBusy: store ? store.busy : false
  readonly property bool isListeningOrSpeaking: currentState === "listening" || currentState === "speaking"
  readonly property bool isJobDone: currentState === "job_done"
  readonly property bool isJobAnnouncementError: isJobDone && !!store && !!store.jobAnnouncement && store.jobAnnouncement.status === "failed"
  readonly property bool isError: currentState === "error" || isJobAnnouncementError
  readonly property real audioLevel: store ? store.audioLevel : 0.0
  readonly property int activeJobCount: store ? store.activeJobCount : 0
  readonly property bool hasActiveJobs: activeJobCount > 0
  readonly property bool hasActiveOverlay: !!store && store.activeOverlay !== null
  readonly property var drawerSurfaces: store ? store.drawerSurfaces : []
  readonly property int drawerSurfaceCount: drawerSurfaces ? drawerSurfaces.length : 0
  readonly property bool hasAttention: hasActiveOverlay || drawerSurfaceCount > 0
  readonly property bool browserConnected: store ? store.browserConnected : false
  readonly property string browserActivity: store ? store.browserActivity : ""
  readonly property bool isBrowserActive: store ? store.browserActive : false
  readonly property bool hasUrgentAttention: {
    if (hasActiveOverlay) return true
    if (!drawerSurfaces) return false
    for (var i = 0; i < drawerSurfaces.length; i++) {
      var s = drawerSurfaces[i]
      if (s && (s.risk === "high" || s.category === "crash_triage")) return true
    }
    return false
  }

  Commons.Translations {
    id: strings
    directory: Qt.resolvedUrl("i18n")
  }

  readonly property string safeTooltip: {
    if (root.opened) return ""
    if (hasActiveOverlay) {
      return Model.sanitizeForSharedUi(strings.t("tooltip.barApproval"), 160)
    }
    var jobCountText = Commons.I18n.formatNumber(activeJobCount)
    var actionCountText = Commons.I18n.formatNumber(drawerSurfaceCount)
    if (currentState === "idle") {
      if (isBrowserActive) {
        return Model.sanitizeForSharedUi(
          strings.t("tooltip.barBrowserActive").arg(browserActivity),
          180
        )
      }
      if (hasActiveJobs) {
        var idleJobs = strings.tn("tooltip.barIdleJobs", activeJobCount).arg(jobCountText)
        if (drawerSurfaceCount > 0) {
          return Model.sanitizeForSharedUi(
            strings.tn("tooltip.barWithActions", drawerSurfaceCount).arg(idleJobs).arg(actionCountText),
            200
          )
        }
        return Model.sanitizeForSharedUi(idleJobs, 180)
      }
      if (drawerSurfaceCount > 0) {
        return Model.sanitizeForSharedUi(
          strings.tn("tooltip.barIdleActions", drawerSurfaceCount).arg(actionCountText),
          180
        )
      }
      return Model.sanitizeForSharedUi(strings.t("tooltip.barIdle"), 160)
    }

    var base = ""
    if (isJobDone && store && store.jobAnnouncement && store.jobAnnouncement.title !== "") {
      var heading = isJobAnnouncementError ? strings.t("pill.jobFailed") : strings.t("state.jobDone")
      base = strings.t("tooltip.barJobDone").arg(heading).arg(store.jobAnnouncement.title)
    } else {
      var stateLabel = strings.t(Model.stateLabelKey(currentState))
      if (store && store.locality !== "" && store.ttfaMs !== null && store.ttfaMs !== undefined) {
        var loc = store.locality === "local" ? strings.t("badge.localT0") : strings.t("badge.cloud")
        var detail = loc + " · " + strings.t("unit.ms").arg(Commons.I18n.formatNumber(store.ttfaMs))
        base = strings.t("tooltip.barActiveDetail").arg(stateLabel).arg(detail)
      } else {
        base = strings.t("tooltip.barActive").arg(stateLabel)
      }
    }

    if (hasActiveJobs) {
      base = strings.tn("tooltip.barWithJobs", activeJobCount).arg(base).arg(jobCountText)
    }
    if (drawerSurfaceCount > 0) {
      return Model.sanitizeForSharedUi(
        strings.tn("tooltip.barWithActions", drawerSurfaceCount).arg(base).arg(actionCountText),
        200
      )
    }
    return Model.sanitizeForSharedUi(base, 200)
  }

  onSafeTooltipChanged: {
    if (root.bar && button.tooltipHovered && !root.opened) {
      root.bar.showTooltip(button, safeTooltip)
    }
  }

  implicitWidth: button.implicitWidth
  implicitHeight: button.implicitHeight

  Ui.WidgetButton {
    id: button
    anchors.fill: parent
    bar: root.bar
    labelVisible: false
    hasVisualContent: true
    tooltipText: root.safeTooltip
    active: root.opened || root.isBusy || root.isError || root.hasActiveJobs || root.isJobDone || root.hasAttention || root.isBrowserActive
    activeColor: (root.isError || root.hasUrgentAttention)
      ? (root.bar ? root.bar.urgent : Commons.Color.urgent)
      : Commons.Color.accent
    fixedWidth: vertical ? -1 : Math.ceil(Math.max(Style.bar.iconSlot, orbContent.implicitWidth + (root.hasActiveJobs ? Style.space(10) : 0)))
    fixedHeight: vertical ? Math.ceil(Math.max(Style.bar.iconSlot, orbContent.implicitHeight + (root.hasActiveJobs ? Style.space(8) : 0))) : -1

    Grid {
      id: orbContent
      anchors.centerIn: parent
      columns: button.vertical ? 1 : 2
      spacing: Style.space(4)
      horizontalItemAlignment: Grid.AlignHCenter
      verticalItemAlignment: Grid.AlignVCenter
      scale: button.pressScale

      Item {
        id: orbIcon
        readonly property real iconPx: Math.max(14, Math.round(Style.bar.iconSize))
        width: iconPx
        height: iconPx

        readonly property color strokeColor: (root.isError || root.hasActiveOverlay)
          ? (root.bar ? root.bar.urgent : Commons.Color.urgent)
          : ((root.isBusy || root.opened || root.hasActiveJobs || root.isJobDone || root.hasAttention || root.isBrowserActive) ? Commons.Color.accent : root.barForeground)

        property real pulsePhase: 0.0

        Timer {
          interval: 90
          repeat: true
          running: (root.isBusy || root.hasActiveJobs || root.hasAttention || root.isBrowserActive) && root.visible && !Style.reduceMotion
          onTriggered: orbIcon.pulsePhase = (orbIcon.pulsePhase + 0.45) % (Math.PI * 2)
        }

        // Fixed outer orb ring keeps optical bounds rock-solid (zero jitter).
        Rectangle {
          anchors.fill: parent
          radius: width / 2
          color: root.isError
            ? Util.alpha(orbIcon.strokeColor, 0.20)
            : ((root.isBusy || root.hasActiveJobs || root.isBrowserActive)
              ? Util.alpha(
                  Commons.Color.accent,
                  Style.reduceMotion
                    ? ((root.isBusy || root.isBrowserActive) ? 0.22 : 0.14)
                    : ((root.isBusy || root.isBrowserActive)
                      ? (0.14 + 0.12 * (0.5 + 0.5 * Math.sin(orbIcon.pulsePhase)))
                      : (0.08 + 0.10 * (0.5 + 0.5 * Math.sin(orbIcon.pulsePhase * 0.5))))
                )
              : "transparent")
          border.width: 1.5
          border.color: orbIcon.strokeColor

          Behavior on border.color {
            ColorAnimation { duration: Style.duration(160) }
          }
        }

        // Three centered voice bars inside the orb
        Row {
          anchors.centerIn: parent
          spacing: 1.5

          Repeater {
            model: [0.46, 0.88, 0.46]

            Rectangle {
              required property int index
              required property real modelData

              readonly property real dynamicScale: {
                if (!root.isBusy) return modelData
                if (Style.reduceMotion) return Math.min(1.0, modelData + 0.14)
                var wave = 0.5 + 0.5 * Math.sin(orbIcon.pulsePhase + index * 1.2)
                var energy = root.isListeningOrSpeaking
                  ? Math.max(0.35 + 0.35 * wave, Math.sqrt(root.audioLevel))
                  : (0.42 + 0.38 * wave)
                return Math.max(0.34, Math.min(1.0, energy * (index === 1 ? 1.0 : 0.78)))
              }

              width: 1.8
              height: Math.max(3, Math.round(orbIcon.iconPx * 0.56 * dynamicScale))
              radius: width / 2
              anchors.verticalCenter: parent.verticalCenter
              color: orbIcon.strokeColor

              Behavior on height {
                NumberAnimation {
                  duration: Style.duration(90)
                  easing.type: Easing.OutCubic
                }
              }
            }
          }
        }

        // Subtle attention indicator dot when a pending drawer card or approval
        // overlay needs attention.
        Rectangle {
          id: attentionDot
          visible: root.hasAttention
          width: Math.max(5, Style.space(5))
          height: width
          radius: width / 2
          anchors.right: parent.right
          anchors.top: parent.top
          anchors.rightMargin: -1
          anchors.topMargin: -1
          color: root.hasUrgentAttention
            ? (root.bar ? root.bar.urgent : Commons.Color.urgent)
            : Commons.Color.accent
          border.width: 1
          border.color: root.bar ? root.bar.background : Commons.Color.bar.background
          opacity: Style.reduceMotion
            ? 1.0
            : (0.68 + 0.32 * (0.5 + 0.5 * Math.sin(orbIcon.pulsePhase * 0.7)))
        }
      }

      // Crisp accent count badge when background jobs are active, with a gentle
      // theme-colored breathing pulse respecting Style.reduceMotion.
      Rectangle {
        id: jobBadge
        visible: root.hasActiveJobs
        property real pulseFillAlpha: 0.22

        implicitHeight: Math.max(Style.space(14), jobBadgeText.implicitHeight + Style.space(2))
        implicitWidth: Math.max(implicitHeight, jobBadgeText.implicitWidth + Style.space(7))
        radius: Style.cornerRadius > 0 ? Math.min(Style.cornerRadius, implicitHeight / 2) : implicitHeight / 2
        color: Util.alpha(Commons.Color.accent, Style.reduceMotion ? 0.22 : pulseFillAlpha)
        border.width: 1
        border.color: Util.alpha(Commons.Color.accent, Style.reduceMotion ? 0.60 : (0.38 + pulseFillAlpha))

        SequentialAnimation on pulseFillAlpha {
          id: jobBadgePulse
          running: root.hasActiveJobs && root.visible && !Style.reduceMotion
          loops: Animation.Infinite
          onRunningChanged: if (!running) jobBadge.pulseFillAlpha = 0.22

          NumberAnimation {
            from: 0.14
            to: 0.34
            duration: Style.duration(900)
            easing.type: Easing.OutCubic
          }
          NumberAnimation {
            from: 0.34
            to: 0.14
            duration: Style.duration(900)
            easing.type: Easing.OutCubic
          }
        }

        PlainText {
          id: jobBadgeText
          anchors.centerIn: parent
          text: Commons.I18n.formatNumber(root.activeJobCount)
          color: Commons.Color.accent
          font.family: root.bar && root.bar.fontFamily ? root.bar.fontFamily : Style.font.family
          font.pixelSize: Style.font.caption
          font.bold: true
        }
      }
    }

    onPressed: function(b) {
      if (b === Qt.RightButton) {
        Util.execArgv(["orca-ctl", "ptt-toggle"])
      } else {
        root.toggle()
      }
    }
  }

  // Local Orca Drawer (Panel.qml built on Ui.KeyboardPanel)
  Panel {
    id: drawer
    anchorItem: button
    owner: root
    hostPanel: root
    bar: root.bar
    open: root.opened
    store: root.store
    strings: strings
  }
}
