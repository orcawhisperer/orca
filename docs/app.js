(function () {
  "use strict";

  // ---------------------------------------------------------------------------
  // Cryptographic 128-bit single-use nonce generator (32 lowercase hex chars,
  // matching A2UI_NONCE_HEX_LEN in src/a2ui.rs).
  // ---------------------------------------------------------------------------
  var fallbackNonceCounter = 1;

  function mintNonce() {
    if (window.crypto && typeof window.crypto.getRandomValues === "function") {
      var bytes = new Uint8Array(16);
      window.crypto.getRandomValues(bytes);
      var hex = "";
      for (var i = 0; i < bytes.length; i++) {
        hex += bytes[i].toString(16).padStart(2, "0");
      }
      return hex;
    }
    var seed = (Date.now().toString(16) + (fallbackNonceCounter++).toString(16)).repeat(4);
    return seed.slice(0, 32).toLowerCase();
  }

  // ---------------------------------------------------------------------------
  // Safe clipboard copy with transient button feedback (DOM-only).
  // ---------------------------------------------------------------------------
  function copyTextToClipboard(text, triggerButton, statusMessage) {
    var restoreLabel = triggerButton ? triggerButton.textContent : "";

    function markCopied() {
      if (triggerButton) {
        triggerButton.textContent = "Copied";
        window.setTimeout(function () {
          triggerButton.textContent = restoreLabel;
        }, 1600);
      }
      if (statusMessage) {
        setIpcLog(statusMessage);
      }
    }

    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      navigator.clipboard.writeText(text).then(markCopied, function () {
        fallbackCopy(text, markCopied);
      });
    } else {
      fallbackCopy(text, markCopied);
    }
  }

  function fallbackCopy(text, onSuccess) {
    var area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    area.style.pointerEvents = "none";
    document.body.appendChild(area);
    area.select();
    try {
      document.execCommand("copy");
      onSuccess();
    } catch (_err) {
      setIpcLog("Clipboard access blocked by browser context — copy manually from code block.");
    }
    document.body.removeChild(area);
  }

  // ---------------------------------------------------------------------------
  // Interactive State for the 4 A2UI v1.1 Gallery Surfaces
  // ---------------------------------------------------------------------------
  var state = {
    activeTab: "usage",
    jsonVisible: false,
    usageWindow: "1",
    triageWorkdirOpened: false,
    controls: {
      activeSinkIndex: 0,
      brightness: 70,
      scale: "2.0x",
      swapped: false,
      mirrored: false
    },
    approval: {
      scenario: "browser", // "browser" | "execute"
      resolution: null // null | "approved" | "denied"
    },
    nonces: {
      usage: mintNonce(),
      triage: mintNonce(),
      controls: mintNonce(),
      approval: mintNonce()
    },
    consumed: {
      usage: false,
      triage: false,
      controls: false,
      approval: false
    }
  };

  var USAGE_WINDOWS = {
    "1": {
      label: "Today (1D)",
      turns: 42,
      localTurns: 34,
      cloudTurns: 8,
      localPct: 81,
      tokens: "14.2k",
      tokensSub: "8.9k in · 5.3k out",
      cost: "$0.004",
      costSub: "Gemini Flash paid tier",
      latencies: [
        { label: "Tier-0 / Routines", sublabel: "Local router + routines.toml", value: "p50 11 ms · p95 19 ms", badge: "$0", tone: "success" },
        { label: "Kokoro-82M TTS", sublabel: "FP32 ONNX · 8 intra-threads", value: "p50 248 ms · p95 294 ms", badge: "Local", tone: "accent" },
        { label: "Gemini Flash RTT", sublabel: "Warm HTTP/2 · 50 typed tools", value: "p50 412 ms · p95 680 ms", badge: "Cloud", tone: "medium" },
        { label: "orca.sock Cancel", sublabel: "Instant barge-in submap", value: "p50 1.4 ms · p95 1.9 ms", badge: "IPC", tone: "success" }
      ],
      topTools: [
        { label: "brightness_adjust", value: "11x", badge: "T0", tone: "success" },
        { label: "audio_device", value: "8x", badge: "T0", tone: "success" },
        { label: "system_inspect", value: "6x", badge: "ReadOnly", tone: "accent" },
        { label: "browser_media", value: "5x", badge: "MV3", tone: "accent" }
      ],
      tip: "Reflex tip: \"switch to headphones\" matched 4 times today — promote to routines.toml for <20 ms $0 execution."
    },
    "7": {
      label: "7 Days (7D)",
      turns: 286,
      localTurns: 224,
      cloudTurns: 62,
      localPct: 78,
      tokens: "98.4k",
      tokensSub: "63.1k in · 35.3k out",
      cost: "$0.029",
      costSub: "$0.004 / day avg",
      latencies: [
        { label: "Tier-0 / Routines", sublabel: "Local router + routines.toml", value: "p50 12 ms · p95 19 ms", badge: "$0", tone: "success" },
        { label: "Kokoro-82M TTS", sublabel: "FP32 ONNX · 8 intra-threads", value: "p50 254 ms · p95 308 ms", badge: "Local", tone: "accent" },
        { label: "Gemini Flash RTT", sublabel: "Warm HTTP/2 · 50 typed tools", value: "p50 438 ms · p95 740 ms", badge: "Cloud", tone: "medium" },
        { label: "orca.sock Cancel", sublabel: "Instant barge-in submap", value: "p50 1.5 ms · p95 2.0 ms", badge: "IPC", tone: "success" }
      ],
      topTools: [
        { label: "brightness_adjust", value: "64x", badge: "T0", tone: "success" },
        { label: "workspace_switch", value: "51x", badge: "T0", tone: "success" },
        { label: "audio_device", value: "39x", badge: "T0", tone: "success" },
        { label: "delegate_task", value: "14x", badge: "bwrap", tone: "medium" }
      ],
      tip: "78% of weekly turns stayed completely on-device with zero network roundtrips."
    },
    "30": {
      label: "30 Days (30D)",
      turns: 1184,
      localTurns: 959,
      cloudTurns: 225,
      localPct: 81,
      tokens: "384.6k",
      tokensSub: "249.2k in · 135.4k out",
      cost: "$0.114",
      costSub: "959 turns at $0.00",
      latencies: [
        { label: "Tier-0 / Routines", sublabel: "Local router + routines.toml", value: "p50 11 ms · p95 18 ms", badge: "$0", tone: "success" },
        { label: "Kokoro-82M TTS", sublabel: "FP32 ONNX · 8 intra-threads", value: "p50 254 ms · p95 312 ms", badge: "Local", tone: "accent" },
        { label: "Gemini Flash RTT", sublabel: "Warm HTTP/2 · 50 typed tools", value: "p50 429 ms · p95 715 ms", badge: "Cloud", tone: "medium" },
        { label: "orca.sock Cancel", sublabel: "Instant barge-in submap", value: "p50 1.4 ms · p95 1.9 ms", badge: "IPC", tone: "success" }
      ],
      topTools: [
        { label: "brightness_adjust", value: "248x", badge: "T0", tone: "success" },
        { label: "workspace_switch", value: "212x", badge: "T0", tone: "success" },
        { label: "audio_device", value: "164x", badge: "T0", tone: "success" },
        { label: "system_inspect", value: "91x", badge: "ReadOnly", tone: "accent" }
      ],
      tip: "Ledger ready for local distillation: run `orca-ctl export-dataset --since-days 30` for PII-scrubbed JSONL."
    }
  };

  var AUDIO_SINKS = [
    {
      label: "USB-C DAC Headphones",
      sink_name: "alsa_output.usb-dac.analog-stereo",
      volume: "68%",
      headset: true
    },
    {
      label: "Built-in Laptop Speakers",
      sink_name: "alsa_output.platform-sound.j316-convolver",
      volume: "52%",
      headset: false
    },
    {
      label: "Studio Display Audio",
      sink_name: "alsa_output.usb-studio-display.iec958",
      volume: "74%",
      headset: true
    }
  ];

  // ---------------------------------------------------------------------------
  // A2UI v1.1 Surface Builders (exact schema matching src/a2ui.rs)
  // ---------------------------------------------------------------------------
  function buildUsageSurface() {
    var win = USAGE_WINDOWS[state.usageWindow] || USAGE_WINDOWS["1"];
    var nowMs = 1764449200000;
    var summaryText = [
      "Orca Usage (" + win.label + ")",
      "Turns: " + win.turns + " (" + win.localTurns + " local / " + win.cloudTurns + " cloud, " + win.localPct + "% local)",
      "Tokens: " + win.tokens + " (" + win.tokensSub + ")",
      "Est. Cost: " + win.cost,
      "Tier-0 / Routines: " + win.latencies[0].value,
      "Kokoro-82M TTS: " + win.latencies[1].value
    ].join("\n");

    return {
      version: 1,
      surface_id: "usage_" + state.usageWindow + "d",
      placement: "drawer",
      category: "usage_metrics",
      nonce: state.nonces.usage,
      title: "Usage · " + win.label,
      subtitle: win.turns + " turns · " + win.localPct + "% local · " + win.cost,
      risk: null,
      components: [
        {
          type: "column",
          spacing: 8,
          children: [
            {
              type: "row",
              spacing: 6,
              children: [
                {
                  type: "metric_tile",
                  label: "Turns",
                  value: String(win.turns),
                  sublabel: win.localTurns + " local · " + win.cloudTurns + " cloud",
                  tone: "default"
                },
                {
                  type: "metric_tile",
                  label: "Local %",
                  value: win.localPct + "%",
                  sublabel: "T0 & routines ($0)",
                  tone: "success"
                },
                {
                  type: "metric_tile",
                  label: "Tokens",
                  value: win.tokens,
                  sublabel: win.tokensSub,
                  tone: "accent"
                },
                {
                  type: "metric_tile",
                  label: "Est. Cost",
                  value: win.cost,
                  sublabel: win.costSub,
                  tone: "accent"
                }
              ]
            },
            {
              type: "progress_bar",
              label: "Local vs Cloud Routing",
              value: win.localPct,
              value_text: win.localPct + "% local ($0)",
              tone: "success"
            },
            {
              type: "card",
              title: "Stage Latencies (p50 / p95)",
              children: [
                {
                  type: "column",
                  spacing: 4,
                  children: win.latencies.map(function (row) {
                    return {
                      type: "list_row",
                      label: row.label,
                      sublabel: row.sublabel,
                      value: row.value,
                      badge: row.badge,
                      tone: row.tone
                    };
                  })
                }
              ]
            },
            {
              type: "card",
              title: "Top Tools",
              children: [
                {
                  type: "column",
                  spacing: 4,
                  children: win.topTools.map(function (row) {
                    return {
                      type: "list_row",
                      label: row.label,
                      value: row.value,
                      badge: row.badge,
                      tone: row.tone
                    };
                  })
                }
              ]
            },
            {
              type: "text",
              text: win.tip,
              tone: "accent",
              weight: "normal"
            },
            { type: "divider" },
            {
              type: "row",
              spacing: 6,
              children: [
                {
                  type: "button",
                  action_id: "window_1",
                  label: "1D",
                  style: state.usageWindow === "1" ? "primary" : "secondary"
                },
                {
                  type: "button",
                  action_id: "window_7",
                  label: "7D",
                  style: state.usageWindow === "7" ? "primary" : "secondary"
                },
                {
                  type: "button",
                  action_id: "window_30",
                  label: "30D",
                  style: state.usageWindow === "30" ? "primary" : "secondary"
                },
                {
                  type: "copy_button",
                  label: "Copy Summary",
                  copy_text: summaryText,
                  style: "ghost"
                }
              ]
            }
          ]
        }
      ],
      created_at_ms: nowMs,
      expires_at_ms: nowMs + 12000
    };
  }

  function buildTriageSurface() {
    var nowMs = 1764449200000;
    var gitCommand = "git -C ~/Work/orca diff --stat HEAD~2..HEAD";

    return {
      version: 1,
      surface_id: "inspect_git_status",
      placement: "drawer",
      category: "info_card",
      nonce: state.nonces.triage,
      title: "Git Repository Triage",
      subtitle: "~/Work/orca · jailed inside [jobs].allowed_workdirs",
      risk: null,
      components: [
        {
          type: "column",
          spacing: 8,
          children: [
            {
              type: "row",
              spacing: 6,
              children: [
                { type: "badge", label: "Read-Only", tone: "success" },
                { type: "badge", label: "system_inspect", tone: "accent" },
                { type: "badge", label: state.triageWorkdirOpened ? "Terminal Launched" : "Workdir Jailed", tone: state.triageWorkdirOpened ? "accent" : "muted" }
              ]
            },
            {
              type: "row",
              spacing: 6,
              children: [
                { type: "metric_tile", label: "Branch", value: "main", sublabel: "origin/main +2", tone: "accent" },
                { type: "metric_tile", label: "Modified", value: "3 files", sublabel: "0 untracked", tone: "medium" },
                { type: "metric_tile", label: "Diff Stat", value: "+148 / -34", sublabel: "staged & unstaged", tone: "success" },
                { type: "metric_tile", label: "Tests", value: "392 / 392", sublabel: "cargo test clean", tone: "success" }
              ]
            },
            {
              type: "card",
              title: "Recent Working Tree Changes",
              children: [
                {
                  type: "column",
                  spacing: 4,
                  children: [
                    { type: "list_row", label: "src/a2ui.rs", sublabel: "A2UI v1.1 Glance & Usage builders", value: "+82 -14", badge: "M", tone: "accent" },
                    { type: "list_row", label: "src/router_t0.rs", sublabel: "Brightness & routine triggers", value: "+44 -12", badge: "M", tone: "accent" },
                    { type: "list_row", label: "src/duplex.rs", sublabel: "Headset-only barge-in guard", value: "+22 -8", badge: "M", tone: "success" }
                  ]
                }
              ]
            },
            {
              type: "code_block",
              text: gitCommand,
              max_lines: 4
            },
            { type: "divider" },
            {
              type: "row",
              spacing: 6,
              children: [
                {
                  type: "button",
                  action_id: "open_workdir",
                  label: state.triageWorkdirOpened ? "Workdir Opened (Jailed)" : "Open Workdir",
                  style: "primary"
                },
                {
                  type: "copy_button",
                  label: "Copy Git Command",
                  copy_text: gitCommand,
                  style: "secondary"
                }
              ]
            }
          ]
        }
      ],
      created_at_ms: nowMs,
      expires_at_ms: nowMs + 12000
    };
  }

  function buildControlsSurface() {
    var nowMs = 1764449200000;
    var activeSink = AUDIO_SINKS[state.controls.activeSinkIndex];
    var bargeBadge = activeSink.headset
      ? { label: "Headset Barge-In Armed (AEC3)", tone: "success" }
      : { label: "Speaker · Barge-In Paused", tone: "medium" };

    var leftDisplay = state.controls.swapped ? "DP-1 · Studio Display 5K" : "eDP-1 · Built-in Liquid Retina";
    var rightDisplay = state.controls.swapped ? "eDP-1 · Built-in Liquid Retina" : "DP-1 · Studio Display 5K";

    var sinkButtons = [];
    for (var i = 0; i < AUDIO_SINKS.length; i++) {
      if (i !== state.controls.activeSinkIndex) {
        sinkButtons.push({
          type: "button",
          action_id: "switch_" + i,
          label: "Use " + AUDIO_SINKS[i].label.split(" ")[0] + " " + AUDIO_SINKS[i].label.split(" ")[1],
          style: "secondary"
        });
      }
    }

    return {
      version: 1,
      surface_id: "quick_control_desktop",
      placement: "drawer",
      category: "quick_control",
      nonce: state.nonces.controls,
      title: "Audio & Monitor Quick-Control",
      subtitle: "PipeWire sinks · Hyprland monitors · live simulated state",
      risk: null,
      components: [
        {
          type: "column",
          spacing: 8,
          children: [
            {
              type: "row",
              spacing: 6,
              children: [
                { type: "badge", label: bargeBadge.label, tone: bargeBadge.tone },
                { type: "badge", label: state.controls.mirrored ? "Displays Mirrored" : "Extended Layout", tone: state.controls.mirrored ? "medium" : "accent" }
              ]
            },
            {
              type: "card",
              title: "PipeWire Audio Outputs",
              children: [
                {
                  type: "column",
                  spacing: 4,
                  children: AUDIO_SINKS.map(function (sink, idx) {
                    var isCurrent = idx === state.controls.activeSinkIndex;
                    return {
                      type: "list_row",
                      label: sink.label,
                      sublabel: sink.sink_name,
                      value: sink.volume,
                      badge: isCurrent ? "Active" : undefined,
                      tone: isCurrent ? "success" : "default"
                    };
                  })
                }
              ]
            },
            {
              type: "row",
              spacing: 6,
              children: sinkButtons
            },
            {
              type: "progress_bar",
              label: "Display Brightness (" + leftDisplay.split(" · ")[0] + ")",
              value: state.controls.brightness,
              value_text: state.controls.brightness + "% · Scale " + state.controls.scale,
              tone: "accent"
            },
            {
              type: "card",
              title: "Hyprland Display Layout",
              children: [
                {
                  type: "column",
                  spacing: 4,
                  children: [
                    {
                      type: "list_row",
                      label: leftDisplay,
                      sublabel: state.controls.mirrored ? "Mirrored source" : "Position: Left (0, 0)",
                      value: "3024x1964 @ " + state.controls.scale,
                      badge: "Primary",
                      tone: "accent"
                    },
                    {
                      type: "list_row",
                      label: rightDisplay,
                      sublabel: state.controls.mirrored ? "Mirroring primary" : "Position: Right (1512, 0)",
                      value: "5120x2880 @ 2.0x",
                      badge: state.controls.mirrored ? "Mirrored" : "Extended",
                      tone: state.controls.mirrored ? "medium" : "default"
                    }
                  ]
                }
              ]
            },
            { type: "divider" },
            {
              type: "row",
              spacing: 6,
              children: [
                { type: "button", action_id: "bright_40", label: "40%", style: state.controls.brightness === 40 ? "primary" : "secondary" },
                { type: "button", action_id: "bright_70", label: "70%", style: state.controls.brightness === 70 ? "primary" : "secondary" },
                { type: "button", action_id: "bright_100", label: "100%", style: state.controls.brightness === 100 ? "primary" : "secondary" },
                { type: "button", action_id: "toggle_scale", label: "Scale " + (state.controls.scale === "2.0x" ? "1.5x" : "2.0x"), style: "secondary" },
                { type: "button", action_id: "swap_sides", label: "Swap Sides", style: "secondary" },
                { type: "button", action_id: "mirror_toggle", label: state.controls.mirrored ? "Unmirror" : "Mirror", style: "ghost" }
              ]
            }
          ]
        }
      ],
      created_at_ms: nowMs,
      expires_at_ms: nowMs + 12000
    };
  }

  function buildApprovalSurface() {
    var nowMs = 1764449200000;
    var isBrowser = state.approval.scenario === "browser";
    var consumed = state.consumed.approval;

    var statusBanner = null;
    if (state.approval.resolution === "approved") {
      statusBanner = {
        type: "badge",
        label: "APPROVED · NONCE CONSUMED",
        tone: "success"
      };
    } else if (state.approval.resolution === "denied") {
      statusBanner = {
        type: "badge",
        label: "DENIED · NONCE CONSUMED",
        tone: "error"
      };
    }

    var detailRows = isBrowser
      ? [
          { type: "key_value", key: "Origin", value: "https://billing.example.org/orders/confirm" },
          { type: "key_value", key: "Action", value: "Click button #14 (\"Confirm & Pay $42.00\")" },
          { type: "key_value", key: "Why approval is required", value: "High-risk checkout / financial submit detected by screenshot safety verifier" },
          { type: "key_value", key: "Auth Gate", value: "SO_PEERCRED UID + 128-bit single-use nonce (90 s TTL)" }
        ]
      : [
          { type: "key_value", key: "Goal", value: "Refactor PipeWire sink matcher and add unit tests" },
          { type: "key_value", key: "Directory", value: "~/Work/orca (canonicalized against allowed_workdirs)" },
          { type: "key_value", key: "Harness & Sandbox", value: "agy · execute · kernel bwrap (keys & runtime masked)" },
          { type: "key_value", key: "Isolation", value: "Git worktree (review diff before apply)" }
        ];

    var children = [];
    if (statusBanner) {
      children.push({
        type: "row",
        spacing: 6,
        children: [statusBanner]
      });
    }

    children.push({
      type: "card",
      title: isBrowser ? "Pending Browser Action" : "Requested Sandboxed Edits",
      children: [
        {
          type: "column",
          spacing: 6,
          children: detailRows
        }
      ]
    });

    children.push({ type: "divider" });

    children.push({
      type: "text",
      text: consumed
        ? "Single-use nonce has been atomically consumed; replay attempts are rejected. Click \"Mint Fresh Nonce\" to simulate again."
        : "Press Enter to approve, 2 to inspect payload, or Esc to deny. Anti-accidental-approval arming gate active (500 ms).",
      tone: consumed ? "accent" : "muted",
      weight: "normal"
    });

    children.push({
      type: "row",
      spacing: 8,
      children: [
        {
          type: "button",
          action_id: isBrowser ? "approve_browser" : "approve_execute",
          label: isBrowser ? "Approve Action" : "Approve Execute",
          style: "primary",
          hotkey: "enter"
        },
        {
          type: "button",
          action_id: "inspect_payload",
          label: "Inspect",
          style: "secondary",
          hotkey: "2"
        },
        {
          type: "button",
          action_id: "deny",
          label: "Deny",
          style: "danger",
          hotkey: "escape"
        }
      ]
    });

    return {
      version: 1,
      surface_id: isBrowser ? "browser_approval_7f2a" : "approval_exec_4c91",
      placement: "overlay",
      category: "approval",
      nonce: state.nonces.approval,
      title: isBrowser ? "Approve Browser Action" : "Approve Background Edits",
      subtitle: isBrowser
        ? "Orca wants to execute a sensitive checkout action in your browser."
        : "Orca wants to run a write-enabled background task in an isolated worktree.",
      risk: "high",
      components: [
        {
          type: "column",
          spacing: 8,
          children: children
        }
      ],
      created_at_ms: nowMs,
      expires_at_ms: nowMs + 90000
    };
  }

  function getActiveSurface() {
    if (state.activeTab === "usage") return buildUsageSurface();
    if (state.activeTab === "triage") return buildTriageSurface();
    if (state.activeTab === "controls") return buildControlsSurface();
    return buildApprovalSurface();
  }

  // ---------------------------------------------------------------------------
  // Surface Introspection (component count, max depth, used primitive set)
  // ---------------------------------------------------------------------------
  function inspectSurface(surface) {
    var count = 0;
    var maxDepth = 0;
    var used = {};

    function walk(node, depth) {
      if (!node || typeof node !== "object") return;
      count += 1;
      if (depth > maxDepth) maxDepth = depth;
      if (typeof node.type === "string") {
        used[node.type] = true;
      }
      if (Array.isArray(node.children)) {
        for (var i = 0; i < node.children.length; i++) {
          walk(node.children[i], depth + 1);
        }
      }
    }

    if (Array.isArray(surface.components)) {
      for (var j = 0; j < surface.components.length; j++) {
        walk(surface.components[j], 1);
      }
    }

    return {
      count: count,
      maxDepth: maxDepth,
      used: used
    };
  }

  // ---------------------------------------------------------------------------
  // Safe Declarative A2UI v1.1 DOM Renderer (createElement + textContent only)
  // ---------------------------------------------------------------------------
  function badgeClassForTone(tone) {
    if (tone === "success" || tone === "low") return "badge badge-emerald";
    if (tone === "accent") return "badge badge-cyan";
    if (tone === "medium") return "badge badge-amber";
    if (tone === "error" || tone === "high") return "badge badge-rose";
    if (tone === "muted") return "badge badge-muted";
    return "badge";
  }

  function toneTextClass(tone) {
    if (tone === "success") return "tone-success";
    if (tone === "accent") return "tone-accent";
    if (tone === "medium") return "tone-medium";
    if (tone === "error") return "tone-error";
    if (tone === "muted") return "tone-muted";
    return "";
  }

  function renderA2UiNode(node, surface, isConsumed) {
    if (!node || typeof node !== "object") {
      return document.createDocumentFragment();
    }

    var el;
    var i;

    switch (node.type) {
      case "column": {
        el = document.createElement("div");
        el.className = "a2ui-column";
        if (Array.isArray(node.children)) {
          for (i = 0; i < node.children.length; i++) {
            el.appendChild(renderA2UiNode(node.children[i], surface, isConsumed));
          }
        }
        return el;
      }

      case "row": {
        el = document.createElement("div");
        var allMetricTiles =
          Array.isArray(node.children) &&
          node.children.length > 0 &&
          node.children.every(function (child) {
            return child && child.type === "metric_tile";
          });
        el.className = allMetricTiles ? "a2ui-row-metrics" : "a2ui-row";
        if (Array.isArray(node.children)) {
          for (i = 0; i < node.children.length; i++) {
            el.appendChild(renderA2UiNode(node.children[i], surface, isConsumed));
          }
        }
        return el;
      }

      case "card": {
        el = document.createElement("div");
        el.className = "a2ui-card";
        if (node.title) {
          var cardTitle = document.createElement("div");
          cardTitle.className = "a2ui-card-title";
          cardTitle.textContent = node.title;
          el.appendChild(cardTitle);
        }
        if (Array.isArray(node.children)) {
          for (i = 0; i < node.children.length; i++) {
            el.appendChild(renderA2UiNode(node.children[i], surface, isConsumed));
          }
        }
        return el;
      }

      case "metric_tile": {
        el = document.createElement("div");
        el.className = "a2ui-metric-tile";

        var mLabel = document.createElement("div");
        mLabel.className = "a2ui-metric-label";
        mLabel.textContent = node.label || "";
        el.appendChild(mLabel);

        var mVal = document.createElement("div");
        mVal.className = "a2ui-metric-value " + toneTextClass(node.tone);
        mVal.textContent = node.value || "";
        el.appendChild(mVal);

        if (node.sublabel) {
          var mSub = document.createElement("div");
          mSub.className = "a2ui-metric-sublabel";
          mSub.textContent = node.sublabel;
          el.appendChild(mSub);
        }
        return el;
      }

      case "progress_bar": {
        el = document.createElement("div");
        el.className = "a2ui-progress";

        var pHead = document.createElement("div");
        pHead.className = "a2ui-progress-head";

        var pLabel = document.createElement("span");
        pLabel.className = "a2ui-progress-label";
        pLabel.textContent = node.label || "";
        pHead.appendChild(pLabel);

        var pVal = document.createElement("span");
        pVal.className = "a2ui-progress-val";
        var clamped = Math.max(0, Math.min(100, Number(node.value) || 0));
        pVal.textContent = node.value_text || clamped + "%";
        pHead.appendChild(pVal);

        var track = document.createElement("div");
        track.className = "a2ui-progress-track";
        track.setAttribute("role", "progressbar");
        track.setAttribute("aria-valuenow", String(clamped));
        track.setAttribute("aria-valuemin", "0");
        track.setAttribute("aria-valuemax", "100");
        track.setAttribute("aria-label", node.label || "Progress");

        var fill = document.createElement("div");
        fill.className = "a2ui-progress-fill fill-" + (node.tone || "accent");
        fill.style.width = clamped + "%";
        track.appendChild(fill);

        el.appendChild(pHead);
        el.appendChild(track);
        return el;
      }

      case "list_row": {
        el = document.createElement("div");
        el.className = "a2ui-list-row";

        var left = document.createElement("div");
        left.className = "a2ui-list-left";

        var lLabel = document.createElement("span");
        lLabel.className = "a2ui-list-label";
        lLabel.textContent = node.label || "";
        left.appendChild(lLabel);

        if (node.sublabel) {
          var lSub = document.createElement("span");
          lSub.className = "a2ui-list-sublabel";
          lSub.textContent = node.sublabel;
          left.appendChild(lSub);
        }

        var right = document.createElement("div");
        right.className = "a2ui-list-right";

        if (node.value) {
          var lVal = document.createElement("span");
          lVal.className = "a2ui-list-value";
          lVal.textContent = node.value;
          right.appendChild(lVal);
        }

        if (node.badge) {
          var lBadge = document.createElement("span");
          lBadge.className = badgeClassForTone(node.tone || "default");
          lBadge.textContent = node.badge;
          right.appendChild(lBadge);
        }

        el.appendChild(left);
        el.appendChild(right);
        return el;
      }

      case "badge": {
        el = document.createElement("span");
        el.className = badgeClassForTone(node.tone || "default");
        el.textContent = node.label || "";
        return el;
      }

      case "key_value": {
        el = document.createElement("div");
        el.className = "a2ui-kv";

        var k = document.createElement("span");
        k.className = "a2ui-kv-key";
        k.textContent = node.key || "";

        var v = document.createElement("span");
        v.className = "a2ui-kv-val";
        v.textContent = node.value || "";

        el.appendChild(k);
        el.appendChild(v);
        return el;
      }

      case "code_block": {
        el = document.createElement("pre");
        el.className = "a2ui-code-block";
        var code = document.createElement("code");
        code.textContent = node.text || "";
        el.appendChild(code);
        return el;
      }

      case "text": {
        el = document.createElement("p");
        el.className = "a2ui-text " + toneTextClass(node.tone) + (node.weight === "bold" ? " is-bold" : "");
        el.textContent = node.text || "";
        return el;
      }

      case "divider": {
        el = document.createElement("hr");
        el.className = "a2ui-divider";
        return el;
      }

      case "button": {
        el = document.createElement("button");
        el.type = "button";
        var styleSuffix = node.style ? " a2ui-btn-" + node.style : "";
        el.className = "a2ui-btn" + styleSuffix;

        var labelSpan = document.createElement("span");
        labelSpan.textContent = node.label || "";
        el.appendChild(labelSpan);

        if (node.hotkey) {
          var hk = document.createElement("span");
          hk.className = "a2ui-btn-hotkey";
          hk.textContent = formatHotkeyLabel(node.hotkey);
          el.appendChild(hk);
        }

        var isInspectAction = node.action_id === "inspect_payload";
        if (isConsumed && !isInspectAction) {
          el.disabled = true;
        }

        el.addEventListener("click", function () {
          handleSurfaceAction(surface, node.action_id);
        });
        return el;
      }

      case "copy_button": {
        el = document.createElement("button");
        el.type = "button";
        var copyStyle = node.style ? " a2ui-btn-" + node.style : "";
        el.className = "a2ui-btn" + copyStyle;
        el.textContent = node.label || "Copy";
        el.addEventListener("click", function () {
          copyTextToClipboard(
            node.copy_text || "",
            el,
            "Client-side copy_button executed (wl-copy equivalent — zero daemon nonce roundtrip)."
          );
        });
        return el;
      }

      default:
        return document.createDocumentFragment();
    }
  }

  function formatHotkeyLabel(hotkey) {
    if (hotkey === "enter") return "Enter";
    if (hotkey === "escape") return "Esc";
    return String(hotkey).toUpperCase();
  }

  // ---------------------------------------------------------------------------
  // Action Handler simulating `orca-ctl ui-action <surface_id> <action_id> <nonce>`
  // ---------------------------------------------------------------------------
  function handleSurfaceAction(surface, actionId) {
    var tab = state.activeTab;

    if (tab === "usage") {
      if (actionId === "window_1" || actionId === "window_7" || actionId === "window_30") {
        var nextWindow = actionId.split("_")[1];
        var oldNonce = state.nonces.usage;
        state.usageWindow = nextWindow;
        state.nonces.usage = mintNonce();
        state.consumed.usage = false;
        setIpcLog(
          "orca-ctl ui-action " + surface.surface_id + " " + actionId + " " + oldNonce.slice(0, 12) + "... -> verified, switched to " + nextWindow + "D, minted fresh nonce."
        );
        renderGallery();
      }
      return;
    }

    if (tab === "triage") {
      if (actionId === "open_workdir") {
        var usedNonce = state.nonces.triage;
        state.triageWorkdirOpened = true;
        state.consumed.triage = true;
        setIpcLog(
          "orca-ctl ui-action " + surface.surface_id + " open_workdir " + usedNonce.slice(0, 12) + "... -> canonicalized ~/Work/orca inside allowed_workdirs; single-use nonce consumed."
        );
        renderGallery();
      }
      return;
    }

    if (tab === "controls") {
      var prevNonce = state.nonces.controls;
      var msg = "";

      if (actionId.indexOf("switch_") === 0) {
        var idx = parseInt(actionId.slice("switch_".length), 10);
        if (!isNaN(idx) && idx >= 0 && idx < AUDIO_SINKS.length) {
          state.controls.activeSinkIndex = idx;
          var chosen = AUDIO_SINKS[idx];
          msg = "PipeWire default sink -> " + chosen.label + (chosen.headset ? " (headset barge-in armed)." : " (built-in speaker: voice barge-in paused).");
        }
      } else if (actionId === "bright_40" || actionId === "bright_70" || actionId === "bright_100") {
        state.controls.brightness = parseInt(actionId.split("_")[1], 10);
        msg = "brightness_adjust -> " + state.controls.brightness + "% applied in < 20 ms ($0).";
      } else if (actionId === "toggle_scale") {
        state.controls.scale = state.controls.scale === "2.0x" ? "1.5x" : "2.0x";
        msg = "monitor_control -> display scale set to " + state.controls.scale + ".";
      } else if (actionId === "swap_sides") {
        state.controls.swapped = !state.controls.swapped;
        msg = "monitor_control -> swapped left/right monitor positions via Hyprland IPC.";
      } else if (actionId === "mirror_toggle") {
        state.controls.mirrored = !state.controls.mirrored;
        msg = "monitor_control -> " + (state.controls.mirrored ? "enabled display mirroring." : "restored extended display layout.");
      }

      state.nonces.controls = mintNonce();
      setIpcLog(
        "ui-action " + actionId + " (" + prevNonce.slice(0, 10) + "...) -> " + msg
      );
      renderGallery();
      return;
    }

    if (tab === "approval") {
      if (actionId === "inspect_payload") {
        state.jsonVisible = true;
        setIpcLog("Hotkey [2] Inspect -> opened declarative A2UI v1.1 payload without consuming the single-use nonce.");
        renderGallery();
        return;
      }

      if (state.consumed.approval) {
        setIpcLog("REJECTED: A2UI nonce already consumed (replay protection active). Click Mint Fresh Nonce to test again.");
        return;
      }

      var consumedNonce = state.nonces.approval;
      state.consumed.approval = true;
      if (actionId === "deny") {
        state.approval.resolution = "denied";
        setIpcLog(
          "orca-ctl ui-action " + surface.surface_id + " deny " + consumedNonce.slice(0, 12) + "... -> DENIED, exclusive focus released, nonce atomically consumed."
        );
      } else {
        state.approval.resolution = "approved";
        setIpcLog(
          "orca-ctl ui-action " + surface.surface_id + " " + actionId + " " + consumedNonce.slice(0, 12) + "... -> APPROVED (constant-time match), nonce atomically consumed."
        );
      }
      renderGallery();
    }
  }

  // ---------------------------------------------------------------------------
  // Safe JSON Syntax Highlighter (DOM-only text nodes and spans)
  // ---------------------------------------------------------------------------
  var JSON_TOKEN_RE = /("(?:\\u[a-fA-F0-9]{4}|\\[^u]|[^\\"])*"(?:\s*:)?|\b(?:true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|[{}[\],:])/g;

  function renderHighlightedJson(codeEl, obj) {
    var formatted = JSON.stringify(obj, null, 2);
    var frag = document.createDocumentFragment();
    var lastIndex = 0;
    JSON_TOKEN_RE.lastIndex = 0;
    var match;

    while ((match = JSON_TOKEN_RE.exec(formatted)) !== null) {
      if (match.index > lastIndex) {
        frag.appendChild(document.createTextNode(formatted.slice(lastIndex, match.index)));
      }
      var token = match[0];
      var span = document.createElement("span");
      if (token[0] === "\"") {
        if (token[token.length - 1] === ":") {
          span.className = "json-key";
        } else {
          span.className = "json-string";
        }
      } else if (token === "true" || token === "false" || token === "null") {
        span.className = "json-bool";
      } else if (/^-?\d/.test(token)) {
        span.className = "json-number";
      } else {
        span.className = "json-punct";
      }
      span.textContent = token;
      frag.appendChild(span);
      lastIndex = JSON_TOKEN_RE.lastIndex;
    }

    if (lastIndex < formatted.length) {
      frag.appendChild(document.createTextNode(formatted.slice(lastIndex)));
    }
    codeEl.replaceChildren(frag);
  }

  // ---------------------------------------------------------------------------
  // DOM Rendering & Sync
  // ---------------------------------------------------------------------------
  var els = {};

  function setIpcLog(message) {
    if (els.ipcLogText) {
      els.ipcLogText.textContent = message;
    }
  }

  function renderGallery() {
    var surface = getActiveSurface();
    var stats = inspectSurface(surface);
    var isOverlay = surface.placement === "overlay";
    var isConsumed = Boolean(state.consumed[state.activeTab]);

    // Update tab aria state
    var tabs = document.querySelectorAll("[data-surface-tab]");
    for (var i = 0; i < tabs.length; i++) {
      var btn = tabs[i];
      var active = btn.getAttribute("data-surface-tab") === state.activeTab;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
      btn.setAttribute("tabindex", active ? "0" : "-1");
      if (active && els.stagePanel) {
        els.stagePanel.setAttribute("aria-labelledby", btn.id);
      }
    }

    // Highlight active primitives in the 13-primitive strip
    var chips = document.querySelectorAll("[data-prim]");
    for (var j = 0; j < chips.length; j++) {
      var primName = chips[j].getAttribute("data-prim");
      chips[j].classList.toggle("is-used", Boolean(stats.used[primName]));
    }

    // Frame mode & metadata
    els.desktopStage.classList.toggle("is-overlay-mode", isOverlay);
    els.omarchyFrame.classList.toggle("is-overlay", isOverlay);
    els.omarchyFrame.classList.toggle("is-consumed", isConsumed);
    els.approvalModeBar.hidden = !isOverlay;

    if (isOverlay) {
      var scenarioButtons = els.approvalModeBar.querySelectorAll("[data-approval-scenario]");
      for (var s = 0; s < scenarioButtons.length; s++) {
        var sBtn = scenarioButtons[s];
        sBtn.classList.toggle(
          "is-active",
          sBtn.getAttribute("data-approval-scenario") === state.approval.scenario
        );
      }
    }

    els.metaFrameLabel.textContent = isOverlay ? "ApprovalOverlay · WlrLayer.Overlay" : "GlanceCard · Drawer";
    els.metaCategoryLabel.textContent = "category: " + surface.category;
    els.metaBudgetLabel.textContent = stats.count + " / 64 components · depth " + stats.maxDepth + " / 6";

    var categoryShort = {
      usage_metrics: "USAGE",
      info_card: "INSPECT",
      quick_control: "CONTROL",
      approval: "POLKIT GATE"
    };
    els.frameCategoryBadge.textContent = categoryShort[surface.category] || surface.category.toUpperCase();
    els.frameTitle.textContent = surface.title;
    els.frameSubtitle.textContent = surface.subtitle || "";

    if (surface.risk === "high") {
      els.frameRiskPill.hidden = false;
      els.frameRiskPill.textContent = "HIGH RISK";
    } else {
      els.frameRiskPill.hidden = true;
    }

    els.frameFocusPill.textContent = isOverlay
      ? "WlrKeyboardFocus.Exclusive"
      : "WlrKeyboardFocus.None";

    // Render declarative A2UI v1.1 component tree
    var mountFrag = document.createDocumentFragment();
    for (var c = 0; c < surface.components.length; c++) {
      mountFrag.appendChild(renderA2UiNode(surface.components[c], surface, isConsumed));
    }
    els.surfaceMount.replaceChildren(mountFrag);

    // Nonce & auth status footer
    els.frameNonceValue.textContent = surface.nonce;
    if (isConsumed) {
      els.frameNonceState.className = "nonce-state badge badge-rose";
      els.frameNonceState.textContent = "CONSUMED · REPLAY BLOCKED";
    } else {
      els.frameNonceState.className = "nonce-state badge badge-emerald";
      els.frameNonceState.textContent = "ARMED · SO_PEERCRED";
    }

    // JSON payload inspector
    els.jsonDrawer.hidden = !state.jsonVisible;
    els.btnToggleJson.setAttribute("aria-expanded", state.jsonVisible ? "true" : "false");
    els.btnToggleJson.textContent = state.jsonVisible ? "Hide JSON Payload" : "Inspect A2UI v1.1 JSON";
    if (state.jsonVisible) {
      renderHighlightedJson(els.jsonCode, surface);
    }
  }

  // ---------------------------------------------------------------------------
  // Interactive Hero OverlayPill Demo Cycler
  // ---------------------------------------------------------------------------
  var HERO_PILL_STATES = [
    {
      orbClass: "pill-orb pill-orb-local",
      text: "\u201cfocus mode\u201d \u2192 DND on, brightness 70%",
      badgeText: "T0 LOCAL",
      badgeClass: "badge badge-emerald",
      latency: "14 ms \u00b7 $0.00"
    },
    {
      orbClass: "pill-orb pill-orb-cloud",
      text: "\u201ccheck git status in orca\u201d \u2192 GlanceCard published",
      badgeText: "FLASH \u00b7 READONLY",
      badgeClass: "badge badge-cyan",
      latency: "418 ms \u00b7 50 tools"
    },
    {
      orbClass: "pill-orb pill-orb-listen",
      text: "\u201crefactor audio sink matcher\u201d \u2192 ApprovalOverlay armed",
      badgeText: "BWRAP WORKTREE",
      badgeClass: "badge badge-amber",
      latency: "128-bit nonce"
    }
  ];
  var heroPillIndex = 0;

  function initHeroPillDemo() {
    var pill = document.getElementById("hero-pill-demo");
    if (!pill) return;
    var orb = document.getElementById("hero-pill-orb");
    var text = document.getElementById("hero-pill-text");
    var tier = document.getElementById("hero-pill-tier");
    var latency = document.getElementById("hero-pill-latency");

    pill.addEventListener("click", function () {
      heroPillIndex = (heroPillIndex + 1) % HERO_PILL_STATES.length;
      var item = HERO_PILL_STATES[heroPillIndex];
      orb.className = item.orbClass;
      text.textContent = item.text;
      tier.textContent = item.badgeText;
      tier.className = item.badgeClass;
      latency.textContent = item.latency;
    });
  }

  // ---------------------------------------------------------------------------
  // Initialization
  // ---------------------------------------------------------------------------
  function init() {
    els.desktopStage = document.getElementById("a2ui-desktop-stage");
    els.omarchyFrame = document.getElementById("a2ui-omarchy-frame");
    els.stagePanel = document.getElementById("a2ui-stage-panel");
    els.approvalModeBar = document.getElementById("approval-mode-bar");
    els.metaFrameLabel = document.getElementById("meta-frame-label");
    els.metaCategoryLabel = document.getElementById("meta-category-label");
    els.metaBudgetLabel = document.getElementById("meta-budget-label");
    els.frameCategoryBadge = document.getElementById("frame-category-badge");
    els.frameTitle = document.getElementById("frame-title");
    els.frameSubtitle = document.getElementById("frame-subtitle");
    els.frameRiskPill = document.getElementById("frame-risk-pill");
    els.frameFocusPill = document.getElementById("frame-focus-pill");
    els.surfaceMount = document.getElementById("a2ui-surface-mount");
    els.frameNonceValue = document.getElementById("frame-nonce-value");
    els.frameNonceState = document.getElementById("frame-nonce-state");
    els.ipcLogText = document.getElementById("a2ui-ipc-log-text");
    els.jsonDrawer = document.getElementById("a2ui-json-drawer");
    els.jsonCode = document.getElementById("a2ui-json-code");
    els.btnToggleJson = document.getElementById("btn-toggle-json");
    els.btnRemintNonce = document.getElementById("btn-remint-nonce");
    els.btnCopyJson = document.getElementById("btn-copy-json");

    // Mobile nav toggle
    var navToggle = document.getElementById("nav-toggle");
    var primaryNav = document.getElementById("primary-nav");
    if (navToggle && primaryNav) {
      navToggle.addEventListener("click", function () {
        var open = primaryNav.classList.toggle("is-open");
        navToggle.setAttribute("aria-expanded", open ? "true" : "false");
      });
      primaryNav.addEventListener("click", function (ev) {
        if (ev.target && ev.target.tagName === "A") {
          primaryNav.classList.remove("is-open");
          navToggle.setAttribute("aria-expanded", "false");
        }
      });
    }

    // Tab switching + accessible ArrowLeft/ArrowRight/Home/End keyboard navigation
    var tabButtons = Array.prototype.slice.call(document.querySelectorAll("[data-surface-tab]"));
    tabButtons.forEach(function (btn, index) {
      btn.addEventListener("click", function () {
        state.activeTab = btn.getAttribute("data-surface-tab");
        setIpcLog("Switched surface preview to " + btn.querySelector(".tab-title").textContent + ".");
        renderGallery();
      });

      btn.addEventListener("keydown", function (ev) {
        var targetIndex = null;
        if (ev.key === "ArrowRight") targetIndex = (index + 1) % tabButtons.length;
        else if (ev.key === "ArrowLeft") targetIndex = (index - 1 + tabButtons.length) % tabButtons.length;
        else if (ev.key === "Home") targetIndex = 0;
        else if (ev.key === "End") targetIndex = tabButtons.length - 1;

        if (targetIndex !== null) {
          ev.preventDefault();
          var nextBtn = tabButtons[targetIndex];
          state.activeTab = nextBtn.getAttribute("data-surface-tab");
          renderGallery();
          nextBtn.focus();
        }
      });
    });

    // Approval scenario switcher
    if (els.approvalModeBar) {
      var scenarioBtns = els.approvalModeBar.querySelectorAll("[data-approval-scenario]");
      for (var i = 0; i < scenarioBtns.length; i++) {
        scenarioBtns[i].addEventListener("click", function (ev) {
          var nextScenario = ev.currentTarget.getAttribute("data-approval-scenario");
          state.approval.scenario = nextScenario;
          state.approval.resolution = null;
          state.consumed.approval = false;
          state.nonces.approval = mintNonce();
          setIpcLog("Minted fresh 128-bit ApprovalOverlay for " + nextScenario + " gate.");
          renderGallery();
        });
      }
    }

    // Scoped keyboard shortcuts when ApprovalOverlay tab is active and focus is inside the gallery
    if (els.stagePanel) {
      els.stagePanel.addEventListener("keydown", function (ev) {
        if (state.activeTab !== "approval") return;
        if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
        var tag = ev.target ? ev.target.tagName : "";
        if (tag === "BUTTON" && ev.key === "Enter") return;

        var surface = getActiveSurface();
        if (ev.key === "2") {
          ev.preventDefault();
          handleSurfaceAction(surface, "inspect_payload");
        } else if (ev.key === "Escape") {
          ev.preventDefault();
          handleSurfaceAction(surface, "deny");
        } else if (ev.key === "Enter") {
          ev.preventDefault();
          var approveId = state.approval.scenario === "browser" ? "approve_browser" : "approve_execute";
          handleSurfaceAction(surface, approveId);
        }
      });
    }

    // Toggle JSON inspector
    if (els.btnToggleJson) {
      els.btnToggleJson.addEventListener("click", function () {
        state.jsonVisible = !state.jsonVisible;
        renderGallery();
      });
    }

    // Copy live JSON payload
    if (els.btnCopyJson) {
      els.btnCopyJson.addEventListener("click", function () {
        var jsonText = JSON.stringify(getActiveSurface(), null, 2);
        copyTextToClipboard(jsonText, els.btnCopyJson, "Copied live A2UI v1.1 JSON payload to clipboard.");
      });
    }

    // Mint fresh 128-bit nonce for the active surface
    if (els.btnRemintNonce) {
      els.btnRemintNonce.addEventListener("click", function () {
        var tab = state.activeTab;
        state.nonces[tab] = mintNonce();
        state.consumed[tab] = false;
        if (tab === "triage") state.triageWorkdirOpened = false;
        if (tab === "approval") state.approval.resolution = null;
        setIpcLog("Minted fresh 128-bit single-use nonce: " + state.nonces[tab]);
        renderGallery();
      });
    }

    // Quickstart copy buttons
    var copyTriggers = document.querySelectorAll(".copy-trigger");
    for (var k = 0; k < copyTriggers.length; k++) {
      copyTriggers[k].addEventListener("click", function (ev) {
        var btn = ev.currentTarget;
        var targetId = btn.getAttribute("data-copy-target");
        var codeEl = targetId ? document.getElementById(targetId) : null;
        if (codeEl) {
          copyTextToClipboard(codeEl.textContent || "", btn, null);
        }
      });
    }

    initHeroPillDemo();
    renderGallery();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
