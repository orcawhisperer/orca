// Orca site: the hero demo, the Omarchy theme picker, the drawer tabs and the copy buttons.
// No dependencies and no network requests.
(function () {
  'use strict';

  var reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  var byId = function (id) { return document.getElementById(id); };
  var all = function (selector) { return Array.prototype.slice.call(document.querySelectorAll(selector)); };

  // A polite live region, so screen readers hear "Copied".
  var live = document.createElement('p');
  live.setAttribute('aria-live', 'polite');
  live.style.cssText = 'position:absolute;width:1px;height:1px;margin:-1px;padding:0;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap;border:0;';
  document.body.appendChild(live);

  /* Omarchy themes, with colours from each theme's colors.toml. */
  var THEMES = {
    'tokyo-night': { bg: '#1a1b26', surface: '#24283b', muted: '#414868', fg: '#a9b1d6', bright: '#c0caf5', accent: '#7aa2f7' },
    'catppuccin': { bg: '#1e1e2e', surface: '#313244', muted: '#585b70', fg: '#cdd6f4', bright: '#cdd6f4', accent: '#89b4fa' },
    'gruvbox': { bg: '#282828', surface: '#3c3836', muted: '#665c54', fg: '#d4be98', bright: '#d4be98', accent: '#7daea3' },
    'everforest': { bg: '#2d353b', surface: '#343f44', muted: '#475258', fg: '#d3c6aa', bright: '#d3c6aa', accent: '#7fbbb3' },
    'nord': { bg: '#2e3440', surface: '#3b4252', muted: '#4c566a', fg: '#d8dee9', bright: '#d8dee9', accent: '#81a1c1' },
    'matte-black': { bg: '#121212', surface: '#1e1e1e', muted: '#333333', fg: '#bebebe', bright: '#bebebe', accent: '#e68e0d' },
    'rose-pine': { bg: '#faf4ed', surface: '#f2e9e1', muted: '#cecacd', fg: '#575279', bright: '#575279', accent: '#56949f', light: true }
  };
  var chips = all('.theme-chip');

  function applyTheme(id) {
    var t = THEMES[id];
    if (!t) return;
    var s = document.documentElement.style;
    s.setProperty('--t-bg', t.bg);
    s.setProperty('--t-surface', t.surface);
    s.setProperty('--t-muted', t.muted);
    s.setProperty('--t-fg', t.fg);
    s.setProperty('--t-bright', t.bright);
    s.setProperty('--t-accent', t.accent);
    // On a light theme the accent is too pale for button text, so primary buttons use the text colour.
    s.setProperty('--t-primary', t.light ? t.fg : t.accent);
    s.setProperty('--t-on-primary', t.bg);
    chips.forEach(function (chip) {
      chip.setAttribute('aria-pressed', chip.dataset.theme === id ? 'true' : 'false');
    });
  }
  chips.forEach(function (chip) {
    chip.addEventListener('click', function () { applyTheme(chip.dataset.theme); });
  });

  /* Drawer tabs, with arrow-key navigation. */
  var tabs = all('[role="tab"]');
  function selectTab(tab, focus) {
    tabs.forEach(function (t) {
      var on = t === tab;
      t.setAttribute('aria-selected', on ? 'true' : 'false');
      t.tabIndex = on ? 0 : -1;
      var panel = byId(t.getAttribute('aria-controls'));
      if (panel) panel.hidden = !on;
    });
    if (focus) tab.focus();
  }
  tabs.forEach(function (tab, i) {
    tab.addEventListener('click', function () { selectTab(tab, false); });
    tab.addEventListener('keydown', function (e) {
      var next = null;
      if (e.key === 'ArrowRight') next = tabs[(i + 1) % tabs.length];
      else if (e.key === 'ArrowLeft') next = tabs[(i - 1 + tabs.length) % tabs.length];
      else if (e.key === 'Home') next = tabs[0];
      else if (e.key === 'End') next = tabs[tabs.length - 1];
      if (next) {
        e.preventDefault();
        selectTab(next, true);
      }
    });
  });
  if (tabs.length) selectTab(tabs[0], false);

  /* Copy buttons. */
  function fallbackCopy(text) {
    var area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.cssText = 'position:fixed;top:0;left:0;opacity:0;';
    document.body.appendChild(area);
    area.select();
    var ok = false;
    try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
    document.body.removeChild(area);
    return ok;
  }
  all('.copy').forEach(function (button) {
    var timeout = null;
    function copied() {
      button.textContent = 'Copied';
      live.textContent = 'Copied to the clipboard';
      clearTimeout(timeout);
      timeout = setTimeout(function () { button.textContent = 'Copy'; live.textContent = ''; }, 1600);
    }
    button.addEventListener('click', function () {
      var source = byId(button.dataset.copy);
      if (!source) return;
      var text = source.textContent;
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(copied, function () { if (fallbackCopy(text)) copied(); });
      } else if (fallbackCopy(text)) {
        copied();
      }
    });
  });

  /* The hero demo: "Put Brave on my other monitor", as Orca's pill shows it. */
  var playButton = byId('play');
  if (!playButton) return;
  var pill = byId('pill');
  var pillState = byId('pill-state');
  var pillLine = byId('pill-line');
  var pillTool = byId('pill-tool');
  var pillCloud = byId('pill-cloud');
  var bars = all('#pill-bars span');
  var orbs = all('.orb');
  var brave = byId('brave-window');
  var laptop = byId('tiles-laptop');
  var second = byId('tiles-second');
  var playText = byId('play-text');
  var iconPlay = playButton.querySelector('.icon-play');
  var iconPause = playButton.querySelector('.icon-pause');

  var END = 86;          // ticks of 100 ms
  var MOVE_AT = 44;      // when the window lands on the second monitor
  var tick = -1;
  var timer = null;
  var LABELS = { listening: 'Listening…', transcribing: 'Transcribing…', thinking: 'Thinking…', tool: 'Running tool…', speaking: 'Speaking', done: 'Done' };
  var STILL_BARS = [8, 14, 10, 16, 7];

  // Split each transcript line into words that light up as they are "spoken".
  var lines = all('.transcript .words').map(function (el) {
    var from = parseFloat(el.dataset.from);
    var step = parseFloat(el.dataset.step);
    var words = el.textContent.trim().split(/\s+/);
    el.textContent = '';
    return words.map(function (word, k) {
      var span = document.createElement('span');
      span.className = 'word';
      span.textContent = word;
      el.appendChild(span);
      if (k < words.length - 1) el.appendChild(document.createTextNode(' '));
      return { el: span, at: from + k * step };
    });
  });

  function phaseOf(t) {
    if (t < 0) return 'idle';
    if (t < 24) return 'listening';
    if (t < 30) return 'transcribing';
    if (t < 38) return 'thinking';
    if (t < 50) return 'tool';
    if (t < 74) return 'speaking';
    if (t < END) return 'done';
    return 'finished';
  }

  function render() {
    var phase = phaseOf(tick);
    var showing = phase !== 'idle' && phase !== 'finished';
    pill.hidden = !showing;
    if (showing) {
      pillState.textContent = LABELS[phase];
      if (phase === 'listening') pillLine.textContent = 'Release to send · Esc to cancel';
      else if (phase === 'speaking' || phase === 'done') pillLine.textContent = 'Done. Brave is on your other monitor.';
      else pillLine.textContent = 'Put Brave on my other monitor.';
      pillTool.hidden = phase !== 'tool';
      pillCloud.hidden = !(phase === 'tool' || phase === 'speaking' || phase === 'done');
      var talking = phase === 'listening' || phase === 'speaking';
      bars.forEach(function (bar, i) {
        var h = 4;
        if (talking) h = reduceMotion.matches ? STILL_BARS[i] : Math.round(4 + Math.abs(Math.sin(tick * 0.9 + i * 1.3)) * 13);
        bar.style.height = h + 'px';
      });
    }
    orbs.forEach(function (orb) { orb.classList.toggle('orb--live', showing); });
    var target = tick >= MOVE_AT ? second : laptop;
    if (brave.parentNode !== target) target.appendChild(brave);
    lines.forEach(function (words) {
      words.forEach(function (w) { w.el.classList.toggle('lit', tick >= w.at); });
    });
    var playing = timer !== null;
    // SVG elements have no .hidden property, so set the attribute itself.
    iconPlay.toggleAttribute('hidden', playing);
    iconPause.toggleAttribute('hidden', !playing);
    if (playing) playText.textContent = 'Pause';
    else if (phase === 'finished') playText.textContent = 'Play again';
    else if (tick > 0) playText.textContent = 'Resume';
    else playText.textContent = 'Play the demo';
  }

  function stop() {
    clearInterval(timer);
    timer = null;
  }

  playButton.addEventListener('click', function () {
    if (timer !== null) {
      stop();
      render();
      return;
    }
    if (tick < 0 || tick >= END) tick = 0;
    timer = setInterval(function () {
      tick += 1;
      if (tick >= END) {
        tick = END;
        stop();
      }
      render();
    }, 100);
    render();
  });

  render();
})();
