-- Orca Hyprland keybindings snippet for Omarchy 4.5+
-- Append to ~/.config/hypr/bindings.lua, then validate with:
--   hyprctl reload && hyprctl configerrors
--
-- Voice controls:
--   - Hold SUPER + ALT + SPACE       -> Push-to-Talk (hold to talk, release to send)
--     Replaces Omarchy's default SUPER + ALT + SPACE ("Apps" dock).
--     Leaves Right Command (Super_R) 100% free for Super+Enter, Super+C, Super+F, etc.,
--     Super+Space untouched for Omarchy menu, Ctrl+Space untouched for Herdr/tmux,
--     and Ctrl+Alt+Space / Alt+Space / RightAlt untouched for Superwhisper.
--     Taps shorter than audio.min_ptt_duration_ms (120ms) are silently discarded.
--   - Press SUPER + SHIFT + ALT + SPACE -> Toggle Listen (press to start / press again to send)
--   - Press Escape                   -> Cancel mid-listening OR mid-speaking
--     Bound ONLY inside the dynamic `orca_active` submap managed by `orcad`,
--     so Escape stays 100% untouched in Vim/apps/Superwhisper when Orca is idle.
--   - SUPER + SHIFT + ALT + O        -> Toggle local "Hey Orca" wake-word listener

local orca_ptt_held = false

local function orca_ptt_press()
  if not orca_ptt_held then
    orca_ptt_held = true
    hl.exec_cmd("orca-ctl ptt-start")
  end
end

local function orca_ptt_release()
  if orca_ptt_held then
    orca_ptt_held = false
    hl.exec_cmd("orca-ctl ptt-stop")
  end
end

local function orca_cancel_active()
  orca_ptt_held = false
  hl.dispatch(hl.dsp.submap("reset"))
  hl.exec_cmd("orca-ctl cancel")
end

o.bind_commands[orca_ptt_press] = "orca-ctl ptt-start"
o.bind_commands[orca_ptt_release] = "orca-ctl ptt-stop"
o.bind_commands[orca_cancel_active] = "orca-ctl cancel"

local function orca_ptt_release_opts()
  return {
    release = true,
    transparent = true,
    ignore_mods = true,
    non_consuming = true,
  }
end

-- Global Push-to-Talk hold/release on SUPER + ALT + SPACE (replaces Omarchy's Apps dock).
-- Consuming press avoids typing stray spaces; release uses ignore_mods + transparent so
-- lifting Space stops PTT regardless of modifier release order without affecting normal typing.
hl.unbind("SUPER + ALT + SPACE")
o.bind("SUPER + ALT + SPACE", "Orca push-to-talk (hold)", orca_ptt_press)
o.bind("SUPER + ALT + SPACE", "Orca push-to-talk (release)", orca_ptt_release, orca_ptt_release_opts())

-- Global Toggle Listen (untaken chord; leaves Super+Space, Ctrl+Space, Ctrl+Alt+Space free).
o.bind("SUPER + SHIFT + ALT + SPACE", "Orca toggle listen", "orca-ctl ptt-toggle")

-- Optional local wake-word toggle
o.bind("SUPER + SHIFT + ALT + O", "Toggle Orca wake word", "orca-ctl wake toggle")

-- Dynamic submap activated ONLY while Orca is listening or speaking.
-- Global binds do not fire while inside a submap, so Escape cancel, toggle-stop,
-- and push-to-talk barge-in/release MUST all be bound here so the user can never
-- get trapped in `orca_active`.
hl.define_submap("orca_active", function()
  o.bind("Escape", "Cancel Orca", orca_cancel_active, { ignore_mods = true })
  o.bind("SUPER + SHIFT + ALT + SPACE", "Orca toggle listen (stop)", "orca-ctl ptt-toggle")
  o.bind("SUPER + ALT + SPACE", "Orca push-to-talk (barge-in)", orca_ptt_press)
  o.bind("SUPER + ALT + SPACE", "Orca push-to-talk (release)", orca_ptt_release, orca_ptt_release_opts())
end)
