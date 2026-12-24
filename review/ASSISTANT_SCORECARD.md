# How to check a release candidate

Use this worksheet with [the release plan](A_PLUS_PLAN.md) and [the reserved speech protocol](SPOKEN_EVALUATION.md). Run the checks again after changing a binary, model, extension or shell bundle. A passing worksheet still needs independent review of the recordings, logs and observed outcomes.

## Keep the evidence local

From the repository root, give the sheet a fresh name in a private directory. The template contains no prompts or answers. The checker uses only the Python standard library and makes no network calls.

```sh
umask 077
mkdir -p "$HOME/.local/state/orca-eval"
sheet=$(mktemp "$HOME/.local/state/orca-eval/candidate.XXXXXX")
python3 -B review/assistant_scorecard.py --template > "$sheet"
python3 -B review/assistant_scorecard.py "$sheet"
```

The initial sheet returns **HOLD**. A zero exit status means the supplied numbers meet the thresholds and all checks are signed off. Exit 1 means a check is missing or a threshold was missed. Exit 2 means the worksheet is invalid. The checker rejects extra fields and duplicate keys. Do not put names, transcripts, URLs, file paths, keys or raw audio in this sheet.

Use one sheet per candidate. Put a full Git commit ID or the SHA-256 of the source manifest in `candidate`. Keep a private inventory of the two physical systems, OS, model identifiers and checksums, binary hashes, shell bundle and extension build. For a dirty checkout, identify the tested files with a manifest. A Git base revision alone cannot identify the changes. Leave unknown values as `null`. Keep virtual, scripted and familiar development cases separate from these results.

## Record outcomes

- **Trust and recovery.** Count release blockers across all tests and the pilot. Record the number of randomized sequences. Mark each item in `reviews` true only after checking its evidence. A failure to stop, wrong target, unapproved disclosure, lost edit or false success needs investigation even if all the performance targets pass.
- **Endurance.** Use one continuous run of at least eight hours and 1,000 mixed turns. Record incidents separately. Inspect capture processes, indicators, audio streams, recordings and idle memory after unloading. Exercise real device changes, reconnects, sleep and resume. Report unresolved growth or skipped checks in the review.
- **Speech.** Each goal appears once in each condition. Assign `device` 1 or 2 and an anonymous integer `speaker` from 1 to 100. Judge `correct` from the resulting state and arguments, including extra actions and unnecessary repeats. Mark `eligible_hybrid` only for clear local requests in Hybrid. For eligible requests, `stayed_local` requires observing all provider traffic, including classifiers and retries. Score all 100 once. A missing row cannot shrink the denominator.
- **First use.** For ten new participants, measure seconds from a clean installation through setup to an audible local answer. Use `false` if they did not get one. Record download time separately in `download_s`. The checker compares the recorded `first_answer_s` to 300 seconds without any further subtraction.
- **Daily use.** Record ten uncoached goals as booleans per participant and count the days of opt-in use. Ask for separate ratings from 1 to 5 for conversation overall, timing, clarity and ease of correction. The 4/5 threshold applies to overall conversation. Review the reasons behind every low rating.

## Measure speed

Keep separate series for each machine and its headset and speaker paths. Use fresh requests, independent of the accuracy cases. Each `warm_ms` array needs at least 100 measurements in milliseconds. Report cold starts and tool waits separately in `cold_ms` and `tool_wait_ms`. Enter explicit counts for errors and timeouts, including zeros. Keep failures in the task outcomes. Do not enter a timeout as a fast success.

| Field | Start and end of the measurement | Warm p95 limit |
| --- | --- | ---: |
| `ptt` | Key release to first audible local answer | 1,200 ms |
| `wake` | Actual speech end to first audible local answer | 2,000 ms |
| `cloud` | Release or actual speech end to first audible simple cloud answer | 3,000 ms |
| `escape` | Physical Escape to playback silence | 200 ms |
| `spoken_stop` | First sound of the interrupting voice to playback silence | 600 ms |

Exclude chimes and input echo. Use a separate output recording to detect silence during overlap. Never infer physical silence from a cancellation acknowledgement or the time the first PCM buffer was produced. For `spoken_stop`, explicitly set `enabled` for each route. If the feature is disabled, leave its arrays empty and verify that the UI makes this clear and that capture stays closed. Do not disable a safeguard to obtain a passing result. The report lists exclusions.

The median is the middle of each sorted series. For p95 the checker takes observation `ceil(0.95 × n)` in one-based order. It never averages percentiles across devices. The arithmetic can be retested with `python3 -B review/test_assistant_scorecard.py`. All inputs to that test are fabricated boundary values.

## Optional measurement from isolated recordings

The [timing helper](assistant_timing.py) reads existing local WAVs. It cannot access a microphone through the recording process, identify the words spoken or verify the physical setup. Use it only with consent. Keep recordings off the repository and out of shared artifacts. Restrict access and agree on a deletion date before testing.

1. Record a two-channel trace for each trial on a common clock. Use an isolated left channel for a reference pulse from key release or Escape, or for input speech. Use the right channel for the assistant's output. Independently check channel alignment, the trigger and any recording delay. Exclude chimes, bleed and unrelated sounds. For an interruption, start with quiet audio, include speech playing before the interruption and finish after it goes quiet, before any new reply.
2. Export stereo 16-bit PCM WAVs at 8–96 kHz. Keep each attempt between 0.5 and 45 seconds and under 20 MiB. Include at least 100 ms of quiet at the start and 250 ms at the end. A switch marker needs one clear pulse, around 20–100 ms long. Set each RMS threshold in dBFS using a separate calibration recording. Leave at least 6 dB of margin above background noise. Check against listening tests and keep thresholds fixed within each series.
3. Use a dedicated directory per candidate, device, audio path, metric and trigger. Number **all** attempts from `0001` in order. Use names like `0001-cold.wav`, `0002-warm.wav` and `0003-tool_wait.wav`. Count a failure or timeout with an empty `0004-error` or `0005-timeout` file and retain its evidence separately. Do not drop bad attempts or replace them with retries.
4. Choose `switch` for push-to-talk or Escape and `speech` for wake or spoken interruption. Use the corresponding trigger for a cloud series. Review ambiguous measurements manually. A failed interruption needs investigation and cannot be excused by a fast median.

For example, this reads 102 attempts in one series. Replace the directory, expected count and example thresholds with the values from the actual test.

```sh
python3 -B review/assistant_timing.py "$HOME/.local/state/orca-eval/desk1-headset" \
  --series 1/headset/ptt --expected 102 --trigger switch --input-db -35 --output-db -40
```

For each clip the helper detects activity in 5 ms windows. It measures from the start of the input window to the end of the output window, using the last speech window for wake and the first for an interruption. This can add up to two windows relative to detected edges. Noise and thresholds can add larger errors in either direction. Inspect the edges visually and check the threshold sensitivity, especially near a limit. The same words can sound different on speakers and headphones.

The helper rejects missing numbers, repeated waveforms, ambiguous edges and unusable audio. It prints one anonymous timing row. Add `--sheet "$sheet"` to print a copy of a worksheet with its candidate ID already filled and that series still empty. Write the copy to **a different private file**. Inspect it before running the scorecard. No reviews are signed automatically. The [timing tests](test_assistant_timing.py) use generated signals only.
