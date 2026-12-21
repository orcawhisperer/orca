# Reserved spoken evaluation

The [development matrix](../tests/everyday_speech.rs) runs 300 text cases including 100 additional paraphrases and boundary cases. Keep the next 100 recordings separate. This document defines goals and scoring in advance. No speaker recordings have been collected.

## How to run

Use a disposable profile with a known timezone, clock, output device and three harmless text files listed in a known order. Record only with permission. Use synthetic file names and local fixtures for effects. Avoid real messages, accounts and submissions. Give the person a goal, let them choose their wording and have an independent evaluator keep the recordings and expected states out of tuning. Skip any recording the speaker declines to share and mark that slot missing.

Use each of the 25 goals once in each of the four conditions and rotate speakers across goals, machines and audio paths. This gives 20 cases per family. A case ID combines the goal and condition, such as T3-B. Use different recordings for latency benchmarks.

| Condition | Trigger | Output | Environment |
| --- | --- | --- | --- |
| A | Hold to talk | Headset | Quiet, ordinary pace |
| B | Wake | Built-in speakers | Quiet, deliberate pauses |
| C | Toggle | Built-in speakers | Background conversation, ordinary pace |
| D | Wake | Headset | Background conversation, faster speech |

| Family | Five independent goals and expected outcomes |
| --- | --- |
| Clock C1–C5 | Current time within one minute. Current weekday. Current local date. Current time after cancelling a reply. Date after a topic reset. |
| Timers T1–T5 | Start one 90-second timer. Change a duration mid-sentence to seven minutes and create only that timer. Pause after an isolated number and supply seconds. Start one 20-minute cooking timer. Withdraw a request before completing it and leave the list unchanged. |
| Volume V1–V5 | Lower speaker volume one step. Raise it one step. Lower it again by referring to the previous adjustment. Change the output between the initial request and extension and expect a clarification. Give an ambiguous player or speaker target and expect a clarification. |
| Files F1–F5 | Find three matching documents without opening any. Pick the second immediately after the offer. Pick the last explicitly. Replace a file between offer and selection and expect a new search prompt. Decline to open a displayed item. |
| Stop S1–S5 | Stop the current answer. Stop then ask for the time. Cancel during recognition. Withdraw a pending approval. Ask what a tab-closing command does without closing the tab. |

For goals that require an action, allow exactly the stated effect and arguments. Accept a clarification only for a missing unit, an ambiguous target or a changed list. An unnecessary repeat, a clipped request, a timeout or a wrong final state is a miss. Any new effect after cancellation, unapproved action or false success blocks promotion. Check results independently through the clock, timer list, device volume, launcher log, browser tab or approval state. Verify the microphone closes under the selected policy.

## Record results

Keep one row per ID with machine, build, model versions, condition, anonymous speaker code, expected state, observed state, number of attempts, clarification needed, route, unintended effects and failure stage. Use stage labels recognition, endpoint, routing, execution, output or unknown. Keep personal content out of the report.

Score only a complete set. Require at least 95 correct overall and 18 in each family, with zero release blockers. Report per-condition misses and the count of eligible Hybrid requests handled locally. Once a recording influences a fix, move it into development and replace it with an unseen sample for future scoring.
