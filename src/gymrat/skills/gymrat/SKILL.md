---
name: gymrat
description: >-
  Use when driving a gymrat optimization session toward a performance target. Not for one-off
  benchmarking of refs or branches with no session open.
when_to_use: >-
  Also use when running gymrat start, gymrat iterate, gymrat keep, gymrat discard, gymrat stop,
  gymrat finalize, gymrat status, gymrat supervise, gymrat sync, gymrat measure, gymrat probe, or
  gymrat compare;
  when a repo has a gymrat.toml; when asked to optimize a benchmark toward a target or budget,
  or to probe an edit
  before spending an iteration; or on errors like "has not been settled", "Keep refused", or "Stop
  condition met".
---

# Driving a gymrat optimization session

Covers the full session lifecycle: start, iterate, settle, finalize. Violating the letter of these
rules is violating their spirit — there are no technicalities.

Every command runs from the repository root. Never `cd` into a worktree. Reach a worktree through
`git -C <path>` or a path argument instead.

`bench` must be resolvable — from `gymrat.toml` or `--bench`. `gymrat.toml` is where `checks`,
`filter`, `primary`, `runbook`, `stop`, and `hooks` live. `adapter` defaults to `metric-lines`;
`samples` defaults to `12`, and `start`, `iterate` and `compare` refuse an odd count before any
bench or hook runs; a `compare` of three or more variants (the baseline plus each candidate) needs a
multiple of its cycle (6 for three variants). Without `checks`, `keep` commits with the gate off and
only warns.

Load the per-repo runbook before your first edit. `gymrat start` prints the path. No runbook line
→ ask which metrics gate and what to optimize.

## Session lifecycle

### 1. Start the session

```sh
gymrat start [--baseline <ref>]   # defaults to HEAD
```

Pins the baseline and creates two worktrees: experiment (where you edit) and baseline (read-only).

### 2. Record the baseline

```sh
gymrat measure --record .gymrat/worktrees/baseline
```

Appends a baseline record with every metric's samples to the session log. Do this once, before
the first edit. Every probe (below) reads against the newest baseline record, which `keep` advances.

### 3. The iteration cycle

Edit code **only in the experiment worktree** (the path `start` printed). Then:

```sh
gymrat iterate        # measure the edit, print the verdict
```

Never pass `--bench` or `--samples` to `iterate`. The CLI accepts them and `keep` will not refuse
the record, but unmeasured gating metrics slip through and the kept record is underpowered.

Read the verdict block:

- **IMPROVED** — the primary metric moved in the right direction.
- **REGRESSED** — a gating metric regressed. For inexact metrics, a rerun confirms the regression;
  exact metrics gate without a rerun. A metric absent from the rerun still gates.
- **NO-SIGNAL** — no gating metric regressed, and the primary metric did not improve or was not
  measured.

Then settle:

```sh
gymrat keep -m "describe the optimization"   # commit the edit, advance the baseline
gymrat discard                                # revert the experiment worktree
```

`keep` refuses when nothing has been measured, when the measured iteration left nothing to commit
(no edit was made), when a gating metric's regression stands (`gating-regression`, which
`--allow-unimproved` never bypasses), or when the iteration otherwise did not improve
(`not-improved`), or when `checks` fails. Refusals exit 1.

After a checks failure, fix and re-run `gymrat keep`. After a gating-regression refusal, `keep`
stays blocked — run `iterate` or `discard`. After a not-improved refusal, either `discard` the
iteration or run `gymrat keep --allow-unimproved` to keep it anyway. A nothing-to-commit refusal
settles the iteration: edit the worktree, then run `gymrat iterate` — not `keep` again.

**One iteration at a time.** Each must be settled before the next `iterate`.

### 4. Read history

```sh
gymrat status
```

Text output shows the runbook path, the baseline medians, one line per iteration with its verdict
and delta, and whether the last iteration is unsettled. `--format json` carries the session id, the
branch, the baseline ref and SHA, the iteration, keep and discard counts, and whether the session is
unsettled, finalized or stopped: no runbook path, no per-iteration history. Run it after every settle
and after any interrupted command.

### 5. Record a closing report

```sh
gymrat stop -m "<report>"
```

Appends a closing report to the session log as a durable record — the session stays open.
`finalize` is still required to close it.

### 6. Close the session

```sh
gymrat finalize [-m "squash message"] [--branch <name>]
```

Collapses kept iterations into one squash commit on a new branch (default `<session-branch>-final`).
The squash commit is the deliverable. Requires every iteration settled, at least one keep, and a
clean experiment worktree. A finalized session refuses all mutating commands. Under supervise, the
supervisor decides whether to finalize on exit, so never run `finalize` yourself.

### Supervised mode

An alternative to the manual iteration cycle (steps 3-6): an agent drives `iterate`/`keep`/`discard`
on its own instead of you running them by hand.

```sh
gymrat supervise [prompt] --max-minutes <n> [--max-usd <n>] [--baseline <ref>] \
  [--force] [--allow-dirty] [--log <path>] [--model <name>] [--effort <level>] [--no-finalize]
```

Requires `runbook` in `gymrat.toml` and `--max-minutes`. Under supervised mode the session is already
open and the baseline already recorded when the first turn starts, so steps 1 and 2 are done — begin
with the runbook.

`--allow-dirty` permits uncommitted changes in the main working tree only.
`supervise` always refuses to launch when the experiment worktree has uncommitted changes: settle
an unsettled iteration with `keep` or `discard`, and measure or `discard` any unmeasured edit
first.

**Never run `gymrat supervise` yourself.** If this text is in your system prompt, you are the
supervised agent. A nested launch on the same repository is refused on the supervise lock and exits
2.

**In supervised mode (this text in your system prompt), no human reads your turns.** Ending a turn
early is recoverable but wasteful — the supervisor replies with a reminder to re-read the session
and continue, so the run does not end on an early turn. The session ends on `gymrat stop`, a stop
condition, a failed hook, a cap, or a guard (follow-up ceiling, no-progress, consecutive-discard).
Never end a turn with a question, a request for a decision, or an offer of alternatives: nobody
answers. Decide from the runbook and continue. The only turn you should end is the one after
`gymrat stop -m "<report>"`.

**The supervisor ends the run and closes the session.** When the run ends, it settles the last
iteration unless a person must decide (a failed hook, failed checks, a tree changed after
measuring), then runs `finalize` when at least one iteration was kept, nothing is left for a person,
and `--no-finalize` was not passed. Never run `finalize` under supervise.

**Never run a gymrat command in the background.** The command must run in the foreground with no
timeout — the supervisor raises the command's timeout ceiling to match the run's wall-clock cap. A
background command runs unobserved, and its output never reaches the session. Under supervise, a
Bash command run in the background that contains `gymrat` is refused.

**A file edit outside the experiment worktree is refused.** Under supervise, an Edit, Write,
MultiEdit, or NotebookEdit call whose path resolves outside the experiment worktree and outside the
temporary directories is refused. Either refusal names its rule, so the fix is to change the call,
not to retry it.

**Use the `probe` and `iterate` tools.** Under supervise, `probe` and `iterate` are MCP tools the
supervisor hosts, and the tools are the only form: `gymrat iterate` and `gymrat probe` run through
Bash are refused and exit 2 while a supervised run is live, because the supervisor cannot stop a
command it did not start. The `measure`, `compare`, `keep`, `discard`, `status`, and `stop`
commands stay Bash commands. A tool call runs in the foreground and returns the command's JSON
document.

## Keeping iterations cheap

`iterate` is a committed step, not a look. Every `iterate` benches **both worktrees** fresh at the
configured `samples` — 2 × `samples` bench runs, plus a confirmation rerun on a REGRESSED inexact
metric — appends an iteration record, spends one `stop.max_iterations` slot, runs the hooks, and
leaves the session unsettled: the next `iterate` is refused until `keep` or `discard` settles it,
and `discard` reverts the edit.

**Default loop: probe with `gymrat probe`, verify with one `iterate`.**

- **Probe.**

  ```sh
  gymrat probe <names>
  ```

  Under supervise, call the `probe` tool instead, passing the names as `names`.

  Benches the experiment worktree alone at 6 samples, scoped through the `filter` template in
  `gymrat.toml` to the metrics the edit targets, and prints each metric's median as a signed delta
  against the newest baseline record — the one `keep` advances (`gymrat status` shows it). It
  appends only its own `command` record, so the session stays settled. With no names it benches the
  whole configured `bench`.

  - **Name the metrics the edit targets.** An unscoped probe runs the full suite 6 times. Read
    the primary metric only when the scoped run emits it under its full-bench name. With a
    `geomean` primary, a scoped geomean is a different number: read the individual metrics the
    edit targets instead.
  - **A probe answers "did the number move?"**, not "is it significant?" — that is what the
    final `iterate` is for.
  - **A rejected edit** is reworked in place or reverted with `gymrat discard`. On an unmeasured
    edit, `discard` resets the experiment worktree to the last kept position and records nothing.
    The revert destroys the edit with no way back, so save anything worth keeping first
    (`git -C .gymrat/worktrees/experiment diff HEAD > <file>`, plus a copy of any untracked files —
    or, for a single object covering both, `git -C .gymrat/worktrees/experiment stash push -u -m
    <label>`, then pop it back manually when ready).

- **Scoped verdict**, only when a probe is too close to call:

  ```sh
  gymrat compare .gymrat/worktrees/baseline .gymrat/worktrees/experiment \
    --bench "<scoped cmd>" --samples 6
  ```

  runs the same significance test as `iterate` with no record and no hooks, at 2 × `samples` runs
  on the scoped bench — twice a probe — so it is the exception, not the loop.
- **Verify.** One `gymrat iterate` — full bench, configured samples — when the edit looks done,
  immediately before `keep`. Never `keep` off anything else.

Levers, in order of leverage:

- **6 samples on probes, never below.** `probe` defaults to 6, so leave `--samples` off; never
  pass fewer. The significance test needs 6 differing pairs, and 6 is the smallest count that can
  reach significance at all, so below 6 a `compare` verdict falls back to a coarse noise band and a
  NO-SIGNAL at 4 samples means nothing. 6 is the knife edge: one tied pair drops the run to the
  band while a verdict still prints, so on metrics that repeat readings (integer counts) use more
  and read the method with `--verbose`. On `measure`, below 6 one slow run swings the spread past
  most real effects. When raising the count on `measure` or `compare`, pass `--samples`; never edit
  `samples` in `gymrat.toml` mid-session.
- **Read `detectable_pct` before buying more samples.** A NO-SIGNAL metric's verdict carries
  `detectable_pct`: the smallest change, in percent of the baseline median, that run could have
  detected. Weigh it against the change the edit is meant to make.
- **`filter` in `gymrat.toml`** is a bench command template carrying a `{names}` placeholder. It
  scopes **confirmation reruns and `gymrat probe`**: the rerun benches just the regressed metric
  names substituted into `{names}`, and a named `probe` benches just those names. Without it, the
  whole bench re-runs to confirm and a named probe is refused. It never narrows the first
  measurement pass.
- **Batch related edits** into one iteration. Probe each, `iterate` once. A full measurement per
  micro-edit burns the session budget on measurement, not optimization.

## Machine-readable output

`measure`, `probe`, `compare`, `start`, `iterate`, `keep`, `discard`, `stop`, `status`, `sync`,
`finalize`, and `doctor` accept `--format json`; `export` and `supervise` are text-only. Keys are
snake_case; timestamps are integer nanoseconds since the epoch under the field `at`.
When driving the loop programmatically, always pass `--format json`. The JSON contract is
additive-only from the first published release (no renames or removals without a breaking change);
the text report may change between releases.

## Syncing main-tree edits

```sh
gymrat sync
```

Edits belong in the experiment worktree (`gymrat start` prints the path). When code must be changed
in the main working tree first (e.g. a dependency update), use `gymrat sync` to copy uncommitted
main-tree changes into the experiment worktree before running `iterate`. `sync` refuses when the
experiment worktree has conflicting uncommitted changes.

Under supervise, a file edit to the main working tree is refused, so make the change in the
experiment worktree. `gymrat sync` stays the way to bring a person's main-tree edits across.

## Reading the clock

`iterate`, `keep`, `discard`, `status`, `sync`, `compare`, `measure`, and `probe` print a time-left
line when a wall-clock cap is active. Read it after every one of them and plan from it — it is your
only clock. Never estimate elapsed time yourself. `iterate` refuses on its own when the remaining
time is shorter than the estimated iteration duration; treat that refusal as the answer and report
what the probes measured. `measure` and `compare` warn on stderr when their estimated duration
outlasts the remaining time — the command still runs and exits 0, so read its result, then launch no
further measurement and report what the probes measured.

## Loop discipline

1. **Never stop before a stop condition fires.** When `stop.max_iterations` or `stop.target_value` is
   configured, keep iterating until `iterate` reports the stop condition: as a command it exits 1
   naming the condition, and as a tool it returns its document with `stopped: true` and the
   condition under `reason`. Without `stop`, the runbook's goal is the criterion. Report and stop
   when a target proves unreachable after sustained NO-SIGNAL. Record the closing report with
   `gymrat stop -m "<report>"` so it survives in the session log. Under supervise, the supervisor
   ends the run as soon as a stop condition is met; otherwise `gymrat stop` is the last command
   before the final turn.
   In an open session, `gymrat stop` refuses (exit 2) three states, each with its own remedy: an
   unsettled iteration (`keep` or `discard` it), a standing gating-regression block (`discard`, or a
   new `iterate`), and a log that already ends on a stop (`iterate` to continue the session).

2. **When a hook fails outside supervise, report the failure and pause for the user to decide.**
   `iterate` succeeds even when a hook fails, so a silently-ignored failure reaches `keep` unnoticed.
   With `--format json`, check `hooks` after each `iterate`: an entry with a non-zero `exit_code`, or
   with `timed_out` true, is a hook that failed.

3. **Never run concurrent sessions.** Every command that runs the bench — `measure` and `compare`
   included — or mutates the session holds a per-repository lock, and a second gymrat process
   exits 2.

4. **Discard decisively.** A NO-SIGNAL or REGRESSED iteration that cannot be salvaged gets discarded
   immediately — reworking without discarding first conflates the changes.

## Rationalizations

| Excuse                                                           | Reality                                                                                                                                                                                            |
| ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| "The full suite is a safer probe"                                | It runs the full suite 6 times to answer what `gymrat probe <names>` answers.                                                                                                                      |
| "This probe is close enough; `iterate` is faster than reprobing" | `iterate` benches both worktrees at `samples` runs each (24 at the default 12, against a probe's 6), spends a `max_iterations` slot, and leaves the session unsettled. Reprobe with tighter names. |
| "`--samples 4` is enough to see the direction"                   | Below 6 the verdict is a noise band; a NO-SIGNAL at 4 means nothing.                                                                                                                               |
| "The cap is close, but `iterate` might just make it"             | A measurement the cap kills records nothing. Report what the probes measured.                                                                                                                      |
| "Two NO-SIGNALs; the target is unreachable"                      | Report only after sustained NO-SIGNAL, and only when no configured stop condition is still unfired.                                                                                                |
| "NO-SIGNAL, but the code is cleaner, so keep it"                 | `keep` refuses it. `--allow-unimproved` is for a stepping stone the runbook names, never for taste.                                                                                                |
| "A quick `cd` into the worktree to look around"                  | The cwd sticks, and a relative `measure` or `compare` target then reads the worktree. Use `git -C`.                                                                                                |
| "I'll rework the edit on top of the failed one"                  | Discard first; reworking without discarding conflates the changes.                                                                                                                                 |
| "I'll ask before touching an unmeasured edit"                    | In supervised mode, nobody answers. Measure the edit with `iterate` or revert it with `gymrat discard`; never leave it for a human.                                                                |

## Red flags — stop and re-read the rule

- About to pass `--bench` or `--samples` to `iterate`.
- About to probe with `measure` instead of `gymrat probe`.
- About to run a second `iterate` before `keep` or `discard`.
- About to launch `gymrat supervise` while this text is in your system prompt.
- Drafting a stop report while a configured stop condition has not fired.
- Estimating elapsed time yourself instead of reading the time-left line.

## Exit codes

| Code    | Meaning                                                                                                                                                                                                                                            |
| ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0       | Success (report produced, no gate tripped)                                                                                                                                                                                                         |
| 1       | Gate tripped: `keep` refused, `iterate` hit stop condition, `supervise` refused at launch by a stop condition already met or ended on a cap (wall-clock, spend), a guard (follow-up ceiling, no progress, consecutive discards), or a hook failure |
| 2       | Operational error: no session, finalized session, lock contention, bad config, timeout, or a `compare --fail-on` candidate that shares no gating metric with the baseline                                                                          |
| 128 + N | Killed by signal N (e.g. 130 after Ctrl-C); cleanup ran before exiting                                                                                                                                                                             |

Exit 1 is information: read the output. A `supervise` run whose stop condition fires during the
run exits 0, the same as one whose session finished on its own; one already met at launch refuses
with exit 1 unless `--force` is passed. A `supervise` launch whose cap cannot fit one iteration
refuses with exit 2, also unless `--force` is passed. Exit 2 is a real error: diagnose before
retrying. An exit above 128 means the run was interrupted. The iteration may be unsettled; check
`gymrat status`.
