# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Compare the same target, a git ref or a directory, under several envs, or several targets under one
  env, with `gymrat compare --env`; an env is a named set of environment variables declared as an
  `[env.<name>]` table in `gymrat.toml`.
- Show the versions each variant of a comparison ran on, in the text report and the JSON document,
  when the adapter reports them, as `repset` does.
- List each hook that ran, with its exit code and whether it timed out, in the
  `iterate --format json` document.
- Install the skill file in `.agents/skills` too with `gymrat init`, for the agents that read that
  folder instead of `.claude/skills`.

### Changed

- **Breaking:** Replace an installed skill file that differs from the shipped one when `gymrat init`
  runs; move your own instructions to the runbook first.
- **Breaking:** Exit `gymrat doctor` with 1, and refuse to launch `gymrat supervise`, while an
  installed skill file differs from the shipped one; after an upgrade, run
  `gymrat init --no-runbook` in each project, with `--bench "<command>"` if it has no `gymrat.toml`,
  and commit the result.
- **Breaking:** Make `baseline` and each entry of `candidates` in the `compare --format json` document
  an object with `label`, `env` and `versions`; read `label` where you read the string.
- **Breaking:** Exit `compare --fail-on` with 2 instead of 0 when a candidate shares no gating metric
  with the baseline; update any script that reads 0 as a pass for such a run.
- **Breaking:** Remove `band_pct` from each candidate of a metric in the `compare --format json`
  document; read `noise_pct` where `method` is `band`.
- **Breaking:** Publish the AsyncAPI description of the logs as `schemas/asyncapi.json` instead of
  `schemas/asyncapi.yaml`; point any tool that reads it at the new file.

### Fixed

- Refuse a `repset` report that holds two versions of one runtime for the same case, instead of
  keeping only the last one's results.
- Name only the commands that clear the block, `discard` or a new `iterate`, when `gymrat stop`
  refuses after a gating regression.
- Load the config file and the runbook the system opens when their path climbs out of a symlinked
  directory with `..`, instead of a file of the same name beside the link.
- Print names, paths and error text that hold a backslash exactly as given in reports, `keep`
  refusals and command errors, so a copied value is the right one.
- Keep showing the progress of a running `iterate` in the `supervise` dashboard however long one pass
  takes, and never show what a killed run left behind.
- Quote a metric name that holds a character special to the Windows command shell when the `filter`
  template passes it to the bench.
- Round the smallest detectable change up in the text table, so it never promises to detect a
  smaller change than the run could.
- Accept a `:/` commit-message search as a target, and on Windows a revision that holds a character
  file names forbid, and refuse a `^` negated revision up front instead of failing later with an
  error from git.
- Accept a bench command or config path that holds a byte that is not UTF-8 in `measure`, `compare`
  and `doctor`, instead of refusing it as blank or crashing when a report names it.
- Take the median of very large whole-number readings instead of failing.
- Stop `gymrat doctor` from crashing on a bench directory it cannot search, from reporting as missing
  a bench that a shell builtin or a Windows file extension resolves, and from suggesting a
  `gymrat init` command that would not run or not reach the config.
- Keep a runbook that is a symlink to a file when `gymrat init` runs, instead of refusing it.
- Warn when a failed `gymrat init` could not restore a skill file it had replaced or remove a file it
  had created, and say when a skill file could not be read rather than written.
- Refuse to launch `gymrat supervise` without a usable runbook before it opens a session and measures
  the baseline, instead of after.
- Say in the progress of `iterate` that a regressed metric was not measured on the confirmation
  rerun, instead of that its regression was not reproduced.

## [0.23.0] - 2026-12-12

### Added

- Report the smallest change each within-noise metric could have detected, in the text table, the
  JSON output (`detectable_pct`) and the session log.
- Add a `samples` check to `gymrat doctor` that lists the target counts the configured value
  balances, and fails when it balances none.
- Add built-in `tinybench` and `repset` adapters, selected with `--adapter`, that read the results a
  tinybench 6 bench script prints and the JSON report `repset --output -` prints, taking each repset
  time metric's step from the report.

### Changed

- **Breaking:** On Linux and macOS, kill every process a `prepare`, `bench`, `checks` or hook
  command leaves running in its process group when the command ends, so a server it started in the
  background no longer outlives it.
- **Breaking:** Raise the default `samples` from 10 to 12; set `samples` in `gymrat.toml` or pass
  `--samples` to choose another count.
- **Breaking:** Refuse a sample count that cannot balance the run order before any bench or hook
  runs; pick a count `gymrat doctor` reports as balanced for your number of targets.
- **Breaking:** Rename the `#heap` metric suffix to `#memory`; rename `#heap` to `#memory` in your
  `METRIC` lines, `[metrics]` keys and `primary`, since a name ending in `#heap` is now a plain
  number and the `mitata` adapter emits `<alias>#memory`.
- **Breaking:** Exit `supervise` with 1 instead of 2 when a stop condition is already met at launch;
  update any script that checks for 2.
- **Breaking:** Name a `mitata` metric whose args hold a float the way JavaScript prints the number;
  rename any `[metrics]` key or `primary` built on the old form, such as `1e-05` for `0.00001`.
- Give each target every run position, and every predecessor, equally often when a comparison has
  three or more targets.

### Fixed

- Fail a bench run whose stdout overran the capture cap, fail a hook whose stdin payload could not be
  written, and mark any overrun stream as truncated.
- Stop the quantized-readings warning from firing on finely spaced readings that repeat, and correct
  the `resolution` it advises.
- Trace commands and export spans when only `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` is set, let
  `gymrat export --endpoint` override it, and keep another command's records out of a command's
  trace span.
- Fail `gymrat export` when it drops spans, nest each exported command under the span it ran under
  live, and warn about corrupt supervisor-log lines instead of skipping them, ignoring a torn last
  line.
- Refuse `iterate` once the supervised deadline has passed, and refuse `iterate` and `probe` typed in
  a shell for as long as `supervise` holds its lock.
- Report an oversized integer in `mitata` output as an adapter error instead of crashing.
- Let a termination signal end a hung git read or worktree creation, and report a worktree removal
  or prune it interrupts instead of losing it.
- Copy working-tree renames in `gymrat sync`, refuse a sync that would undo a rename staged in the
  experiment worktree, and refuse a git path outside the worktree instead of touching a file
  elsewhere on disk.
- Write files atomically under a umask that strips owner-write and on filesystems without hard
  links, exFAT on Windows included, instead of failing.
- Print small times and unitless values with three significant figures, so a median below 1 no
  longer reads 0.
- Refuse `gymrat init` when a file sits where one of its directories belongs, keep a file that
  appears while it runs, accept a symlinked config, and write a `gymrat.toml` that loads back
  whatever characters the bench command holds.
- Make the published log schemas reject every record gymrat's own readers reject, and stop them
  declaring `null` defaults that fail their own validation.
- Exit with git's own error from `measure`, `compare` and `probe` when git cannot resolve the
  repository, instead of silently dropping the budget trailer and over-budget warning.
- Keep a failed `gymrat start`'s new workspace and session log, remove its session branch and
  worktrees when a signal interrupts it, exiting with 128 plus the signal number, and warn when
  removing a stale session worktree fails.
- End a single-kind comparison with no gating metrics on that kind's geometric mean, instead of
  reporting no stable metrics.
- Report failed cleanup and shutdown steps as warnings.
- Keep a metric name exact when a space or a line separator precedes `=` in a `METRIC` line.
- Check the bench executable in `gymrat doctor` the way the shell runs it, quoted Windows paths
  included.
- Keep medians finite for readings near the largest float.
- Record a command's real exit code in the session log when its stderr closes or it exits early
  with status 0.
- Resolve a relative `--config` or `GYMRAT_CONFIG` path the same way for every command, including
  those the supervised agent runs.
- Return the baseline worktree to the last kept commit when `discard` follows an interrupted `keep`.
- Stop gymrat from occasionally hanging on Python 3.14 when it receives a termination signal.
- Count an interrupted turn's cost in `supervise`'s spend, and stop `supervise` idling until the
  wall-clock cap when the agent answers a reply inside a background-task turn.

## [0.22.0] - 2026-10-24

### Added

- Add a `resolution` key to `[metrics]` and `[kinds]` entries in `gymrat.toml` that declares a
  metric's measurement step, so a one-step change no longer signals, and warn when a time metric
  with no declared step has readings that look quantized.
- Add a `reason` field to JSON and session-log verdicts that says why a metric whose medians differ
  was reported `no-signal`.

### Changed

- Rotate which target runs first in each sampling round, so neither side of a comparison always
  runs first.
- Treat a one-byte move in a `#heap` metric as noise, since heap metrics now carry a built-in
  one-byte step.
- **Breaking:** Rename the `turn_end` trace attribute `gymrat.turn.cost_usd` to
  `gymrat.turn.session_cost_usd`, which names the cumulative session cost it always carried; update
  any query or dashboard that reads it.
- Kill a run's child process groups at once on a second termination signal, and ignore a third.
- Record and trace the session setup and baseline measurement that `supervise` runs before launching
  the agent, like any other command.
- Use the Wilcoxon signed-rank sum of the paired differences as the permutation test's statistic,
  instead of the percentage change between medians, so gymrat now reports a shift that every pair
  shows and may no longer report a change that one outlying pair carries.

### Fixed

- Report git's refusal to answer (dubious ownership, an unreadable `.git`) instead of silently
  looking for the config file and session state in the wrong directory.
- Wait briefly for a session lock another command holds, and fail on a lock file that cannot be
  opened instead of treating the lock as free.
- Warn on every failed log write, trace span or cap-file removal instead of staying silent, warning
  once, or exiting with an error.
- Keep the original of a file git reports as copied when `gymrat sync` runs, and never write or
  remove a worktree file through a symlink.
- Report a negative-valued metric's delta with the sign of its movement, and record an overflowing
  delta as null and an overflowing noise band as unstable, instead of infinite.
- Keep Ctrl-C and other stop signals reaching every child process, let a nested run finish cleanup
  before its parent kills it, and on macOS kill bench processes started during a stop.
- Keep a command's exit code when its stdout is closed, instead of exiting 0, and exit 1 when its
  stderr is closed.
- Send the supervised agent one reply, instead of two, when a turn ends while a gymrat command is
  still running, and accept its `iterate` tool call with no arguments.
- End a supervised run when a turn's follow-up fails instead of at the wall-clock cap, and let a
  `--force` run outlast its first turn end when a stop condition already holds.
- Exit non-zero from `gymrat export` when the collector is unreachable or rejects a batch, give
  replayed spans the span IDs live tracing gave them, and skip unreadable supervisor logs.
- Name the git command that removes each worktree or branch a cleanup leaves behind.
- Accept and reject the same `--samples` and `--timeout` values whether they come from the flag or
  from `GYMRAT_SAMPLES` and `GYMRAT_TIMEOUT`.
- Time durations with a monotonic clock, so a wall-clock jump no longer skews them.

### Security

- Require filelock 4.2.1 or later, which stops another local user from making a lock delete,
  overwrite, or hard-link the lock owner's files (CVE-2026-112906, CVE-2026-112907, CVE-2026-112913,
  CVE-2026-112914, CVE-2026-112937, CVE-2026-112940).

## [0.21.0] - 2026-09-24

### Added

- Refuse the supervised agent's file edits outside the experiment worktree, and its gymrat commands
  when run in the background.

### Changed

- **Breaking:** Refuse `iterate` and `probe` typed in a shell, and `init` from any source, while a
  supervised run is live; the agent uses the `probe` and `iterate` tools instead.

### Fixed

- Stop the supervised agent, and a bench's descendants on Windows, from outliving the run when
  gymrat is stopped or signaled.

## [0.20.0] - 2026-09-19

### Added

- Add `probe` and `iterate` agent tools under `supervise`, so a cap, a guard, or Ctrl-C stops a
  running measurement with the run.
- Record whether a command ran as an agent tool or from the command line, as `origin` on each
  session-log command record.
- Run the CLI with `python -m gymrat`.

### Fixed

- Tear down a bench's whole process tree on Windows when gymrat stops or is cancelled.

## [0.19.0] - 2026-09-14

### Added

- Accept `--color` / `--no-color` before or after any subcommand.
- Accept `--format json` on `start`, `finalize`, and `sync`.
- Accept `-v` for `--verbose` on `compare` and `-b` for `--bench` on `init`.
- Settle a supervised session when the run ends, unless `--no-finalize` is passed.

### Changed

- **Breaking:** Take `--baseline <ref>` on `start` instead of a positional argument.
- End a supervised run as soon as a stop condition is met or a hook fails.

### Removed

- **Breaking:** Drop the bench-run flags (`--bench`, `--prepare`, `--adapter`, `--samples`,
  `--timeout`) from `status` and all but `--timeout` from `keep`.

## [0.18.0] - 2026-09-12

### Added

- Add `gymrat probe` to spot-check the experiment worktree against the recorded baseline without
  touching session state.

### Changed

- Append a baseline record from the kept samples when `keep` commits, so the recorded reference
  advances with the session.
- Refuse `keep` on an iteration that did not improve unless `--allow-unimproved` is passed.

### Fixed

- Find the session when a command runs from inside a session worktree.
- Report the supervised run span's duration to match the run summary.

## [0.17.0] - 2026-09-11

### Added

- Append a `command` record to the session log for every command run inside a session.
- Add a `compaction` event and a `session_id` on the launch event to the supervisor event log.
- Add the `otel` optional extra to export OpenTelemetry spans for every command and supervised run
  when `OTEL_EXPORTER_OTLP_ENDPOINT` is set.
- Add `gymrat export` to replay a finished session's logs into the same span structure for post-hoc
  analysis.
- Publish the session and supervisor log formats as JSON Schema, AsyncAPI 3.0, and a Markdown event
  reference under `schemas/` and `docs/`.

### Changed

- **Breaking:** Reshape session log records, supervisor event lines, `--format json` documents, and
  hook payloads: snake_case keys, integer-nanosecond timestamps under `at`, and the header version
  field renamed to `schema`; delete existing logs and event files.
- Make `status` contend for the repository lock, so it waits behind another running `gymrat` command.

### Fixed

- Stop sending a follow-up to a session a cap is ending.

## [0.16.0] - 2026-09-07

### Added

- Add `follow_up` and `turn_end` lines to the supervisor event log.
- Add a `guard` end reason to the closing summary when a runaway-loop guard trips.

### Changed

- Continue supervised sessions across early turn ends instead of ending the moment the agent ends a
  turn.

### Fixed

- Fire the spend cap on live cost updates instead of waiting for a settled total.
- Interrupt the session instead of ending it outright when a wall-clock or spend cap fires while a
  reply was just sent, giving the agent its grace period.
- Stop resetting the discard streak on a keep that was not committed, so the consecutive-discard
  guard still trips as expected.

## [0.15.0] - 2026-09-06

### Added

- Run the `doctor` checks before `supervise` launches and refuse to launch on a failure.
- Add `supervise --baseline <ref>` to pin a freshly opened session to the given git ref.
- Add `gymrat stop -m "<report>"`, with `--format json`, to record a closing report in the session
  log without closing the session.
- Report whether the session is stopped in `gymrat status`, in both the text report and a new
  `stopped` key in JSON output.

### Changed

- Refuse to launch `supervise` when a stop condition is already met, and downgrade every launch
  refusal to a warning when `--force` is passed.
- Open the session and record the baseline in `supervise` before the agent starts.

### Fixed

- Stop another `gymrat` command from interleaving with `supervise` startup.

## [0.14.0] - 2026-09-05

### Added

- Add a `[supervise]` table in `gymrat.toml` to pin the model and effort level for supervised
  sessions, and a `supervise --effort <level>` flag that overrides the effort.
- Report the time left on a supervised session's wall-clock cap from each measuring and session
  command, as a text line and a top-level `budget` object in JSON output.
- Add elapsed duration to baseline and iteration records, and a fingerprint of the experiment
  worktree at measurement time to iteration records.

### Changed

- Raise the agent's shell-command ceiling to the run's wall-clock cap, so a long measurement runs to
  completion.
- Refuse to launch `supervise` when the wall-clock cap cannot fit one iteration, unless `--force` is
  passed.
- Refuse `iterate` before any hook or bench when the remaining time is smaller than the estimated
  iteration duration.

### Fixed

- Fire the wall-clock cap at the intended clock time even when the machine sleeps mid-run.

## [0.13.0] - 2026-09-03

### Added

- Add a `measured` field to `gymrat discard --format json`.

### Changed

- Report `seq` as `null` in `gymrat discard --format json` for an unmeasured revert.
- Refuse to launch `supervise` when the experiment worktree has moved past the last kept commit.

### Fixed

- Revert unmeasured edits in `gymrat discard` instead of refusing.
- End supervised sessions when the agent finishes — or would have stopped to ask a question —
  instead of streaming idle until the wall-clock cap fires.
- Show the agent's final message in the closing summary.
- Stop firing the spend cap on a supervised session that is already ending on its own.
- Report the lock holder's process, command, and start time reliably when a `gymrat` command is
  blocked by the repository lock.

## [0.12.0] - 2026-09-02

### Added

- Add Windows support.
- Add `gymrat sync` to copy uncommitted main-tree changes into the experiment worktree, refusing
  when that worktree has conflicting uncommitted changes.
- Add `--format json` to `iterate`, `keep`, `discard`, and `status`, with the same stable,
  backward-compatible schema as `compare` and `measure`.
- Add a `--color` flag that forces color output on, overriding `NO_COLOR` and non-TTY detection.

### Changed

- **Breaking:** Rename the distribution and import package to `gymrat`, replacing `gymrat-py` /
  `gymrat_py`; install with `uv tool install git+https://github.com/jeffzi/gymrat` and use
  `import gymrat`.
- **Breaking:** Replace `gymrat.json` with `gymrat.toml` using snake_case keys; convert existing
  configs to TOML and re-key them.
- Switch significance verdicts to an exact sign-flip permutation test instead of Wilcoxon
  signed-rank, so results near the boundary may differ from earlier releases.
- Reduce full measurements per supervised loop: probe edits with `gymrat measure` and run
  `gymrat iterate` only before `keep`.
- **Breaking:** Separate metric kind suffixes with `#` instead of `/`.
- Display verdicts with too few paired samples for the permutation test as inconclusive.
- Refuse `finalize` when the experiment worktree has moved past the last kept commit, hinting to
  keep or discard first.

### Fixed

- Judge metrics dominated by tied samples or with a zero median as `unstable` instead of producing
  a false band verdict.
- Report the actually reverted iteration when `discard` follows a blocked keep.
- Pass metric names containing spaces, parentheses, or quotes intact to the bench command when
  substituted into a `filter` template.
- Accept `--debug` whether written before or after the subcommand.
- Read the mitata adapter's report correctly when the bench command prints extra output around the
  JSON, and warn about unusable mitata entries instead of skipping them silently.
- Keep the session log readable and complete after a crash mid-write.
- Report a `gymrat.toml` that is not valid UTF-8 as unreadable and an oversized integer in a
  `GYMRAT_*` environment variable as invalid, instead of crashing.
- Report a clear remedy for a lock file left behind by another user in a shared temporary directory
  instead of failing with a raw permission error.
- Stop leaking `--no-color` into the environment of benchmark commands.
- Handle oversized benchmark output and unresponsive processes at teardown without crashing or
  hanging.

### Removed

- **Breaking:** Remove the interactive wizard prompts in `gymrat init`, now driven by `--bench`,
  `--no-runbook`, and `--no-skill`, and the `--adapter`, `--checks`, `--stop-target`,
  `--stop-max-iterations`, `--primary`, `--runbook PATH`, and `--yes` flags; set those values in
  `gymrat.toml` instead, and drop `--yes`.
- **Breaking:** Remove `gymrat doctor --no-bench` and the smoke benchmark run it used to skip, so
  `doctor` validates the bench configuration without running it; drop the flag from scripts.

## [0.11.0] - 2026-08-25

### Added

- Add `gymrat supervise [prompt]` to run an agent that drives the optimization loop, bounded by a
  wall-clock cap (`--max-minutes`) and an optional spend cap (`--max-usd`).
- Add `gymrat init` to scaffold a project with `gymrat.json`, a runbook stub, and the skill file.
- Add `gymrat doctor` to check the project setup and report grouped findings, exiting non-zero on
  failure.
- Ship the gymrat skill file inside the package.

## [0.10.0] - 2026-08-25

### Added

- Add `gymrat start [ref]` to open or resume an optimization session, pinning the baseline at a ref
  (default `HEAD`).
- Add `gymrat iterate` to measure the experiment worktree against the baseline and report the
  verdict.
- Add `gymrat keep` to commit the measured edit and advance the baseline, refusing when checks fail
  or a gating regression stands.
- Add `gymrat discard` to revert the experiment worktree to its last commit.
- Add `gymrat finalize` to squash the session's kept commits into one commit on the baseline and
  close the session.
- Add `gymrat status` to print the session history.
- Trigger a confirmation rerun for a noisy gating regression before the verdict stands.
- Add lifecycle hooks: `before` and `after` commands run around each measurement.

## [0.9.0] - 2026-08-24

### Added

- Add a `--record` (`-r`) flag to `gymrat measure` to append the run to the open session log as a
  labeled baseline, refusing when no open session exists.

## [0.8.0] - 2026-08-24

### Added

- Add `gymrat compare` to compare a baseline revision against one or more candidates and report as
  text or JSON.
- Add `gymrat measure` to measure a single revision or directory on its own.
- Add a `--fail-on` gate to `compare` that exits non-zero on a gating regression or a
  geometric-mean threshold.
- Add a repository lock to prevent two gymrat runs from colliding.
- Stop the benchmark, remove worktrees, and exit with `128 + N` on cancellation.

## [0.7.0] - 2026-08-23

### Added

- Render comparison and single-revision reports as text or JSON, with per-metric verdicts, geometric
  means, and any tripped gate.
- Honor `FORCE_COLOR` and `NO_COLOR` in reports.
- Render each optimization-loop iteration's verdict and outcome.

## [0.6.0] - 2026-08-23

### Added

- Read and validate a `gymrat.json` configuration file, reporting the offending key when a value is
  wrong.
- Resolve run configuration from command-line values, `GYMRAT_*` environment variables, the config
  file, and built-in defaults, in that order.
- Resolve per-metric metadata from adapter defaults and per-metric and per-kind overrides.
- Report all configuration problems at once instead of stopping at the first.

## [0.5.0] - 2026-08-23

### Added

- Judge each metric improved, regressed, or unchanged, reporting noisy metrics as unstable.
- Roll up verdicts per kind, per benchmark group, and over gating metrics, excluding metrics that
  cannot be judged.
- Warn when a metric is present in only some rounds, reporting how many were dropped.

### Fixed

- Skip a `METRIC` line with an out-of-range radix value with a warning instead of crashing.

## [0.4.0] - 2026-08-23

### Added

- Collect repeated benchmark measurements for one or more targets, running an optional setup step
  before the timed runs.
- Run benchmark commands under an optional timeout and stop cleanly on cancellation or timeout.
- Run pending cleanup before exiting on Ctrl-C or a signal.

## [0.3.0] - 2026-08-23

### Added

- Add two built-in benchmark-output adapters — `metric-lines` and `mitata` — to parse a bench
  script's output into metrics.

## [0.2.0] - 2026-08-23

### Added

- Add significance testing and summary statistics for paired benchmark samples.

## [0.1.0] - 2026-08-22

### Added

- Add structured error reporting for every gymrat failure: a clear message and, where applicable, an
  actionable hint.

[Unreleased]: https://github.com/jeffzi/gymrat/compare/v0.23.0...HEAD
[0.23.0]: https://github.com/jeffzi/gymrat/compare/v0.22.0...v0.23.0
[0.22.0]: https://github.com/jeffzi/gymrat/compare/v0.21.0...v0.22.0
[0.21.0]: https://github.com/jeffzi/gymrat/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/jeffzi/gymrat/compare/v0.19.0...v0.20.0
[0.19.0]: https://github.com/jeffzi/gymrat/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/jeffzi/gymrat/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/jeffzi/gymrat/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/jeffzi/gymrat/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/jeffzi/gymrat/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/jeffzi/gymrat/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/jeffzi/gymrat/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/jeffzi/gymrat/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/jeffzi/gymrat/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/jeffzi/gymrat/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/jeffzi/gymrat/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/jeffzi/gymrat/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/jeffzi/gymrat/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/jeffzi/gymrat/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/jeffzi/gymrat/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/jeffzi/gymrat/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/jeffzi/gymrat/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/jeffzi/gymrat/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/jeffzi/gymrat/releases/tag/v0.1.0
