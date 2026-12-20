# CLI and configuration contract

*AI generated file*

*Contract as of December 20th 2026.*

**Contract version: v1.0.0**

## C1 — Configuration sources and precedence

- Fresh mode: explicit CLI overrides > YAML values > dataclass defaults.
- Resume mode: restore the persisted run configuration; training-related CLI overrides are not permitted. The resolved device must match the checkpoint device.
- `--mode` selects fresh or resume (default: fresh).
- In fresh mode, `--run-dir` optionally sets the base output directory (default: `runs`). In resume mode, `--run-dir` is required and identifies the existing run directory.
- Fresh-mode `base_dir` is a local path used to create the run directory; it is not part of `RuntimeConfig`. `checkpoint_dir` is derived only in resume mode.
- Never modify the source YAML. Persist the resolved configuration as JSON.
- Derived parameters and checkpoint-restored state are not CLI-overridable.

## C2 — Override scope

| Section | CLI-overridable fields |
|---|---|
| Runtime | `is_fresh`, `checkpoint_dir` (resume-only, CLI-derived); `device` |
| Data | `micro_batch_size` |
| Model | None |
| Training | `optimizer_name`, `optimizer_kwargs`, `num_steps`, `gradient_clipping`, `max_norm`, `gradient_accumulation_steps` |
| Scheduler | `schedule`, `schedule_kwargs`, `warm_up`, `warm_up_duration`, `initial_lr`, `peak_lr` (subject to C4) |

## C3 — Override semantics

- Scalars: replace only explicitly supplied values.
- `optimizer_kwargs`: merge at key level; preserve unspecified YAML entries.
- Changing optimizer type does not silently discard incompatible kwargs; reject the resolved configuration instead.
- Boolean overrides distinguish explicit true, explicit false and omission.
- Dictionary arguments are JSON strings parsed with `json.loads`; explicitly supplied values must deserialize to dictionaries. Validate key compatibility downstream before training.

## C4 — Scheduler resolution (exception to C1/C3)

| Scheduler mode | Scheduler arguments | Result |
|---|---|---|
| Omitted | None | Preserve YAML state, including `null`. |
| Omitted | Supplied | Error. |
| `enable` | Supplied or omitted | Construct a complete scheduler configuration from CLI values and CLI defaults; do not merge with YAML. |
| `disable` | None | Set scheduler to `None`. |
| `disable` | Supplied | Error. |

Explicit activation replaces the entire scheduler section, including `schedule_kwargs`. Warm-up accepts explicit true/false; omission uses the CLI default during activation.

## C5 — Resolution and validation order

1. Parse CLI arguments and validate mode constraints.
2. In fresh mode, load YAML and validate its structure: exactly five sections (`runtime`, `data`, `model`, `training`, `scheduler`); all dictionaries except `scheduler`, which may be `None`.
3. Resolve CLI overrides in memory according to C2–C4.
4. Validate resolved optimizer/scheduler kwargs against the selected type; reject incompatibilities.
5. Instantiate configuration dataclasses with resolved values and derived parameters; delegate field-name and semantic validation to the constructors and existing downstream checks.
6. Persist the resolved fresh-run configuration; resume uses the saved configuration and checkpoint state.

Invalid CLI combinations or resolved incompatibilities must produce an informative error and help output, then terminate without starting training.

## C6 — CLI defaults

- `--mode`: `fresh`; fresh-mode `--run-dir`: `runs`; resume-mode `--run-dir`: required.
- Ordinary overrides and scheduler mode: `None` (omission preserves YAML).
- Scheduler-specific arguments remain unset during parsing to detect explicit input. Apply the following defaults only when scheduler mode is `enable`.

| Scheduler field | Default |
|---|---|
| `schedule` | `cosine` |
| `schedule_kwargs` | `{"end_lr": 0.00001}` for cosine; otherwise no implicit kwargs |
| `warm_up` | `True` |
| `warm_up_duration` | `10` |
| `initial_lr` | `0.00001` |
| `peak_lr` | `None` (inherit optimizer LR) |

Explicit scheduler kwargs replace the scheduler CLI default dictionary. Non-cosine schedules requiring kwargs must receive compatible kwargs explicitly. All resolved values remain subject to validation.

CLI help must document the accepted arguments, omission behaviour, activation defaults and mode constraints. Explicit JSON `null` is not a valid dictionary override.
