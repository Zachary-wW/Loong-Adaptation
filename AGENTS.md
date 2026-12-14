# ModelAdapter-Agent

## System boundary

- Read [the architecture](docs/design/implementation-plan.md), [the adaptation goal](docs/design/model-adaptation-goal.md), and [the acceptance protocol](docs/contracts.md) before changing common code.
- Keep model-specific launchers, collectors, configuration transforms, sample rules, metrics, and thresholds inside the corresponding `recipes/<model>/` package.
- The common `task/`, `judge/`, `goal/workflow/`, `goal/`, and `scripts/delivery/` modules may load a recipe through a declared contract. They must not import recipe code or branch on a model name.
- Treat model weights, data, checkpoints, environments, GPU allocation, sandboxing, schedulers, and job recovery as operator-provided infrastructure. Do not add defaults that imply this repository provisions them.

## Skills and recipe guidance

- Root `skills/` is canonical. `.agents/skills/*` are discovery links. Edit the source under `skills/`, never the links.
- Each recipe may include its own `AGENTS.md` for collector details, environment requirements, and case-specific safety rules. Root guidance remains generic. A recipe worker owns its recipe-local instructions.
- Preserve the meaning, identity, and provenance of archived evidence. Do not relabel a historical acceptance as a current result.

## Commands and evidence

- Run commands from the repository root. Use the [onboarding guide](docs/onboarding.md), [validation guide](docs/validation.md), and [local CPU testing guide](docs/local-cpu-testing.md).
- Run `./scripts/test.sh core` for common checks. Run `./scripts/test.sh all` to include every discovered recipe test package.
- Report tests against the exact tested tree and environment. CPU fixtures do not establish GPU availability, TARGET equivalence, or formal acceptance.
- Before a real run, confirm the current contract, approved GPU budget, immutable inputs, fresh output directory, and cleanup path with the task owner.
