# ModelAdapter-Agent

- **Scope:** Read the [implementation plan](docs/design/implementation-plan.md). Keep model-specific launchers, collectors and comparison rules out of the common Task, Judge and Workflow code.
- **Skills:** Root `skills/` is canonical. `.agents/skills/*` are discovery links. Do not edit through the links.
- **Current commands:** Use the [task CLI reference](task/README.md), the [local CPU testing guide](docs/local-cpu-testing.md), and the [acceptance protocol](docs/contracts.md). Run `./scripts/test.sh core` for core checks and `./scripts/test.sh all` for the GigaBrain task package. Preserve the meaning and provenance of old evidence.
- **GigaBrain validation:** Follow the [runbook](recipes/giga-brain07/README.md) in a prepared Docker or training environment. Keep source and mounted assets unchanged. Write inputs and evidence to a fresh run directory. Confirm the contract and GPU budget before launching.

Run affected tests from the repository root. Report evidence against the exact tested source tree and environment. CPU fixtures do not establish GPU results, TARGET equivalence or formal acceptance.
