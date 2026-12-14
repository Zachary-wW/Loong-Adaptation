# Skills

`skills/` is the canonical source for the project's domain skills.

| Skill | Source |
| --- | --- |
| `model-adaptation` | add-embodied-model, commit `16270e6` |
| `precision-alignment` | add-embodied-model, commit `16270e6` |
| `vla-model-eval-adapter` | add-embodied-model, commit `16270e6` |

The three LoongForge skills were copied on 2026-12-11 from:

```text
https://github.com/Zachary-wW/add-embodied-model/tree/16270e6bbea29d967740cbb2303b213e5a7201f7/plugins/add-embodied-model/skills
```

These are upstream source references. Loong-Adaptation maintains local changes. Both training skills have `rules/` and `tools/` alongside `SKILL.md`. The Eval skill consists of `SKILL.md` and documents a separate LoongForge integration. The current training Workflow runs only the adaptation and precision skills.

For frozen training tasks the [acceptance protocol](../docs/contracts.md) and the frozen task define allowed runs and required checks. Tool examples are diagnostics. Check framework paths and options against the actual LoongForge checkout.

## Codex discovery

`.agents/skills/<name>` is a symbolic link to `skills/<name>`. Codex loads project skills from `.agents/skills`, while the real files stay in `skills/`.

When updating a skill, edit `skills/<name>` directly. Do not create a second copy under `.agents/skills`.

## Validation

```sh
for name in model-adaptation precision-alignment vla-model-eval-adapter; do
  test -f "skills/$name/SKILL.md"
  test -f ".agents/skills/$name/SKILL.md"
done
```
