# Agent Skills

The public entrypoint is [`skills/enzy-rx-pair/SKILL.md`](../skills/enzy-rx-pair/SKILL.md). It prepares enzyme complex candidates and a reviewed handoff to `md-flow`; MD and trajectory analysis stay downstream. Existing specialist skills remain available ([`skills/README.md`](../skills/README.md)). The Python import and CLI remain `enzyrxpair`.

See [methods, primary references, and default-value rationale](../skills/enzy-rx-pair/references/methods_and_defaults.md) for the implemented settings and their limits. Reports should cite primary papers for methods used and explain setting overrides and case-specific criteria.

## Install the skills

Copy the skill folders to Codex's user directory or Claude Code's user directory, preserving their references and templates:

```bash
mkdir -p ~/.agents/skills
cp -R skills/*/ ~/.agents/skills/
mkdir -p ~/.claude/skills
cp -R skills/*/ ~/.claude/skills/
```

## Load as a plugin

Alternatively, load the repository as a local Claude Code plugin with `claude --plugin-dir .`. The root `plugin.json` supplies the portable Agent Plugins manifest for current Codex/OpenAI hosts; `.claude-plugin/plugin.json` supplies Claude Code metadata.

The wheel includes the skill bundle under `share/enzyrxpair`, and the sdist includes it under `skills/`. Copy from `<environment-prefix>/share/enzyrxpair/skills` when using a wheel. These are local review/install options; no marketplace publication is implied.

References: [official Codex skill discovery](https://learn.chatgpt.com/docs/build-skills), [OpenAI plugin packaging](https://developers.openai.com/plugins/build/plugins), and [Claude Code plugin layout](https://code.claude.com/docs/en/plugins-reference).
