# PairZyme：反応 SMILES から作る酵素の反応物・生成物複合体

[ドキュメント](docs/index.ja.md) | [English](README.md)

<img src="docs/figures/overview.ja.svg" alt="PairZyme のワークフロー。A（配列と反応原子から構築）：reaction.yaml から pairzyme paths（全状態で Boltz-2＋gnina、変化最小経路を選択し path1/〜path8/ を出力）または pairzyme cofold（自由→拘束 Boltz-2、一致 ≤ 1.0 Å で complex_R.pdb を出力）。B（構造と反応 SMILES から構築、pairzyme run）：map で原子対応表を作成し、predict / curate の 5 モードでポケットを用意し、build で R をドッキングして R から P を配置する。C（検証と mdflow への受け渡し）：validate で結合長・原子価・立体・重なり（> 2.0 Å、不合格は rejected）を検査し、handoff で candidate_for_review、mdflow-input で system.yaml を出力して mdflow へ渡す。" width="840">

`pairzyme` は、**反応 SMILES** とタンパク質の構造（予測構造または既存の構造）から、酵素反応の**反応物（R）**と**生成物（P）**の複合体を作り、化学構造を検証して、確認済みの複合体を mdflow の MD に渡す Python の CLI です。

R/P の組は**1 つのコマンド**で作成・検証できます。

```bash
pairzyme run -r 'CCO>>CC=O' --build-yaml build.yaml --out out_dir/
```

反応 SMILES と、受容体・ポケット・各状態のリガンド SDF を指定した build YAML から、このコマンドは次を実行します。

**原子の対応付け → ポケットへの R のドッキング → R からの P の配置 → 検証**

結果は `out_dir/`（`map/mapping.json`、`build/`、`validate/`、`REPORT.md`）に出力されます。続いて `pairzyme handoff` が、検証を通過した複合体を確認用にまとめます。MD は mdflow で実行します。

## 機能

- RXNMapper（既定）、SLAP、共通部分構造の探索、またはこれらの投票で反応の原子を対応付け、切れる結合とできる結合を列挙する（[Atom mapping](docs/atom_mapping.md)）。
- 受容体とポケットを、AF3 または Boltz の予測（[Structure prediction](docs/structure_prediction.md)）か、既存の構造から 5 つの入力モードで用意する（[Receptor source modes](docs/receptor_modes.md)）。
- Boltz-2 で配列から R を予測し、反応する原子が正しい配置にある場合だけ採用する（[Co-folding](docs/cofold.md)）。
- 状態（R・中間体・P）ごとに複合体を別々に作り、基質の動きが最も小さい組み合わせと次点を選ぶ（[Paths of Least Motion](docs/paths.md)）。
- gnina で R をドッキングし、P は再びドッキングせず、R での同じ原子の位置から配置する（[Docking](docs/docking.md)）。
- 複数の分子が関わる反応を扱う。基質が 2 つ以上の反応、補因子、水、脱離基、反応するタンパク質の残基に対応する（[States with several molecules](docs/docking.md#states-with-several-molecules)）。
- 各複合体を SMILES と照合し、原子の対応表と入力ファイルとともに確認用にまとめる（[Validation and handoff](docs/validation_and_handoff.md)）。
- 別々にドッキングした R と P の姿勢の比較や、反応座標に沿った R の射影を、診断として行う（[Pair diagnostics](docs/pair_diagnostics.md)）。
- 同梱の skill で、AI エージェントにワークフローを実行させる（[Agent skills](#agent-skills)）。

## インストール

要件：Python 3.11 以降と RDKit。ドッキングには Open Babel も必要です（RDKit と Open Babel は conda-forge から導入）。gnina、AF3 または Boltz、モデルのパラメータ、データベースは別途インストールします。

```bash
conda create -n <env_name> -c conda-forge python=3.11 pip rdkit openbabel
conda activate <env_name>
pip install -e .                       # validation and common-substructure mapping
pip install -e '.[docking,mapping]'    # Meeko for docking, RXNMapper for mapping
pairzyme preflight --mode docking    # checks Meeko, gnina and Open Babel
```

extra、preflight のモード、AF3 の設定は [docs/installation.md](docs/installation.md) にあります。

## CLI サブコマンド

| サブコマンド | 役割 | ドキュメント |
|---|---|---|
| `run` | map → build → validate を 1 つのコマンドで実行 | [workflow](docs/workflow.md) |
| `map` | 反応 SMILES からの原子の対応付けと結合の変化 | [atom mapping](docs/atom_mapping.md) |
| `predict` | AF3 / Boltz による構造予測：prepare → run → collect | [structure prediction](docs/structure_prediction.md) |
| `cofold` | 配列と反応する原子からの、Boltz-2 による反応物の複合体の予測。条件に合う構造が無いときだけ拘束をかける | [co-folding](docs/cofold.md) |
| `paths` | 配列と反応する原子からの、全状態の複合体の作成。Boltz-2 の構造とドッキングの候補から、基質の動きが最小の経路を選ぶ | [paths](docs/paths.md) |
| `curate` | 既存の構造からの受容体とポケット（`af3 / apo / analogue / homologue / product`） | [receptor modes](docs/receptor_modes.md) |
| `build` | build YAML からの R のドッキングと P の配置 | [docking](docs/docking.md) |
| `validate` | 複合体 1 つの化学構造と配置の検査。残基は `CHAIN:RESSEQ` で指定 | [validation and handoff](docs/validation_and_handoff.md) |
| `handoff` | mdflow の前に確認する、複合体 1 つの受け渡し用ファイル一式 | [validation and handoff](docs/validation_and_handoff.md) |
| `add-ligand-conect` | PDB へのリガンドの CONECT レコードの書き込み | [validation and handoff](docs/validation_and_handoff.md) |
| `preflight` | 依存関係の確認。AF3 については、設定した実行環境の中で確認 | [installation](docs/installation.md) |
| `pair-prepare` / `pair-search` | 姿勢の集合と、診断用の R/P の組み合わせ | [pair diagnostics](docs/pair_diagnostics.md) |
| `build-rp` / `project-curated` | 反応座標に沿った R → P の射影 | [pair diagnostics](docs/pair_diagnostics.md) |
| `validate-oracle` | 反応中心（反応に関わる水も含む）を QM/MM の参照構造と比較 | [pair diagnostics](docs/pair_diagnostics.md) |

すべてのオプションは `pairzyme <subcommand> --help` で表示されます。

## ドキュメント

[ドキュメントの目次](docs/index.ja.md) · [Workflow](docs/workflow.md) · [Installation](docs/installation.md) · [Limitations](docs/limitations.md) · [Tests](docs/testing.md)

## Agent Skills

`skills/` には、AI のコーディングエージェントが `pairzyme` のワークフローを実行するための Agent Skills があり、入口は `skills/pairzyme/SKILL.md` です。skill のフォルダを、Claude Code では `~/.claude/skills/` に、Codex では `~/.agents/skills/` にコピーします。`claude --plugin-dir .` で、リポジトリをローカルの Claude Code plugin として読み込むこともできます。詳細は [docs/agent_skills.md](docs/agent_skills.md) にあります。

## 次の段階：MD

`candidate_for_review` と判定された複合体が mdflow の入力になり、mdflow が MD の実行とトラジェクトリの解析を行います。

## ライセンス

MIT.
