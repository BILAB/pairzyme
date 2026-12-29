# PairZyme

[![License](https://img.shields.io/github/license/BILAB/pairzyme)](https://github.com/BILAB/pairzyme/blob/main/LICENSE) [![Release](https://img.shields.io/github/v/release/BILAB/pairzyme)](https://github.com/BILAB/pairzyme/releases/latest) [![CI](https://img.shields.io/github/actions/workflow/status/BILAB/pairzyme/ci.yml?branch=main)](https://github.com/BILAB/pairzyme/actions/workflows/ci.yml)

[English](README.md) | 日本語

**PairZyme**（`pairzyme`）は、タンパク質配列と状態ごとの反応原子定義（`paths`・`cofold`）、または立体構造と反応 SMILES（`run`）から、反応物（R）・中間体（IM）・生成物（P）の酵素複合体候補を構築し、リガンド化学構造の検証と [mdflow](https://github.com/BILAB/mdflow) 用 MD 入力の作成を行う Python CLI パッケージです。

<img src="docs/figures/overview.ja.svg" alt="PairZyme のワークフロー。A（配列と反応原子から構築）：reaction.yaml から pairzyme paths（全状態の複合体候補を Boltz-2 と gnina で作り、状態間で基質の移動が最小の経路を選んで path1/〜path8/ に出力）または pairzyme cofold（まず拘束なしで Boltz-2 予測を行い、反応条件を満たす候補がない場合だけ拘束付きで再予測。選んだ候補と他の拘束なし予測群との基質 RMSD 中央値が 1.0 Å 以下なら complex_R.pdb を出力）を実行する。B（構造と反応 SMILES から構築）：必要に応じて predict で構造予測し curate の 5 モードで受容体とポケットを用意したのち、pairzyme run が map・build（R ドッキングと R からの P 配置）・validate を連結実行する。C（検証と mdflow への受け渡し）：validate で結合長・原子価・立体化学・原子の重なり（通常 2.0 Å 以下、金属–配位原子 1.7 Å 以下を重なりと判定。いずれかの検査に不合格なら終了コード 1）を検査し、handoff で合格構造に candidate_for_review を付けてまとめ、mdflow-input で system.yaml を出力して mdflow へ渡す。" width="840">

## クイックスタート

### 1. インストール

要件：Python 3.11 以降と RDKit、ドッキング利用時は Open Babel（いずれも `conda-forge` から導入）。外部ツール（`gnina`、AF3、Boltz-2 / `boltz_restr`）とデータベースは別途用意します。詳細は [Installation](docs/installation.md) を参照してください。

```bash
conda create -n pairzyme -c conda-forge python=3.11 pip rdkit openbabel
conda activate pairzyme
pip install -e .                       # 検証と MCS 原子対応付け
pip install -e '.[docking,mapping]'    # gnina 用の Meeko と RXNMapper を追加
pairzyme preflight --mode existing                     # ドッキング時は --mode docking
pairzyme preflight --mode af3 --run-config af3.yaml    # AF3 の実行環境・モデル・DB を確認
```

### 2. 原子対応付けの動作確認

外部バイナリを使わずに数秒で動作を確認できます。

```bash
pairzyme map -r 'CCO>>CC=O' --mapper mcs
```

### 3. 入力に応じたルートの選択

| 開始条件 | コマンド | ガイド（英語） |
|---|---|---|
| 配列＋反応原子が既知（全状態：R・IM・P） | `pairzyme paths` | [Paths of least motion](docs/paths.md) |
| 配列＋反応原子が既知（反応物 R のみ） | `pairzyme cofold` | [Co-folding](docs/cofold.md) |
| 既存 PDB/CIF（結晶・AF3・Boltz・ホモログ・生成物） | `curate` → `run` | [Receptor source modes](docs/receptor_modes.md)、[Docking](docs/docking.md) |
| 配列から AF3 / Boltz で構造予測したのちドッキング | `predict` → `run` | [Structure prediction](docs/structure_prediction.md)、[Workflow](docs/workflow.md) |
| 既存複合体の化学検証と mdflow 入力の作成 | `validate` → `handoff` → `mdflow-input` | [Validation and handoff](docs/validation_and_handoff.md) |

受容体と build YAML を用意済みなら、`run` で原子対応付け・R ドッキング・R からの P 配置・化学検証を 1 コマンドで実行できます。

```bash
pairzyme run -r 'CCO>>CC=O' --build-yaml build.yaml --out out_dir/
```

## 主な機能

- 拘束付き Boltz-2 構造と gnina ポーズから反応の全状態（R・中間体・P）を構築し、基質の動きが最小の経路と次点候補を選ぶ（[Paths of least motion](docs/paths.md)）。
- 配列から Boltz-2 で反応物複合体を予測し、反応の距離・角度条件を満たし、拘束なし予測群との基質 RMSD 中央値が 1.0 Å 以内の構造だけを採用する（[Co-folding](docs/cofold.md)）。
- RXNMapper（既定）、SLAP、最大共通部分構造（`mcs`）、または複数手法の投票（`auto`）で反応原子の対応と結合変化を求める（[Atom mapping](docs/atom_mapping.md)）。
- AF3 / Boltz で予測した構造（[Structure prediction](docs/structure_prediction.md)）や既存の PDB/CIF を入力とし、構造の出所に応じた `curate` の 5 つのモードで受容体とポケットを用意する（[Receptor source modes](docs/receptor_modes.md)）。
- gnina で R をドッキングし、P は再ドッキングせず共通原子の位置から配置する（`tether` モードは各状態を独立にドッキング）。基質が 2 つ以上の反応、補因子、水、反応するタンパク質残基にも対応する（[Docking](docs/docking.md)）。
- 結合長と原子の重なりを検証し、原子価と 3D 立体化学を明示的な SMILES と照合する。確認用の候補パッケージ（`handoff`）と `mdflow` 用の入力・拘束ファイルも出力する（[Validation and handoff](docs/validation_and_handoff.md)）。
- 独立にドッキングした R/P ポーズの比較、R の構造から反応座標に沿って P 候補を作る射影、候補 R/P の組と QM/MM 参照構造の比較を診断として行う（[Pair diagnostics](docs/pair_diagnostics.md)）。
- 同梱の Agent Skills を使って AI コーディングエージェントから一連のワークフローを実行できる（[Agent skills](docs/agent_skills.md)）。

ドキュメント全ページの一覧は [docs/index.ja.md](docs/index.ja.md) にあります。

## CLI サブコマンド

| サブコマンド | 役割 | ガイド（英語） |
|---|---|---|
| `paths` | 全状態（R・IM・P）を Boltz-2 と gnina で構築し、状態間で基質の移動が最小の経路を選択 | [paths](docs/paths.md) |
| `cofold` | 配列から Boltz-2 で反応物複合体を予測し、反応の距離・角度条件と拘束なし予測群との一致度を確認 | [co-folding](docs/cofold.md) |
| `run` | `map` → `build` → `validate` を 1 コマンドで実行 | [workflow](docs/workflow.md) |
| `map` | 反応 SMILES から原子対応表と結合変化を出力 | [atom mapping](docs/atom_mapping.md) |
| `predict` | AF3 / Boltz 構造予測（`prepare` → `run` → `collect`） | [structure prediction](docs/structure_prediction.md) |
| `curate` | 5 モード（`af3 / apo / analogue / homologue / product`）から `receptor.pdb`・`stripped.pdb`・`pocket.json` を作成 | [receptor modes](docs/receptor_modes.md) |
| `build` | build YAML から R をドッキングし P を配置（1 分子・多分子対応） | [docking](docs/docking.md) |
| `select-pose` | 複数シードポーズを反応距離と攻撃角で選別して複合体を出力 | [docking](docs/docking.md) |
| `validate` | 結合長・原子価・3D 立体化学・重なりを検査（`CHAIN:RESSEQ` 指定対応） | [validation and handoff](docs/validation_and_handoff.md) |
| `handoff` | 検証済み複合体・原子対応表・ハッシュ・入力原本を確認用にまとめる | [validation and handoff](docs/validation_and_handoff.md) |
| `mdflow-input` | `complex_md.pdb`・`system.yaml` を出力し、`--parameterize` 指定時は成分パラメータも作成 | [validation and handoff](docs/validation_and_handoff.md) |
| `mdflow-restraints` | 拘束対象の原子をトポロジーの残基番号に対応付け、`system.yaml` の距離拘束を更新 | [validation and handoff](docs/validation_and_handoff.md) |
| `add-ligand-conect` | SMILES に基づきリガンドの CONECT 結合次数と形式電荷を PDB へ記録 | [validation and handoff](docs/validation_and_handoff.md) |
| `cofactor-state` / `check-stereo` | 補因子残基を指定 SMILES の化学状態へ変換、または 3D 立体化学を検査 | [validation and handoff](docs/validation_and_handoff.md) |
| `preflight` | Python 依存関係・外部ツール・AF3 設定を確認 | [installation](docs/installation.md) |
| `pair-prepare` / `pair-search` | ポーズ集合の作成と診断用 R/P ペアの順位付け | [pair diagnostics](docs/pair_diagnostics.md) |
| `build-rp` / `project-curated` | R の構造から反応座標に沿って診断用の P 候補を生成 | [pair diagnostics](docs/pair_diagnostics.md) |
| `validate-oracle` | 候補 R/P 構造を QM/MM 参照構造と比較 | [pair diagnostics](docs/pair_diagnostics.md) |

各サブコマンドの全オプションは `pairzyme <subcommand> --help` で確認できます。

## Agent skills

`skills/` に Claude Code や Codex から `pairzyme` を実行するための Agent Skills を同梱しています（入口：[`skills/pairzyme/SKILL.md`](skills/pairzyme/SKILL.md)）。各スキルフォルダを `~/.claude/skills/` または `~/.agents/skills/` へコピーするか、`claude --plugin-dir .` で直接読み込みます。詳細は [docs/agent_skills.md](docs/agent_skills.md) を参照してください。

## ライセンス

MIT ライセンスの下で配布しています。
