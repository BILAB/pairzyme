# PairZyme ドキュメント

[README](../README.ja.md) | [English](index.md)

<img src="figures/pairzyme-overview.svg" alt="PairZyme のワークフロー" width="100%">

PairZyme は、反応 SMILES とタンパク質の構造（予測構造または既存の構造）から、酵素反応の反応物（R）と生成物（P）の複合体を作り、化学構造を検証して、確認済みの複合体を mdflow の MD に渡します。

各ページは英語で書かれています。

## はじめに

- [Installation](installation.md)：Python パッケージ、extra、外部ツール、`preflight`。
- [Workflow](workflow.md)：5 つの段階、`run` コマンドと出力。

## 段階

1. [Atom mapping](atom_mapping.md)：`map`、4 種類の mapper、結合の変化。
2. [Structure prediction](structure_prediction.md)：AF3 または Boltz による `predict`。
   反応する原子が分かっている場合：[Co-folding](cofold.md)、配列から反応物の複合体を予測する `cofold`。[Paths of Least Motion](paths.md)、全状態の複合体を作る `paths`。
3. [Receptor source modes](receptor_modes.md)：既存の構造からの `curate`。
4. [Docking](docking.md)：`build`、反応前（R）のドッキング、R に合わせた反応後（P）の配置、build YAML の設定。
5. [Validation and handoff](validation_and_handoff.md)：`validate`、`handoff`、`add-ligand-conect`、補因子の状態、MD の入力、報告書の雛形。

## 診断と参考

- [Pair diagnostics](pair_diagnostics.md)：`pair-prepare`、`pair-search`、`build-rp`、`project-curated`、`validate-oracle`。
- [Agent skills](agent_skills.md)：同梱の skill の導入と、plugin としての読み込み。
- [Limitations](limitations.md)：制限。
- [Tests](testing.md)：テストのコマンドと smoke run。
