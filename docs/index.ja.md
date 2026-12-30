# ドキュメント

[English](index.md) | 日本語

ワークフロー図、インストール、最初の実行は [README](../README.ja.md) を参照してください。各ガイドページは英語で書かれています。

| ページ | 内容 |
|---|---|
| [Installation](installation.md) | Conda 環境、任意 extra（`docking`・`mapping`・`dev`）、外部ツール、`preflight` |
| [Workflow](workflow.md) | ルート A（`paths`）、ルート B（`predict`/`curate` 後に `run`：`map` → `build` → `validate`）、mdflow への受け渡し |
| [Paths of least motion](paths.md) | `paths`：各状態（R・IM・P）を拘束付き Boltz-2 と gnina で構築して反応条件と重なりで絞り込み、等価原子の対称性を考慮して基質移動が最小の経路と次点を選ぶ |
| [Atom mapping](atom_mapping.md) | `map`：`rxnmapper`・`slap`・`mcs`・`given`・`auto` と結合変化の解析 |
| [Structure prediction](structure_prediction.md) | `predict`：AF3 / Boltz の `prepare` → `run` → `collect`、起動スクリプト、AF3 設定 |
| [Receptor source modes](receptor_modes.md) | `curate`：5 つの入力モード（`af3`・`apo`・`analogue`・`homologue`・`product`）、ポケット定義、`--verify-smiles` |
| [Docking](docking.md) | `build` と `select-pose`：1 分子の R/P 配置、多分子 `assembly`、反応ドッキング（`multiseed`・`gauss`・`tether`） |
| [Single-state co-folding](solo.md) | `solo`：反応物（R）単体の複合体予測。拘束なし Boltz-2 を優先し条件を満たす候補がない場合だけ拘束付きで再予測。選んだ候補と他の拘束なし予測群との基質 RMSD 中央値が 1.0 Å 以下なら採用 |
| [Validation and handoff](validation_and_handoff.md) | `validate`、`handoff`、`add-ligand-conect`、`cofactor-state`、`check-stereo`、`mdflow-input`、`mdflow-restraints`、報告書雛形 |
| [Pair diagnostics](pair_diagnostics.md) | `pair-prepare`、`pair-search`、`build-rp`、`project-curated`、`validate-oracle` |
| [Agent skills](agent_skills.md) | Claude Code・Codex への `skills/` 導入とプラグイン読み込み |
| [Limitations](limitations.md) | 予測・ドッキング・化学検証・MD 入力作成の適用範囲と制限 |
| [Tests](testing.md) | 単体・統合テスト、`ruff` 検査、記録済み smoke テスト |
