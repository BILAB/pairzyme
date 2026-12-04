---
name: enzyrxpair-stage3-curated
description: >-
  Stage 3 (canonical R/P projection via `enzyrxpair build-rp`) で auto-map が拒否される multi-bond reaction (KASIII Claisen + decarb / 異 reaction class 含む multi-substrate transfer) 用に curated atom-mapped reaction SMILES と SDF-derived canonical reference PDB を生成して build-rp に通すための手順。TRIGGER when `enzyrxpair build-rp` のログに「auto-map distrusted」「sanity gate flagged」「oracle reconcile failed (no kept move)」「canonicalize_ligand_names: SDF<->reference graph match failed」のいずれかが出た時、または cqsB1 / bezA など QM/MM oracle 不在で auto-map が機構を再現できない系で R/P projection を強行したい時。SKIP for clean single-group transfer (bezA SAM transfer, cqsB4 prenyl transfer = D-P3 で自動可)。
argument-hint: "[case dir / substrate SDF / cofactor SDF / product SDF / 文献 mechanism source]"
allowed-tools: Read Grep Glob Bash
---

# enzyrxpair Stage 3 curated R/P projection

Scope: `build-rp` and `project-curated` generate reaction-coordinate starting
geometries. They do not independently dock or relax a product into a valid
bound pose. Do not hand these projections directly to MD as accepted R/P
pairs; validate each chemical state and review it through `enzyme-rx-pair`.
The projections contain no CONECT graph and remain diagnostic geometries.
`project-curated` translates one uniquely identified residue at a time;
intramolecular ring closure and ambiguous atom selections are unsupported.
The CLI rejects incomplete specifications and unresolved moves.

Goal: literature-derived chemistry を `enzyrxpair build-rp --curated-mapped-rxn ... --ref-pdb ...` の入力に変換し、auto-map の失敗系で Stage 3 を通す。

`enzyrxpair-reaction-mapping` skill の延長: あちらは auto-map 判定 + 機構選択。本 skill は機構を atom-mapped SMILES に書き下して projection を強制する後段。

## いつ使うか

| 症状 | 真因 | 本 skill で fix |
|---|---|---|
| `Error: canonicalize_ligand_names SDF<->reference graph match failed (ref_resname='...')` | build-rp が ligand canonical reference PDB を要求するが、CCD / QM-MM oracle / built_v2 のどれも対象 ligand を持たない (cqsB の典型) | §1 SDF-derived ref-PDB |
| `Error: ... ZERO resolved to PDB atoms` (= build_rp.json `resolve.n_resolved=0`) | auto-map の AAM 番号と canonicalised PDB の atom 集合が不整合 (大抵は cofactor が build's collect で drop された) | §2 AF3 CIF cofactor 復元 |
| `Error: oracle reconcile failed (no kept move or uncovered true bond)` | auto-map が QM/MM oracle の forming bond を 1 つも再現できない (= 機構不一致) | §3 curated mapped SMILES |
| `sanity gate: heavy-atom multiset NOT conserved` (B-P3 alert) | substrate/cofactor SDF と product SDF で atom 集合が合わない (cqsB1 KASIII: COMBINED product compound 3 が clean R/P 不可) | §3 curated mapped SMILES + §4 split-fragment workaround |

## §1. SDF-derived canonical reference PDB

`build-rp` の `canonicalize_ligand_names(R_complex_pdb, substrate_sdf, ref_pdb=..., ref_resname=...)` は ref_pdb に該当 resname を含み、かつ SDF と heavy-atom 接続 graph が isomorphic な atom 集合を要求する。

CCD / QM-MM oracle なしの ligand では SDF 自身から ref-PDB を auto-generate。

```python
# tools/build_ref_pdb.py  (cqs verification dir / EnzyRxPair tools 配下に置く)
from rdkit import Chem
from pathlib import Path

def sdf_to_ref_pdb(sdf_path, resname, out_pdb):
    m = Chem.MolFromMolFile(sdf_path, removeHs=False)
    elem_count = {}
    for a in m.GetAtoms():
        e = a.GetSymbol()
        elem_count[e] = elem_count.get(e, 0) + 1
        name = f"{e}{elem_count[e]}"
        info = Chem.AtomPDBResidueInfo()
        info.SetName(f" {name[:3]:<3}"[:4])
        info.SetResidueName(resname[:3])
        info.SetResidueNumber(1)
        info.SetChainId("A")
        info.SetIsHeteroAtom(True)
        a.SetMonomerInfo(info)
    Path(out_pdb).write_text(Chem.MolToPDBBlock(m))
```

per-element-indexed atom name (C1, C2, ..., N1, O1, ...) を SDF の RDKit graph 直接から書き出す。SDF と ref-PDB が同じ Mol 由来 → bond perception 完全一致 → SubstructMatch 必ず成功。

build-rp invocation:
```bash
enzyrxpair build-rp \
  --r-complex <R_complex.pdb> \
  --substrate-sdf <substrate.sdf> --cofactor-sdf <cofactor.sdf> \
  --product-substrate-sdf <prod_sub.sdf> --product-cofactor-sdf <prod_cof.sdf> \
  --ref-pdb <SDF-derived ref.pdb>   # ←§1 で生成
  --substrate-resname <RES> --cofactor-resname <RES2> \
  --out <out_dir>
```

## §2. AF3 CIF からの cofactor 復元

`enzyrxpair build` の collect step は state_composition の "substrate" として 1 ligand を選び docked complex に UNL として置く + 第 2 entity を `static_entities_kept` に保持。**3 つ目以上の non-protein entity (cqsB4 の DMA、cqsB1 の HBS) は drop される**。

AF3 raw CIF (`predict_af3/runs/<case>_<state>_seed<n>/<lowercase>/seed-<n>_sample-0/model.cif`) には LIG_B / LIG_C / MG 等として全 entity が placed されている。drop された entity を抽出して docked complex PDB に inject:

```python
from pathlib import Path
def extract_lig_from_cif(cif_path, target_n_heavy, target_resname, target_chain="X"):
    """LIG_* with target heavy-atom count → PDB HETATM lines (target_resname)."""
    text = Path(cif_path).read_text()
    comps = {}
    for ln in text.splitlines():
        if not (ln.startswith("ATOM") or ln.startswith("HETATM")): continue
        tok = ln.split()
        if len(tok) < 13: continue
        comp, elem = tok[5], tok[2]
        if comp.startswith("LIG"):
            comps.setdefault(comp, []).append((elem, tok))
    # Match by heavy count
    for c, atoms in comps.items():
        if len(atoms) == target_n_heavy:
            return _to_pdb_lines(atoms, target_resname, target_chain)
    return None
```

target_n_heavy で対象を特定 (cqsB4: DMA=14、cqsB1: HBS=7、bezA: SAM=27 / SAH=27)。

## §3. Curated atom-mapped reaction SMILES

### §3a. 単一基転移 — D-P3 自動生成

CqsB4 prenyl transfer / bezA SAM methyl transfer のような clean single-group transfer は `propose_group_transfer` (D-P3) で deterministic に atom-mapped SMILES を生成可:

```python
from enzyrxpair.aam.mcs_mapper import propose_group_transfer
from rdkit import Chem

# substrate + cofactor SMILES (RDKit canonical from SDFs)
r_smi_sub = Chem.MolToSmiles(Chem.MolFromMolFile("AO6.sdf"))      # acceptor
r_smi_cof = Chem.MolToSmiles(Chem.MolFromMolFile("DMA.sdf"))      # donor
p_smi_sub = Chem.MolToSmiles(Chem.MolFromMolFile("prenAO6.sdf"))  # product
p_smi_cof = Chem.MolToSmiles(Chem.MolFromMolFile("PPi.sdf"))      # leaving group

r_rxn = f"{r_smi_sub}.{r_smi_cof}>>{p_smi_sub}.{p_smi_cof}"
result = propose_group_transfer(r_rxn)
if result is not None:
    print("curated_mapped_rxn:", result.mapped_rxn)
```

D-P3 が refused した場合 → §3b。

### §3b. Multi-bond / multi-fragment reaction — 手 curate

KASIII Claisen+decarb のように複数結合変化 + 複数 byproduct を含む reaction は D-P3 invariant 外 (single-group transfer / connected leaving group / formula equal の不変式不成立)。

手 curate の手順:
1. 文献 mechanism (e.g. Kobayashi 2019 p.13484 for cqsB1) から forming/breaking bond リストを抽出
2. RDKit で R-side SMILES (substrate.cofactor) と P-side SMILES (product.byproduct1.byproduct2) を構築
3. atom map number を heavy atom 毎に **R↔P で一致するよう** 振る (非変化 atom は同一 map、移動 atom は同一 map)
4. SMILES に `[Atom:N]` 形式で埋め込み

例 (cqsB1 KASIII Claisen + decarb, 簡略化):
```
[CH3:1][CH:2]([OH:3])[CH2:4][C:5](=[O:6])[SH:7] .
 [CH3:8][C:9](=[O:10])[C:11]([OH:12])([CH2:13][c:14]1[cH:15][nH:16][c:17]2[cH:18][cH:19][cH:20][cH:21][c:22]12)[C:23](=[O:24])[OH:25]
>>
[CH3:1][CH:2]([OH:3])[CH2:4][C:5](=[O:6])[C:11]([OH:12])([C:9](=[O:10])[CH3:8])[CH2:13][c:14]1[cH:15][nH:16][c:17]2[cH:18][cH:19][cH:20][cH:21][c:22]12 .
 [O:24]=[C:23]=[O:25] .
 [SH:7]
```

確認（両側の構文、全重原子の一意な対応、元素と同位体の保存）:
```python
from build_curated_rxn import mode_validate
assert mode_validate(rxn_smi)
```

build-rp invocation:
```bash
enzyrxpair build-rp ... --curated-mapped-rxn "$(cat curated_rxn.txt)"
```

## §4. 機械的 fallback: project-curated (atom-name spec)

curated_mapped_rxn を書くのが困難 (e.g. cqsB1 で SDF-derived 命名と oracle 命名が不一致) な場合は `enzyrxpair project-curated --spec spec.json` (form_bonds / break_bonds / drop_atoms / rename_atoms の atom-name 直指定) でバイパス可。

spec の前提として、PDB の atom names が canonical (= D-P1 / D-P3 期待の命名) で揃っている必要あり。さもなくば §1 の SDF-derived ref-PDB で先に canonicalize (`canonicalize_ligand_names`) してから project-curated を流すこと。

## 例: 一式 (cqsB1 = §3b + §4 ハイブリッド)

bezA は §3a (D-P3) + §1 (SDF ref-PDB) で組み立て。cqsB1 は §3b (手 curate mapped rxn) + §1 + §2 (HBS 復元) のフル組み合わせ。

## 関連 skill

- `enzyrxpair-reaction-mapping` — auto-map 判定 + 機構選択 (本 skill の前段)
- `enzyrxpair-cli` — build-rp / project-curated / add-ligand-conect の CLI リファレンス
- `enzyrxpair-overview` — pipeline 全体像
