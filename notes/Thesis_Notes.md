# Causal Abstractions in LLMs: thesis notes

*Last update: 26 Dec 2026*

---

## 🎯 Project in one view

**Research question:** HyperDAS (Sun et al., 2025) finds *which tokens* and *which directions* hold a concept, but the subspace size **k is fixed by hand**. Can HyperDAS learn k itself, and can its linear features be extended with a bounded non-linear map?

| Step | Extension                                                                                                 | Status                             |
| ---- | --------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| 1    | **Learned subspace size**: Boundless DAS boundary mask inside HyperDAS (`BoundaryReflectiveIntervention`) | ✅ working; mask issue fixed        |
| 2 ⭐  | **Bounded non-linear featurizer**: invertible $f_\theta$ after R (main contribution)                      | ⚪ after Step 1 issues are resolved |
| —    | LLM phase (pretrained Llama + RAVEL, official code)                                                       | ⚪ later, needs GPU                 |
| —    | Thesis writing                                                                                            | ⚪ end                              |

**Comparison rule:** always official HyperDAS vs HyperDAS + extension, same model, task, data and seeds (one change at a time).

---

## 📌 Current status and next steps

**Meeting 8 (23 Dec) feedback**
- Work is interesting → **aim for an ICML 2027 submission**
- **YZ results look off** (HyperDAS k = 32: 0.88, 0.70) → possible bug, investigate.
- **"k < 1 = nothing here" may be wrong** → ✅ **Resolved:** ==🔴mask bug found and fixed; the claim was wrong (threshold is k ≈ 0.5, not 1).==
- After both are resolved → Extension 2.
---
## 🧩 Setup (small, controlled)

| Item | Value |
|---|---|
| Task | Hierarchical equality: WX = [W = X], YZ = [Y = Z], O = [WX = YZ] |
| Inputs | 4 objects (IDs 0–19), 20⁴ = 160,000 inputs; 20% (32,000) held out, seed 42 |
| Causal model | pyvene `CausalModel`; swap kinds: WX, YZ, both |
| Model | Tiny GPT-2 (`tiny_gpt2_equality/`), 2 blocks, d = 64, 4 attention heads, frozen; task accuracy 1.00 |
| Intervention site | Block 1 output (pyvene layer 0) |
| Metric | IIA, 2,000 held-out pairs per kind, fixed test seed |

**Known answer** (full swap of one token, notebook 1):

| | token W | token X | token Y | token Z |
|---|---|---|---|---|
| WX | 0.49 | **1.00** | 0.49 | 0.51 |
| YZ | 0.51 | 0.49 | 0.51 | **0.98** |

After block 2, all tokens are at chance.

---

## 🔬 Methods

| # | Method | Tokens | k | Notebook |
|---|---|---|---|---|
| 1 | DAS (pyvene tutorial) | set by hand (X, Z) | fixed 32 | 01 |
| 2 | HyperDAS (official parts) | learned | fixed 32 or 2 | 02 |
| 3 | Boundless DAS (pyvene) | set by hand | learned | 03 |
| 4 ⭐ | HyperDAS + boundary (mine) | learned | learned | 04 |

**Swaps**
- DAS: $h' = h_b + (h_s R_k - h_b R_k) R_k^\top$
- HyperDAS: same, with $R_c = (I - 2vv^\top)R$ per concept and example
- Mine: $h' = h_b + \big(m \odot (h_s R_c - h_b R_c)\big) R_c^\top$, mask $m$ with k = b · 64, b learned

---

## 📊 Results

### DAS (notebook 1)
IIA WX 0.99 · YZ 1.00 · both 1.00 (k = 32, tokens X / Z).

### HyperDAS, fixed k (notebook 2) — hard IIA, seeds 0 · 1 · 2

| | k = 32 | k = 2 |
|---|---|---|
| WX | .97 · .99 · .99 | .99 · .99 · 1.00 |
| YZ | .99 · **.88** · **.70** | 1.00 · 1.00 · .99 |
| both | .99 · .93 · .90 | 1.00 · 1.00 · 1.00 |
| Soft IIA | seeds 1–2 ≈ 1.00 | all 1.00 |

- k = 32: YZ seed-sensitive; hard ≪ soft (blend problem). ⚠️ Under investigation (possible bug).
- k = 2: DAS's edit gives 1.00 in all seeds. Seeds 0–1 pick DAS's tokens; seed 2 uses a crosswise W ↔ X swap plus extra base-Z edits in ~22% of examples.

### Boundless DAS (notebook 3) — one variable per run, at its token

| | Seed 0 | Seed 1 | Seed 2 | Random R |
|---|---|---|---|---|
| WX | k 3.3 · 1.00 | k 3.2 · 0.99 | k 3.3 · 0.99 | 0.50 |
| YZ | k 2.4 · 1.00 | k 4.2 · 1.00 | k 4.2 · 1.00 | 0.51 |

Each variable needs ~2–4 of 64 directions. (Uses the official mask, which has the corner issue below.)
### HyperDAS + boundary (notebook 4) — hard IIA

|           | Old mask, seeds 0 · 1 · 2 | **Fixed mask, seeds 0 · 1 · 2** | Mean old → fixed |
| --------- | ------------------------- | ------------------------------- | ---------------- |
| WX        | .96 · .98 · .99           | **.99 · 1.00 · 1.00**           | .98 → **1.00**   |
| YZ        | .95 · .99 · .98           | **.98 · 1.00 · 1.00**           | .97 → **.99**    |
| both      | .86 · .94 · .95           | **.96 · 1.00 · .99**            | .92 → **.98**    |
| k         | 2.1 · 1.1 · 1.1           | **1.8 · 0.7 · 0.9**             | 1.4 → **1.1**    |
| Soft both | .95 · .95 · .94           | **.99 · 1.00 · .99**            |                  |

- ==🔴Hard ≈ soft in all seeds (fixed mask): no blend problem.==
- Directions used: seed 0 ~2; seeds 1–2 ~1 (88% / 97% of direction 0).
- ==🟡Seeds 1–2 edit DAS's tokens; seed 0 uses crosswise tokens.==

**Controls (fixed mask):** random R at chance in all seeds (.46 · .48 · .50–.51). Untrained GPT-2 (seed 0): .47 · .51 · .50, k = 0.1 (2% of direction 0 swapped).

### Directions (notebook 4b, old mask — to re-run)
WX and YZ are swapped along almost the **same direction**: overlap 1.00 · .92 · .99 (random .32 · .22 · .22). Boundless DAS, trained separately per variable: .99 (random .35). → The GPT-2 keeps them apart by **token**, not direction. ==🔵TODO : To re-run with fixed mask.==

---
## 💡 Findings

1. **With k = 32, high IIA doesn't locate the variable.** Several token choices work (seed 0: crosswise W ↔ X 0.97, DAS's token X 0.99), and the picker routes per example (seed 2: fixed picks drop WX from 0.99 to 0.77).
2. ==🔴**A small k is what makes HyperDAS find the known answer** (k = 2: right in all seeds).==
3. **WX and YZ share one direction**, separated by token.
4. **Mask corner issue** (see below): ==🟢the official mask distorts small k==. Fixed.
5. **k < 1 doesn't mean "no variable".** Direction 0 is half swapped at k ≈ 0.5; seeds 1–2 reach IIA 1.00 with k = 0.7 / 0.9. Report the share of direction 0 next to k.

### ⚠️ Mask corner issue and fix (details: `20261226.md`)
- Official `sigmoid_boundary` is evaluated at direction indices 0, 1, 2, …, so direction 0 sits on the start edge (always ≤ 0.5) and the stop edge smears the last direction (k = 1.1 → 0.5, 0.73).
- Negligible for large k (official settings); large for k ≈ 1–2.
- **Fix:** evaluate at direction centers (`intervention_population + 0.5`). ==🟡Then b · 64 = number of swapped directions for k ≥ 1; below 1, k isn't a count (half of direction 0 at k ≈ 0.5).==
- All seeds improved: "both" mean .92 → .98.

---

## ⚙️ Settings of the extension

| Setting                | Value                                                                 | Source                  |
| ---------------------- | --------------------------------------------------------------------- | ----------------------- |
| Optimizer              | AdamW, lr 4e-5, weight decay 0.01; grad clip 4.0                      | official                |
| R                      | lr 1e-3, no weight decay                                              | official                |
| Sparsity loss          | 0 for the first half, then 0.83 → 1.5 (official `model.py` 520–525)   | official                |
| Batch / epochs / pairs | 16 / 3 / 256,000                                                      | official batch & epochs |
| b                      | lr 1e-3, no weight decay, starts 0.5 (k = 32), frozen for first third | mine                    |
| Size penalty           | 1.0 · b after warm-up                                                 | Boundless DAS           |
| Temperature            | 1 → 0.1 (tutorial 50 → 0.1 is for 4,096 dims)                         | adapted                 |
| Mask                   | evaluated at direction centres                                        | mine (fix)              |
| Test                   | hard (`bidding_argmax`), 2,000 pairs per kind                         | official                |

### Changes from the official code

| Change                                                                                   | Reason                            |
| ---------------------------------------------------------------------------------------- | --------------------------------- |
| Concepts as learned vectors (like official ablation `LlamaAblatedInterpreter`), not text | only 2 concepts                   |
| R: seeded orthogonal start                                                               | official uses `torch.empty`       |
| `rv_proj` inner size 256 (= 4d)                                                          | official 14,336 is for Llama-3-8B |
| float32                                                                                  | official default bfloat16         |
| One swap kind per batch; 256k pairs                                                      | pyvene tutorial style             |
| "Both" swaps (WX then YZ)                                                                | not in RAVEL; my addition         |
| Edit applied by forward hook on block 1                                                  | small-model setup                 |
| Mask at direction centres                                                                | corner issue at small k           |

### Failed runs (for the thesis)

| Run | Setup | Result | Lesson |
|---|---|---|---|
| 1 | 64k pairs, b lr 1e-2, no warm-up | IIA .73 / .67 / .86 | k shrank before the picker learned |
| 2 | short warm-up | soft ~.95, hard .86 / .61 / .18 | picker blended tokens |
| 3 | 256k pairs, warm-up = ⅓, b lr 1e-2 | k → 0, IIA .50 | clamp trap: below 0.001 no gradient, penalty keeps pushing |
| 4 | same, b lr 1e-3 | ✅ k ≈ 2 | current setting |

---

## ⭐ Extension 2: bounded non-linear featurizer

$$h' = f_\theta^{-1}\Big(f_\theta(h_b R_c) + m \odot \big(f_\theta(h_s R_c) - f_\theta(h_b R_c)\big)\Big) R_c^\top$$

**Decided**
- Invertible $f_\theta$ after $R_c$ (full 64 × 64); mask acts in $f_\theta$'s coordinates
- $m = 0$ → $h' = h_b$; $c = 0$ ($f_\theta$ = identity) → exactly the learned-k module

**Open**
- [ ] Architecture and bound c (coupling layers, e.g. Sutter et al., vs invertible residual maps, e.g. Kim) — still researching
- [ ] Plan: fix architecture, vary only c; untrained-GPT-2 control shows where c becomes too expressive
- [ ] Toy task where linear DAS fails (equality is solved linearly)
- [ ] One boundary per concept or shared (current: shared)

---

## 🖥️ Later: LLM phase

| Item  | Plan                                                                                                            |
| ----- | --------------------------------------------------------------------------------------------------------------- |
| Code  | official HyperDAS repo + a `BoundaryReflectSelect` option (~4 lines in `llama3/modules.py`) + boundary settings |
| Data  | RAVEL (city domain first)                                                                                       |
| Model | pretrained Llama-architecture: Llama-3-8B (paper)                                                               |
| Check | my official run vs paper numbers, then + extension                                                              |

HyperDAS needs two models in memory (target + hypernetwork).

---
## ❓ Open questions
- Does learned k make HyperDAS less seed-sensitive than k = 32?
- Why does the picker treat WX and YZ alike (seed 0, fixed mask)?
- Official uniform init of the picker's `combine` layer (`layers.py` line 392): match it or not?
