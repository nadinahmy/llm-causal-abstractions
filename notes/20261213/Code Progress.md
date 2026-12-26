Log #1

---
- Includes what I did so far, what I tried, what didn't work, and the main results.
## Setup

- **Task:** hierarchical equality. Inputs are four objects W, X, Y, Z (20 possible objects). The output is `[WX = YZ]`, where `WX = [W = X]` and `YZ = [Y = Z]`. That gives 160,000 inputs; 20% are held out as test inputs and never used for training.
- **Causal model:** built with pyvene's `CausalModel`. Counterfactual pairs swap WX, YZ, or both.
- **Neural model:** a tiny GPT-2 trained from scratch (2 blocks, 64 dims, 4 heads). Test accuracy on the task is 1.00. It stays ==🔵frozen in all experiments==.
- **Intervention site:** output of block 1 (pyvene layer 0).
- **Metric:** interchange intervention accuracy (IIA).
- **Shared code:** `shared.py` (model loading, causal model, train/test split, samplers) and `hyperdas_components.py` (the different HyperDAS components).

## Notebook 1: tiny GPT-2 and DAS

**Where do the variables live?** Full swaps of one token at a time, after block 1:

| Swap    | token W | token X  | token Y | token Z  |
| ------- | ------- | -------- | ------- | -------- |
| WX swap | 0.49    | **1.00** | 0.49    | 0.51     |
| YZ swap | 0.51    | 0.49     | 0.51    | **0.98** |

- WX lives in token X, YZ in token Z.
- After block 2, every token is at chance (~0.49), so ==🔴block 1's output is the place to look==.

Main result using DAS at block 1's output with one shared rotation (pyvene `RotatedSpaceIntervention`, two linked interventions, as in the tutorial): WX at token X in rotated dims 0–31, YZ at token Z in dims 32–63 (k = 32 each, set by hand). Trained on mixed WX / YZ / both swaps. ==🟢**Test IIA 1.00** on 12,800 mixed test pairs.==

## Notebook 2: HyperDAS

HyperDAS on the same model, following the official code (Sun et al., 2025) as closely as possible. The model has to find the token positions by itself.

#1) What I kept from the official code:
- ReflectSelect subspace module (Householder reflection of a shared R per concept).
- Token picker (`InterpreterUnembedCrossAttention`, including rotary positions)
- Bidding argmax for hard choices
- AdamW with lr 4e-5 / weight decay 0.01, R with its own lr 1e-3 and no weight decay, batch 16, 3 epochs, gradient clipping 4.0, and the sparsity loss schedule 0.15 → 1.5.

#2) ==🔴What I had to change for a 64-dim model:==
- The hypernetwork is a small attention module (concept embedding, then read base, then read source, then MLP) instead of a copy of Llama-3-8B.
- Concepts are learned vectors (WX = 0, YZ = 1) instead of text instructions.
- R starts as a seeded orthogonal matrix (==🟡the official code creates it with `torch.empty` and never initializes it==).
- The `rv_proj` MLP is smaller (intermediate size 4 × 64).
- The edit is applied with a forward hook on block 1.
- "Both" swaps (WX and YZ at once) are my addition. RAVEL only edits one concept at a time. I apply the WX swap first, then the YZ swap.
- Training uses 256,000 pairs instead of ~1.28M, one kind of swap per batch (as in the pyvene tutorial).

**Result:** IIA WX 0.97, YZ 0.99, both 0.99 (3 runs, identical).

#### Important note:
- ==🟢Wanted to test if the location HyperDAS is the only one that works==
- Found out that the token picker's choice is not unique
-  For WX, the picker's own choice gives 1.00, but DAS's choice (base X ← source X) also gives 0.99
- For YZ, token Z alone gives 1.00, token Y alone gives 0.50.
- Basically, we can say that ==🔴HyperDAS finds _a_ working location, not necessarily _the_ location.==

## Notebook 3: Boundless DAS

- pyvene's `BoundlessRotatedSpaceIntervention`: a learned 64 × 64 rotation plus one learned boundary b. The first b × 64 rotated dims are swapped, so the ==🔴subspace size k = b × 64 is learned==. One variable per run, at its token.
- Settings follow the pyvene tutorial: Adam (rotation lr 1e-3, boundary lr 1e-2), linear warm-up, loss = cross-entropy + 1.0 · b, 3 epochs, batch 256.
**What didn't work first:** the tutorial anneals the temperature from 50 to 0.1. ==🟡That is meant for 4,096 dims. With 64 dims the mask stayed too soft and k grew to 64. Annealing from 1 to 0.1 fixed it.==

|Variable|DAS|Seed 0|Seed 1|Seed 2|Random rotation|
|---|---|---|---|---|---|
|WX (token X)|k = 32 · 1.00|k = 3.3 · 1.00|k = 3.2 · 0.99|k = 3.3 · 0.99|0.50|
|YZ (token Z)|k = 32 · 1.00|k = 2.4 · 1.00|k = 4.2 · 1.00|k = 4.2 · 1.00|0.51|

==🔵Each variable needs only 2–4 of the 64 dims, 8–13× less than the hand-picked k = 32. With a random rotation and the same k, IIA drops to chance.==

**Paper vs code:**
- The Boundless DAS paper (Wu et al., 2023, Eq. 3) gives each variable its own interval [b_j, b_{j+1}] inside one shared rotation, so the subspaces are disjoint.
- In their experiments they force all intervals to have the same size.
- ==🔴Pyvene's implementation (v0.1.8) has a single boundary and the interval always starts at 0, so one intervention handles one variable. I follow the pyvene implementation.==

## Notebook 4: HyperDAS + learned subspace size (extension 1)

The idea: HyperDAS fixes the subspace size by hand (128 of 4,096 in the paper, 32 of 64 in notebook 2). I add Boundless DAS's boundary mask to the ==🟡ReflectSelect module== so the size is learned.

==🔴**The change applied:**==
- I subclass `ReflectiveLowRankRotatedSpaceIntervention`, make R's dimensions 64 × 64, and add the Boundless parameters (`intervention_boundaries`, `temperature`, `intervention_population`) with the same naming conventions used in pyvene's source code.
- In `forward`, everything up to the rotation is the official code. Only the swap changes:
	- Official: $h' = h_{base} + R_c\,(R_c^\top h_{src} - R_c^\top h_{base})$
	- Mine: $h' = h_{base} + R_c\,\big(\mathbf{m} \odot (R_c^\top h_{src} - R_c^\top h_{base})\big)$, with $\mathbf{m}$ the boundary mask

- Training: b starts at 0.5 (k = 32), has its own lr, is frozen for the first third of training, then the penalty 1.0 · b pushes it down. Temperature goes from 1 to 0.1. Everything else is the official HyperDAS setup.

### What I tried before it worked

| Run | Change                                       | What happened                                                                                                                                                                                                                                                                                     |
| --- | -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | 64k pairs, b lr 1e-2, no warm-up             | k shrank before the token picker had learned anything. IIA 0.73 / 0.67 / 0.86                                                                                                                                                                                                                     |
| 2   | Short warm-up (b frozen at first)            | Soft IIA ~0.95, but hard IIA 0.86 / 0.61 / 0.18. ==🟢The picker blended several source tokens instead of choosing one, and blends fail when the choice is made hard at test time. Fixed in run 3 by training longer (256k pairs, warm-up = first third); the sparsity loss itself is unchanged.== |
| 3   | 256k pairs, warm-up = first third, b lr 1e-2 | Went well until k ≈ 2.5, then k collapsed to ~0 and IIA dropped to 0.50.                                                                                                                                                                                                                          |
| 4   | Same as 3, b lr 1e-3                         | Worked. k settled around 2.                                                                                                                                                                                                                                                                       |

### Results (3 seeds)

| Kind | HyperDAS (notebook 2, k = 32) | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|---|
| WX | 0.97 | 0.96 | 0.98 | 0.99 | 0.98 |
| YZ | 0.99 | 0.95 | 0.99 | 0.98 | 0.97 |
| both | 0.99 | 0.86 | 0.94 | 0.95 | 0.92 |
| k | 32 (fixed) | 2.1 | 1.1 | 1.1 | 1.4 |
==🔴The learned size is 1–2 dims, about 15–30× smaller than the fixed 32, with single-variable IIA close to plain HyperDAS==. ==🟡WX and YZ are true/false variables, so one direction is in principle enough to store each.==
- Seeds 1 and 2 found DAS's location for WX (base X ← source X). ==🔵Seed 0 used other positions (base X ← source Y, base Y ← source X) and is the weakest of the three==.
### Control Experiments (run with seed 0)

| Kind | Trained | Random rotation | Untrained GPT-2 |
|---|---|---|---|
| WX | 0.96 | 0.46 | 0.47 |
| YZ | 0.95 | 0.48 | 0.51 |
| both | 0.86 | 0.51 | 0.50 |
| k | 2.1 | 2.1 | 0.1 |
- **Random rotation:** same trained hypernetwork, picker and b, but R replaced by a random rotation. IIA drops to chance, so ==🟣the learned R is what makes the swap work.==
- **Untrained GPT-2:** the whole pipeline trained on a GPT-2 with random weights. The training loss stayed at ~0.69 (chance for two classes) the whole time, even with k = 32 during warm-up, and k shrank to ~0 afterwards. ==🔴The method doesn't find variables in a model that never learned the task.== The learned k also works as a signal: ~1–2 when there is a variable, ~0 when there isn't.

### Analysis: where do WX and YZ live?

**Directions.** For each "both" test pair I compared the directions WX swaps (the first ⌈k⌉ columns of R_WX) with the directions YZ swaps (first ⌈k⌉ columns of R_YZ). Overlap is the largest cosine between the two sets (0 = separate, 1 = same).

|Seed|Overlap WX/YZ|Random baseline|
|---|---|---|
|0|1.00|0.32|
|1|0.92|0.22|
|2|0.99|0.22|

WX and YZ are edited along almost the same direction. The per-concept reflection could separate them but doesn't. ==🔴The two variables are kept apart by the token that gets edited, not by the direction.==
- One possible reason: the transformer uses the same weights at every position, so "is this token equal to the previous one?" at token X (WX) and at token Z (YZ) may well end up in the same direction.
**Cross-check.** To make sure the shared direction isn't an artifact of my code, I'm comparing the rotations that Boundless DAS (notebook 3) learns for WX and for YZ in two separate runs, with no hypernetwork involved. 
	- Result: overlap 0.99 (vs 0.35 random). Boundless DAS, trained separately for WX at token X and YZ at token Z with its own rotation each time, finds the same direction. So the shared direction is a property of the GPT-2, not of my code.
## Code changes worth knowing
- The mask at slot 0 is always 0.5 (sigmoid(0)), because pyvene starts the interval exactly at 0. Inherited from pyvene.
- The size penalty uses the raw b, not the clamped one. That's what caused the collapse in run 3. With lr 1e-3 it hasn't been a problem.
- The official uniform init of the picker's `combine` layer is not used yet. Still to check against `layers.py`.
## Open question
- One boundary per concept, or the paper's disjoint intervals: would that change anything here, given that the two variables already share a direction?
## Next steps
1. Tiny Llama: same task and sizes, Llama classes instead of GPT-2. Only the architecture changes.
2. Pretrained Llama-architecture model: check RAVEL behaviour on SmolLM2, then run the official HyperDAS pipeline on it unchanged, then add my module. Probably needs a lab GPU.
3. Extension 2: non-linear featurizer. First find a setting where linear DAS fails. The featurizer needs limits (Sutter et al., 2025), and the untrained-model control is required.