# Causal Abstractions in LLMs

*Last update: 16 Dec 2026*

---
##### My method:

| Step | Extension                                                                                     | Role in the thesis                                      |
| ---- | --------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| 1    | **Learned subspace size**: boundary mask from Boundless DAS (Wu et al., 2023) inside HyperDAS | first, easier step ("small win first", Matej) ✅ working |
| 2    | **Non-linear featurizer**: replace / extend the linear rotation with a bounded non-linear map | ⭐ **main contribution                                   |
#### The big picture:

**Research question:** HyperDAS (Sun et al., 2025) finds *where* a concept lives in a model (which tokens) and *which directions* carry it, but the **size of the subspace (k) is fixed by hand**. Can HyperDAS **learn k by itself**, using the boundary mask from Boundless DAS (Wu et al., 2023)?

- ==🔴**Main contribution:**== go beyond HyperDAS's **linear** features (rotation R) with a ==🟢**bounded, invertible non-linear map** $f_\theta$ after R==. With no bend ($c = 0$) it is exactly the learned-k module from step 1.
- **My extension:** `BoundaryReflectiveIntervention` = official HyperDAS subspace module (ReflectSelect) + a **learned boundary b**, so k = b × hidden size is learned per run.

**Setup:** start with a **small, controlled setup** on my laptop; **scale to an LLM** if there's time and GPU access.

> **Code structure:** the extension is **one module** with the same inputs/outputs as the official one. It can be run in **two settings**:
> - **Small setting** (my startup code): tiny GPT-2, hierarchical equality, laptop, **known answer**.
> - **LLM setting** (official HyperDAS code): pretrained Llama, RAVEL, lab GPU, ==🟡**same setting as the paper**.==
>	- Scaling up will then simply be plugging my extension into the official code, without re-writing anything.

>**How I'll compare my results:** Always **official HyperDAS vs HyperDAS + boundary**, with the **same model, task, data and seeds**. That's a ==🔴controlled ablation== (change one thing, keep everything else fixed).

---

#### Status thus far (16/12/2026)

| Part    | What                                                                      | Status                                                    |
| ------- | ------------------------------------------------------------------------- | --------------------------------------------------------- |
| **A**   | Small setup: tiny GPT-2 + hierarchical equality; HyperDAS + **learned k** | 🟡 **almost done** (notebook 2 seeds + a few checks left) |
| **B** ⭐ | **Non-linear featurizer** (main contribution)                             | ⚪ **next**, must be done                                  |
| **C**   | Thesis writing                                                            | ⚪ **at the end                                            |

---

#### Part A: the small setup

##### Task: hierarchical equality

```
    W     X         Y     Z      ← inputs: 4 objects (IDs 0–19)
     \   /           \   /
      WX              YZ         ← WX = [W = X],  YZ = [Y = Z]
        \            /
              O                  ← answer: O = [WX = YZ]
```

| Item                            | Value                                                                                                             |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Objects                         | 20 (token IDs 0–19; pad ID 20)                                                                                    |
| All inputs                      | 20⁴ = 160,000                                                                                                     |
| Held out (test only)            | 20% = **32,000** inputs (`make_test_set`, seed 42)                                                                |
| Causal model                    | pyvene `CausalModel` (`build_causal_model`, seeds 42)                                                             |
| Concepts to find                | **WX** and **YZ**                                                                                                 |
| Kinds of swap                   | WX only · YZ only · both                                                                                          |
| Difference to Geiger's tutorial | tutorial holds out new objects (random vectors); here objects are fixed IDs, so new **combinations** are held out |

##### Target model: tiny GPT-2 (frozen)

| Item          | Value                                                                                      |
| ------------- | ------------------------------------------------------------------------------------------ |
| Class         | `GPT2ForSequenceClassification`                                                            |
| Size          | 2 blocks · hidden size 64 · 4 heads · 4 positions · vocab 21                               |
| Dropout       | 0 everywhere                                                                               |
| Training      | notebook 00: HF `Trainer`, lr 1e-3, batch 1024, **10 epochs** (3 only reach ~95%), seed 42 |
| Task accuracy | **1.00** on 5,160 held-out inputs                                                          |
| Saved as      | `tiny_gpt2_equality/` (**this folder IS the model**)                                       |

##### Known answer (baseline in notebook 1)

| Variable | Lives in (after block 1) | Full swap there | Other tokens | After block 2 |
|---|---|---|---|---|
| **WX** | token X | **1.00** | ≈ 0.50 | ≈ 0.50 |
| **YZ** | token Z | **0.98** | ≈ 0.50 | ≈ 0.50 |

→ All methods intervene at **block 1 output** (pyvene layer 0).

##### Methods compared

| # | Method | Finds tokens? | Subspace size k | Notebook |
|---|---|---|---|---|
| 1 | **DAS** (pyvene, tutorial) | ❌ given by hand (X, Z) | fixed, 32 each | 01 |
| 2 | **HyperDAS** (official parts) | ✅ learned | fixed, 32 | 02 |
| 3 | **Boundless DAS** (pyvene) | ❌ given by hand | ✅ learned | 03 |
| 4 | **HyperDAS + boundary** ⭐ (my extension) | ✅ learned | ✅ learned | 04 |

##### Main comparison (the core result)

> ⭐ **HyperDAS (nb 2) vs HyperDAS + boundary (nb 4)**: same model, task, training pairs (256k), settings and seeds 0, 1, 2. Only difference: ==🔴the boundary mask==.

**Metrics recorded for every run:**

| Metric                                   | What it tells                                                               |
| ---------------------------------------- | --------------------------------------------------------------------------- |
| **Hard IIA** per kind (WX, YZ, both)     | main number: official HyperDAS test (one token choice per base token)       |
| **Soft IIA** per kind                    | ==🟡does the solution only work as a blend? (hard ≪ soft = blend problem)== |
| **Learned k**                            | how many directions each run uses                                           |
| **Token choices** (tables)               | which tokens HyperDAS picks; matches DAS's location?                        |
| **Controls** (random R, untrained GPT-2) | does the method find something real? (should be ≈ 0.50)                     |

##### Results so far

**DAS (notebook 1)**
- IIA **1.00** on 12,800 test pairs (k = 32 each, shared rotation, tokens X / Z).
- ==🔴TO BE DONE : Open check: the 12,800 pairs are only **2 groups**, so at most 2 of 3 swap kinds are tested.==

**HyperDAS, k = 32 (notebook 2)**

| Run    | WX         | YZ   | both | Notes                                                                                                        |
| ------ | ---------- | ---- | ---- | ------------------------------------------------------------------------------------------------------------ |
| Seed 0 | 0.97       | 0.99 | 0.99 | WX picks: base W ← src X + base X ← src W (needs both); YZ: token Z (= DAS)                                  |
| Seed 1 | 0.99       | 0.88 | 0.93 | WX spread over base W + base X (DAS edit alone: 1.00); YZ only works as a blend (base Z ← src Z alone: 0.90) |
| Seed 2 | 🟡 running |      |      |                                                                                                              |

→ ==🟡Seed 1: hard ≪ soft for YZ = the blend problem. Official HyperDAS is seed-sensitive in hard IIA.==

**Boundless DAS (notebook 3)**

| Variable | Seed 0 | Seed 1 | Seed 2 | Random rotation (seed 0's k) |
|---|---|---|---|---|
| WX (token X) | k 3.3 · IIA 1.00 | k 3.2 · 0.99 | k 3.3 · 0.99 | 0.50 |
| YZ (token Z) | k 2.4 · IIA 1.00 | k 4.2 · 1.00 | k 4.2 · 1.00 | 0.51 |

→ ==🟡Each variable needs only **~2–4 of 64 directions**.==

**HyperDAS + boundary (notebook 4)** ⭐

| Kind | HyperDAS (notebook 2, k = 32, seed 0) | Seed 0 | Seed 1 | Seed 2 | Mean     |
| ---- | ------------------------------------- | ------ | ------ | ------ | -------- |
| WX   | 0.97                                  | 0.96   | 0.98   | 0.99   | **0.98** |
| YZ   | 0.99                                  | 0.95   | 0.99   | 0.98   | **0.97** |
| both | 0.99                                  | 0.86   | 0.94   | 0.95   | **0.92** |
| k    | 32 (fixed)                            | 2.1    | 1.1    | 1.1    | **1.4**  |

| Control (seed 0) | WX | YZ | both | k |
|---|---|---|---|---|
| Trained | 0.96 | 0.95 | 0.86 | 2.1 |
| Random R | 0.46 | 0.48 | 0.51 | 2.1 |
| Untrained GPT-2 | 0.47 | 0.51 | 0.50 | 0.1 |

→ Both controls at chance. ==🔵Seeds 1–2 find DAS's location for WX; seed 0 uses other tokens.==

**Analysis (notebook 4b)**

| Method | Seed | k (slots) | Overlap WX / YZ directions |
|---|---|---|---|
| HyperDAS + boundary | 0 / 1 / 2 | 2.1 (3) / 1.1 (2) / 1.1 (2) | 1.00 / 0.92 / 0.99 |
| Boundless DAS | 0 | WX 3.3 (4), YZ 2.4 (3) | 0.99 |

> ==🔴⭐ **Finding:** WX and YZ use (almost) the **same direction**; the model keeps them apart by **token position** (X vs Z), not by direction. Confirmed by two independent methods → a property of the GPT-2, not of the code.==

##### Failed runs [tracking for the thesis writing part]

| Run | Setup                                        | What happened                             | Lesson                                                                                           |
| --- | -------------------------------------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------ |
| 1   | 64k pairs, b lr 1e-2, no warm-up             | IIA 0.73 / 0.67 / 0.86                    | k shrank before the picker learned anything                                                      |
| 2   | short warm-up                                | soft ~0.95, hard 0.86 / 0.61 / 0.18       | picker blended tokens; hard test breaks blends                                                   |
| 3   | 256k pairs, warm-up = first third, b lr 1e-2 | k collapsed to ~0 at ~32k steps, IIA 0.50 | **==🟢clamp trap**: below 0.001 the clamp passes no gradient, the penalty keeps pushing b down== |
| 4   | same, **b lr 1e-3**                          | ✅ works, k ≈ 2                            | current setting                                                                                  |

##### Current settings of the extension

| Setting | Value | Source |
|---|---|---|
| Optimizer | AdamW, lr 4e-5, weight decay 0.01 | official |
| R | lr 1e-3, no weight decay | official |
| b (boundary) | lr 1e-3, no weight decay, starts at 0.5 (k = 32) | mine |
| Warm-up | b frozen for the first third of training | mine |
| Size penalty | 1.0 · b (after warm-up) | Boundless DAS |
| Mask temperature | 1 → 0.1 (tutorial: 50 → 0.1, too soft for 64 dims) | adapted |
| Batch / epochs / pairs | 16 / 3 / 256,000 | official batch & epochs |
| Gradient clipping | 4.0 | official |
| Sparsity loss | 0.15 → 1.5 over first half | official |
| Test | hard (`bidding_argmax`), 2,000 pairs per kind, fixed test seed | official choice method |

##### Changes that I applied from the official HyperDAS code to accommodate for my TinyGPT-2 Model size
- Small attention hypernetwork instead of a Llama-3-8B copy; concepts are learned vectors (not text).
- ==🔵R gets a seeded orthogonal start (official: `torch.empty`, never initialized).==
- `rv_proj` MLP inner size 4 × 64 (official 14,336 = Llama-3-8B's MLP).
- float32 instead of bfloat16.
- Training blocks contain one kind of swap (pyvene style); official mixes kinds in a batch.
---
#### ==🔴Part B: the non-linear featurizer (main contribution)==

**The swap from my proposal:**

| Method | Swap |
|---|---|
| HyperDAS | $h' = h_b + R^\top[\mathbb{1}_k \odot (Rh_s - Rh_b)]$ |
| Proposed | $h' = R^\top f_\theta^{-1}\big(f_\theta(Rh_b) + m \odot (f_\theta(Rh_s) - f_\theta(Rh_b))\big)$ |

**Decided:**
- [x] Non-linear map: an **invertible** $f_\theta$ **after** the rotation R
- [x] The mask m acts **after** $f_\theta$ (in feature space)
- [x] Checks: $m = 0$ gives $h' = h_b$; $c = 0$ (f = identity) gives exactly Part A

**Notes:**
- Needs a **full** R (64 × 64, as in Part A); with a 64 × 32 R, everything outside R's span would be lost.

**Open:**
- [ ] How is $f_\theta$ built and bounded by c? Coupling layers (exact inverse, any c ≥ 0) vs residual map (approximate inverse, c has a ceiling). Leaning: coupling layers
- [ ] Learned size **per concept** (as on the slide) or **one shared b** (as in the Part A code now)?
- [ ] Testbed where linear DAS fails (the tiny GPT-2 is already solved linearly)
- [ ] How to show $f_\theta$ isn't "too expressive" (Sutter et al.): controls + IIA as a function of c
---
#### Later, not confirmed: LLM phase (GPU access will be required here)
*Only after Part B works, and only once I've confirmed it's feasible.*

==🔴**Goal:** does the extension still help **at scale**, on the **paper's benchmark**?==

| Item          | Plan                                                                                                                                                                                                     |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Code          | **official HyperDAS repo**                                                                                                                                                                               |
| Change needed | add a `"BoundaryReflectSelect"` option that builds `BoundaryReflectiveIntervention` (~4 lines in `llama3/modules.py`), plus boundary settings (b lr, warm-up, penalty, temperature) in the training loop |
| Dataset       | **RAVEL** (Huang et al., 2024), city domain first: Country, Continent, Language, Latitude, Longitude, Timezone                                                                                           |
| Data steps    | download from `explanare/ravel` → official `generate_ravel_dataset` → official `filter_dataset` (keeps only facts **my model** knows)                                                                    |
| Target model  | ==🔴must be **pretrained** (RAVEL needs world knowledge)==                                                                                                                                               |
| Comparison    | official HyperDAS vs + boundary, same model / data / seeds; ==🟡plus my official run vs the paper's number as a sanity check==                                                                           |

Models available at : https://huggingface.co/models?sort=trending

| Candidate model (Llama architecture) | Size | Runs on        | Notes                                                      |
| ------------------------------------ | ---- | -------------- | ---------------------------------------------------------- |
| SmolLM2-135M                         | 135M | laptop, barely | knows only few facts?                                      |
| Llama-3.2-1B                         | 1.2B | lab GPU        | good middle ground                                         |
| Llama-3-8B (paper)                   | 8B   | big GPU (A100) | this is the model they used in the official HyperDAS paper |

> ⚠️ HyperDAS needs **2 models in memory**: target + hypernetwork (first layers of the same model).
---
##### To-do list

##### Finish Part A
- [ ] Notebook 2: **seeds 1 and 2** (~1 h each)
- [ ] **Notebook 1:** check which swap kinds the 12,800 DAS test pairs contain:
  ```python
  print([int(test_dataset[i * batch_size]["intervention_id"]) for i in range(len(test_dataset) // batch_size)])
  ```
  If a kind is missing → decide on a fix (e.g. smaller test groups) and rerun DAS
- [ ] Final comparison table: HyperDAS (3 seeds) vs HyperDAS + boundary (3 seeds), hard + soft IIA, k
##### Repo maintenance
- [x] `.gitignore`: add `checkpoints/`
- [ ] Notebook 3: `SEED` variable (Cells 3, 6b, 7); text fixes ("tho", `# Pytorch`); rerun (~4 min)
- [ ] Notebook 4: Cell 6 markdown → specific "trained together" bullets (as in nb 2, R = 64 × 64, + boundary b)
- [ ] Run Black on all files
- [ ] Optional: notebook 4b random baseline (makes the overlap numbers interpretable)

##### Documentation
- [ ] `PROGRESS.md`: fix tables (`Kind` header), DAS sentence, run 2 note ("fixed by training longer"), add nb 2 seed-sensitivity finding, tiny-Llama probe
- [ ] README: line pointing to `PROGRESS.md` and this plan
---
##### Files I have so far

| File                            | What                                                                                                                                                                                                             |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `shared.py`                     | frozen model loader, causal model, test split, split sampler, pair helpers, block sampler                                                                                                                        |
| `hyperdas_components.py`        | my extension module (`BoundaryReflectiveIntervention`) + my small re-implementation of the rest of HyperDAS (hypernetwork, token picker, swap, training, testing); supports fixed k (nb 2) and learned k (nb 4). |
| `00_train_task_model.ipynb`     | how the frozen GPT-2 was trained                                                                                                                                                                                 |
| `01_tiny_gpt2.ipynb`            | task check, full swaps (known answer), DAS                                                                                                                                                                       |
| `02_hyperdas.ipynb`             | official HyperDAS, k = 32                                                                                                                                                                                        |
| `03_boundary_mask.ipynb`        | Boundless DAS (learned k, no hypernetwork)                                                                                                                                                                       |
| `04_hyperdas_boundless.ipynb`   | HyperDAS + boundary, 3 seeds, 2 controls                                                                                                                                                                         |
| `04b_analysis_directions.ipynb` | WX vs YZ direction overlap                                                                                                                                                                                       |
| `PROGRESS.md`                   | log of everything done and tried                                                                                                                                                                                 |
| `checkpoints/`                  | trained HyperDAS / Boundless weights (not in git)                                                                                                                                                                |
| `tiny_gpt2_equality/`           | **the frozen model** (in git)                                                                                                                                                                                    |

---
##### Open questions
- How do official HyperDAS and the extension compare over 3 seeds each, hard and soft?
- Does the extension make HyperDAS **less** seed-sensitive (fewer blend-only solutions)? → possible thesis point
- Which pretrained Llama knows enough RAVEL facts to be useful?
- Commented `nn.init.uniform_` in the token picker (official `layers.py` line 392): keep off or match official?