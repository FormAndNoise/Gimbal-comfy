# Failure Case Studies: Observed Artifacts, Hypotheses, and Remediations

This page documents four real failure modes observed during Gimbal development runs on a local RTX 3060 (12 GB VRAM). Each case separates what visibly happened (**Observation**) from proposed explanations of model internals (**Hypothesis**), what changed in the node or workflow (**Intervention**), and which inputs, settings, and outputs were compared (**Verification**).

---

## Overview

| # | Failure Mode | Working Hypothesis | Intervention |
|---|---|---|---|
| 1 | Mid-denoise SLERP produced rock spires and dark outlines | Spatial layout had already formed by Step 8 | Restrict concept SLERP to Step-0 initial noise |
| 2 | High CFG steering produced plastic skin and dark wireframe hair | High guidance drove latent values into outlier ranges for the VAE decoder | Add `GimbalLatentStabilizer` (`ψ = 0.88`, `scale_cap = 8.0`) and lower CFG |
| 3 | Direct latent analogy caused double-exposure face ghosting | Spatial latent grids encode local pixel-aligned layout, not isolated attributes | Use `GimbalCrossModalBridge`, Step-0 blends, or spatial masks |
| 4 | Unregistered keywords produced zero visible change | Missing tokens in `LATENT_SIGNATURES` returned a zero delta (`Δ = 0`) | Use registered keyword clusters and raise denoise (backlog: warn on zero match) |

---

## Case 1: Mid-Denoise Spatial SLERP (Run 4)

### Observation

During Run 4 testing of `GimbalCompass_Pro`, injecting a SLERP blend between forest and mountain latents at **Step 8 of 25** distorted scene geometry: tree branches turned into vertical rock spires, and moss patches developed hard black outlines and posterized edges.

![Mid-denoise SLERP failure: tree branches became rock spires with black outlines](../../assets/test_runs/failures_and_collisions/01_slerp_35pct_00001_.png)

### Hypothesis

This explanation is a working hypothesis inferred from the visual artifacts rather than direct internal layer probing: by Step 8 of 25, intermediate UNet feature maps appear to have already committed to coarse spatial boundaries (vertical trunks, ground cover). Applying spherical interpolation to a partially denoised latent violates the isotropic Gaussian assumptions of Step-0 noise blending, leaving the remaining denoising steps to reconcile conflicting spatial structures.

### Intervention

Moved concept SLERP blending strictly to **Step-0 initial Gaussian noise** before denoising starts, and removed the mid-denoise spatial SLERP path from `GimbalCompass_Pro`.

### Verification

Compared Step-0 noise blends at **35%**, **50%**, and **65%** ratios on the same RTX 3060 setup against the failed Step-8 run. All three Step-0 blends produced coherent forest-to-mountain hybrids without the dark boundary outlines seen in Run 4:

| Blend ratio | Observed result (Step-0 noise SLERP) |
|---|---|
| 35% | Predominantly forest with mountain terrain influence |
| 50% | Balanced forest-mountain hybrid without boundary outlines |
| 65% | Predominantly mountain with forest traces |

![Step 0 SLERP at 35% — clean blend, no artifacts](../../assets/test_runs/fresh_run6_exploration/01_slerp_noise_35pct.png)

![Step 0 SLERP at 50% — balanced coherent hybrid](../../assets/test_runs/fresh_run6_exploration/01_slerp_noise_50pct.png)

![Step 0 SLERP at 65% — mountain-dominant, clean](../../assets/test_runs/fresh_run6_exploration/01_slerp_noise_65pct.png)

**Operating guideline:** Apply `GimbalCompass_Pro` concept SLERP on Step-0 initial noise rather than mid-denoise latents.

---

## Case 2: High-CFG Variance Frying (Run 4)

### Observation

During Run 4 portrait lighting steering at **CFG 6.5–7.5** and **denoise 0.72–0.80**, skin lost fine texture and looked plastic and posterized, while hair developed hard black wireframe-like outlines. Measured latent tensor readouts during the `denoise 0.75` + `CFG 7.0` run showed peak channel values reaching **4.8σ** in chroma channels (Ch 2–3).

![High CFG variance frying: plastic skin and wireframe hair artifacts](../../assets/test_runs/failures_and_collisions/02_steered_denoise_072_00001_.png)

### Hypothesis

The measured `4.8σ` spike in latent channels is observed directly in tensor diagnostics; the causal link to the decoder is a working hypothesis. High CFG paired with latent steering appears to push channel magnitudes outside the typical range (`~±3σ`) the VAE decoder handles smoothly, leading to contrast clipping and color banding during decoding.

### Intervention

1. Inserted `GimbalLatentStabilizer` (`ψ = 0.88`, `scale_cap = 8.0`) before decoding to shrink extreme deviations toward the latent mean (`z' = μ + 0.88 · (z - μ)`).
2. Lowered refinement parameters in the canonical steering workflows to **CFG 3.5–4.5** (typically `3.8`) and **denoise 0.45–0.60**.

### Verification

Re-ran portrait and vehicle lighting steering with `GimbalCrossModalBridge` + `GimbalLatentStabilizer` (`ψ = 0.88`, `scale_cap = 8.0`) at `CFG 3.8` and `denoise 0.55` on the RTX 3060. Lighting shifted cleanly without the plastic skin or black hair outlines observed at `CFG 6.5–7.5`.

**Operating guideline:** When combining latent steering with refinement sampling, start in the tested `CFG 3.5–4.5` and `denoise 0.45–0.60` band and place `GimbalLatentStabilizer` (`ψ = 0.88`) ahead of the final sampler. Exact thresholds vary by checkpoint.

---

## Case 3: Vector Analogy Double-Exposure Bleed

### Observation

Testing direct latent vector analogy for attribute transfer (`z_out = z_C + (z_A - z_B)`, where `z_A` is Person A with glasses, `z_B` is Person A without glasses, and `z_C` is Person C without glasses) produced **double-exposure ghosting**: glasses appeared on Person C, alongside a translucent overlay of Person A's face geometry.

![Vector analogy failure: double-exposure ghosting — two faces superimposed](../../assets/test_runs/failures_and_collisions/04_analogy_spatial_direct.png)

### Hypothesis

In a spatial latent tensor (for example `128×128` for SDXL), each spatial coordinate corresponds to a region of the image. The pixel-wise difference `Δ = z_A - z_B` therefore captures all local differences between the two images—glasses, jawline, eyes, and forehead alignment—rather than an isolated semantic "glasses" vector. Adding `Δ` directly to `z_C` stamps Person A's spatial layout onto Person C.

### Intervention

Shifted attribute-transfer workflows away from raw spatial arithmetic toward:
- `GimbalCrossModalBridge` for global lighting/material guidance,
- orthonormal-locked Step-0 blending via `GimbalCompass_Pro`, or
- spatially masked deltas restricted to a tight bounding region.

### Verification

Compared the direct spatial analogy output above against an orthonormal-locked analogy run (`05_analogy_ortho_norm_locked.png`), which removed the superimposed ghost face:

![Fixed analogy with orthonormal locking — clean glasses transfer, no face bleed](../../assets/test_runs/fresh_run6_exploration/05_analogy_ortho_norm_locked.png)

**Operating guideline:** Reserve unmasked spatial latent arithmetic for globally uniform changes (lighting, color tone) rather than localized facial or object attributes.

---

## Case 4: Unregistered Keyword Zero-Delta Collapse

### Observation

Passing `'mirror polished liquid chrome'` to `GimbalCrossModalBridge` in `Keyword_Heuristics` mode at **denoise 0.38** produced three consecutive chair renders visually indistinguishable from the unsteered baseline, with no error or warning raised.

### Hypothesis (Confirmed by Code Inspection)

Inspecting `Keyword_Heuristics` confirmed that it matches tokenized words against the `LATENT_SIGNATURES` lookup dictionary. None of `'mirror'`, `'polished'`, `'liquid'`, or `'chrome'` existed as standalone keys in `LATENT_SIGNATURES`, so the node returned a zero delta tensor (`Δ = 0`) silently. At `denoise 0.38`, the unmodified latent regenerated the baseline image.

### Intervention

1. Switched the workflow prompts to registered keyword clusters (`'cool sharp crisp monochrome bright cold'` for chrome; `'warm saturated vivid dark moody fire'` for oxblood velvet).
2. Raised refinement denoise to **0.65** paired with `GimbalLatentStabilizer` (`ψ = 0.88`) so the material change took hold cleanly.
3. Logged a backlog item to emit an explicit warning when zero tokens match `LATENT_SIGNATURES`.

### Verification

Compared the unchanged `denoise 0.38` baseline against the registered-keyword runs at `denoise 0.65` for both chrome and oxblood velvet material targets on the same chair base render:

![Chrome steering result using registered keywords at denoise 0.65](../../assets/test_runs/fresh_run6_exploration/09_chair_steered_liquid_chrome.png)

![Oxblood velvet steering result using registered keywords at denoise 0.65](../../assets/test_runs/fresh_run6_exploration/09_chair_steered_oxblood_velvet.png)

**Operating guideline:** `GimbalCrossModalBridge` uses dictionary token lookup rather than open-vocabulary language understanding. Use registered terms from the [keyword signature reference](../nodes/crossmodal_bridge.md#keyword-signatures) and tune denoise around `0.60–0.65` for material swaps.

---

*Page maintained by Form & Noise · Gimbal Node Suite documentation*
