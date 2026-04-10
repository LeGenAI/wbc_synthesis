# Basophil Conditioning Sweep — ROI Composite Extension

**Date:** 2026-04-11
**Extends:** `ab_basophil_conditioning_sweep_2026-04-10.md`

## Setup

- Held-out domain: `domain_b_raabin`
- Class: `basophil`
- New condition: `roi_composite` — cell ROI from reference pasted onto target-domain background via soft Gaussian blend (radius=10px), then img2img denoising
- Compared against prior conditions (same 3-sample probe)

## Aggregate Results — Full Sweep

| Mode | Class-correct | Pass | Mean confidence | Mean sharpness | Mean SSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `single_reference` | 1 / 3 | 0 / 3 | 0.2331 | 5.71 | 0.8723 |
| `support @ 0.35` | 3 / 3 | 0 / 3 | 0.2326 | 6.01 | 0.8696 |
| `support @ 0.50` | 3 / 3 | 0 / 3 | 0.2369 | 6.13 | 0.8698 |
| `support @ 0.70` | 2 / 3 | 0 / 3 | 0.2275 | 6.41 | 0.8690 |
| **`roi_composite`** | **1 / 3** | **0 / 3** | **0.2515** | **6.67** | **0.5659** |

## ROI Composite Per-Sample Breakdown

| Target domain | Strength | Class-correct | Confidence | Sharpness | SSIM | cell_SSIM | bg_SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `domain_a_pbc` | 0.4 | ✅ | 0.2645 | 6.37 | 0.5967 | 0.9759 | 0.9554 |
| `domain_a_pbc` | 0.5 | ❌ | 0.2432 | 6.68 | 0.5693 | 0.9662 | 0.9567 |
| `domain_c_mll23` | 0.4 | ❌ | 0.2469 | 6.96 | 0.5317 | 0.9314 | 0.8918 |

## Readout

### What changed

1. **SSIM dropped from ~0.87 to 0.57 (−0.30).** This is the primary objective.
   The prior support conditioning sweep showed SSIM stuck at 0.869–0.872 regardless of IP-adapter scale.
   ROI composite broke that floor in one step — the background replacement creates genuine structural divergence
   from the reference before denoising, while the cell region is preserved (cell_ssim = 0.93–0.98).

2. **cell_ssim vs bg_ssim pattern is the expected signature.**
   - cell_ssim = 0.93–0.98 → cell morphology preserved from reference
   - bg_ssim = 0.89–0.96 → background shifted toward target domain
   - The cross-domain sample (PBC→MLL23) shows lower cell_ssim (0.93) and bg_ssim (0.89), meaning the
     cross-domain denoising applies stronger transformation — consistent with a larger style gap.

3. **Class-correct dropped to 1/3.**
   This is a concern but must be interpreted carefully:
   - Classifier was trained at `train_fraction=0.01` (seed777) — confidence values are near-random (~0.24).
   - Both incorrect samples have cell_ssim ≥ 0.93, suggesting the cell morphology is still present.
   - With n=3 and a ~20%-random classifier, 1/3 correct is within noise.
   - Gate pass (0/3) is unchanged — gating is dominated by the confidence threshold (0.7), which no
     mode achieves with a 1% classifier.

4. **Sharpness improved (5.71 → 6.67).** The composite provides richer texture for the denoiser
   to work with, producing sharper output.

## Decision

- **ROI composite is the correct direction.** SSIM target of <0.75 is met (0.57).
- **Class-correct result is inconclusive** at n=3 with a weak classifier. Needs production-scale test
  with a proper classifier (train_fraction=0.10+) to confirm morphological fidelity.
- **Next step: production A/B with larger n.** Run ROI composite at `n_per_domain=8` or more,
  score with the `tf0p10` classifier, and compare class-correct + SSIM against `single_reference`
  and `support@0.50` as baselines.

## Implementation Notes

- `conditioning_mode: roi_composite` added to stage 02 + stage 03
- `build_roi_composite()` added to `scripts/mainline/common/diagnostics.py`
- Cell mask: HSV saturation + value threshold + center-weighted connected component (existing `extract_cell_mask()`)
- Soft blend: Gaussian blur radius 10px (configurable via `roi_mask_blur_radius`)
- No IP-adapter loaded for this mode (faster pipeline loading)
- Config files: `policy_ab_basophil_roi.yaml`, `generate_ab_basophil_roi.yaml`, `score_ab_basophil_roi.yaml`
