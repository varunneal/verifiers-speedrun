# Test 2 — mock-agent LR sweep (on-box, through the agent surface)

- experiment: `experiments/test2/train.py`
- grid: [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
- n_steps: 1000   GPU: H100
- code_sha256: `a416bb9530c39a13478ba5d36296e53bb2b66ba17b0f8da13e492b778b3d051d`

**AUC over log(mult) = 14.8716**  (mean loss 2.8188, 7 points, divergence ceil 8.3178)

Baseline reference AUC = 15.02 → Δ = -0.1484 (LOWER (more LR-robust) than baseline). Any Δ beyond σ≈0.001–0.002 confirms the metric discriminates architectures.

| lr_mult | final_val_loss | clipped | training_time (s) | flags |
| --- | --- | --- | --- | --- |
| 0.1 | 2.981579399108887 | 2.9816 | 867.6184097270002 | ok |
| 0.5 | 2.7488119125366213 | 2.7488 | 857.1097866959999 | ok |
| 1.0 | 2.7483888626098634 | 2.7484 | 855.388516089 | ok |
| 2.0 | 2.7393922805786133 | 2.7394 | 856.6132518499994 | ok |
| 5.0 | 2.7698925018310545 | 2.7699 | 861.6465837949991 | ok |
| 10.0 | 2.82379035949707 | 2.8238 | 863.5998470329996 | ok |
| 20.0 | 2.919423294067383 | 2.9194 | 864.2816881990002 | ok |
