# Negative and mixed result registry

Execution integrity, scientific interpretation and operational promotion are separate fields.

| Branch | What was tested | Exact conclusion | What not to claim | Future retry boundary |
| --- | --- | --- | --- | --- |
| clDice | Weighted reference + tested soft-clDice; seed42/1024 | Test Dice0.602300 vs0.618739; thin target not met | Do not claim centerline-aware losses never work | Only separately authorized preregistered work; not current final model |
| Light augmentation | One frozen light policy; seed42/1024 | Test Dice0.614818 vs0.618739; sparse/thin worsen | Do not generalize to all augmentation | No automatic retry or canonical augmentation |
| Boundary | Frozen lambda,3 paired512 seeds | MIXED_RESULT; integrity PARTIAL; not promoted | Do not rewrite PARTIAL as PASS or call lower meanHD95 uniform boundary improvement | Only future protocol/holdout audit with separate authorization |
| Wavelet | Haar level1 signed LH/HL/HH,early-fusion U-Net,512 | MIXED_RESULT; DO_NOT_PROMOTE_WAVELET; Dice/BF1 lower | Do not say wavelets never work | Alternative representation/dual-stream only future authorized work |
| Landmark | Six fresh Manual/Landmark runs; seeds42/7/21 | Integrity PASS; NO_IMPROVEMENT; Dice improves0/3 seeds | Do not call technical geometry normalization clinical/anatomical normalization, or universally useless | No geometry retuning in final project |
| YOLO | Native Ultralytics900-image polygon round trip | PSEUDO_INSTANCE_ENCODING_NOT_READY; loader900/900; fidelity FAIL | Do not call this poor model accuracy or hardware infeasibility | True instance labels/encoding research would need separate preflight; no full train |

Boundary and Wavelet favorable mean HD95 directions are materially sensitive to the fixed empty-mask policy; keep their recorded sensitivity analyses and do not drop cases. Landmark geometry passed orientation/global dense scale/position gates but segmentation did not improve. YOLO fallback excludes1204 degenerate components/2187 pixels (0.139890%); the full native pipeline loses87448 and adds81949 pixels, so tiny exclusion alone does not explain fidelity failure. No negative branch was inserted into the application path.

Canonical evidence: the corresponding final phase/ablation/preflight reports and completion/result JSONs in the experiment matrix. Historical invalid Phase7 attempt is separately superseded and must not replace corrected Phase7 results.
