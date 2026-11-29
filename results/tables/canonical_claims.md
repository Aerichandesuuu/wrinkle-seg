# Các claim được phép dùng

| claim_id | approved_claim | limitation |
| --- | --- | --- |
| C_DATA_01 | Project sử dụng1000 ảnh supervised với split800/100/100, seed 42. | Image-level; subject-disjoint unverified |
| C_LOSS_01 | Weighted CE+Dice được chọn bằng validation và giữ làm canonical final loss. | Not a claim that imbalance was solved |
| C_LOSS_02 | Weighted loss thắng global test Dice ở3/3 paired seed đã thử. | n3 descriptive; sparse/P/R tradeoffs remain |
| C_ARCH_01 | U-Net có validation Dice cao nhất theo frozen primary rule trong benchmark năm kiến trúc. | Practical comparison with differing pretraining, not universal superiority |
| C_ARCH_02 | SegFormer-B2 có boundary metrics tốt hơn trong một số so sánh đã ghi nhận, nhưng không phải primary winner. | Only two architectures have three seeds; do not choose winner using test |
| C_BOUND_01 | Boundary Loss cho MIXED_RESULT; integrity lịch sử vẫn PARTIAL và không được promote. | Pre-freeze byte-open deviation; HD95 empty-mask sensitivity |
| C_WAVE_01 | Tested Haar signed early-fusion không được promote; mô tả khoa học giữ MIXED_RESULT. | Not evidence against all Wavelet methods; HD95 empty-case-sensitive |
| C_LANDMARK_01 | Landmark normalization không cải thiện segmentation dưới frozen protocol đã thử. | Geometry technical normalization is not clinical/anatomical normalization |
| C_MORPH_01 | Area, density và skeleton length bảo toàn thứ hạng tốt hơn thickness/tiny fragments trong Phase 9. | Exploratory pixel descriptors; correlation is not agreement/clinical validation |
| C_WBAL_01 | WBAL là phân mức tương đối dựa trên percentile của hai đặc trưng model-predicted đã freeze. | Not age, clinical severity, diagnosis, Glogau, Lemperle or WSRS |
| C_YOLO_01 | YOLO full training bị chặn do annotation-fidelity failure, không phải do accuracy hoặc hardware failure. | Secondary instance candidate; semantic GT converted to pseudo-instances |
| C_APP_01 | Ứng dụng giữ Phase 5 U-Net 1024 seed 42 epoch 16; benchmark winner 512 không tự thay checkpoint GUI. | No recalibration or current inference rerun |
| C_CLIN_01 | Clinical evaluation NOT AVAILABLE vì thiếu expert clinical ground truth. | No fabricated clinical MAE/QWK |
| C_STATS_01 | Mean và sample SD qua 3 seed chỉ là mô tả các run đã quan sát. | No significance, confidence interval or population superiority claim |
| C_NEG_01 | Tested clDice và light augmentation không được promote; negative outcome vẫn là nghiên cứu hợp lệ. | Limited tested configurations; invalid Phase 7 attempt kept separate |

**Diễn giải:** Claims trace to frozen evidence

**Giới hạn:** Wording must retain scope/limitations

CSV giữ độ chính xác nguồn; định dạng số ở đây chỉ phục vụ trình bày.

- `outputs/project_technical_freeze/PROJECT_FINAL_STATE.json` — `$.dataset,$.split`.
- `outputs/phase05_loss_ablation/full/weighted_ce_dice/training_summary.json` — `$.best_epoch,$.best_validation_dice`.
- `outputs/phase06_multiseed/comparisons/multiseed_summary.json` — `$.methods,$.weighted_dice_wins`.
- `outputs/architecture_benchmark/summaries/master_results.json` — `$.stage_a_validation_ranking,$.validation_winner`.
- `outputs/architecture_benchmark/summaries/master_results.json` — `$.test_multiseed`.
- `outputs/boundary_loss_ablation/summaries/boundary_loss_results.json` — `$.status,$.interpretation,$.aggregate`.
- `outputs/wavelet_frequency_ablation/wavelet_ablation_results.json` — `$.analysis`.
- `outputs/landmark_roi_ablation/landmark_roi_ablation_results.json` — `$.interpretation,$.paired_seed_table`.
- `outputs/phase09_morphometry/feature_error_metrics.csv` — `rows area,density,skeleton_length,median_thickness,tiny_fragment_count`.
- `outputs/project_technical_freeze/PROJECT_FINAL_STATE.json` — `$.WBAL`.
- `outputs/yolov8x_seg_preflight/completion.json` — `$.reason,$.hardware,$.full_epochs_started`.
- `outputs/project_technical_freeze/PROJECT_FINAL_STATE.json` — `$.canonical_model,$.GUI`.
- `outputs/project_technical_freeze/PROJECT_FINAL_STATE.json` — `$.clinical_readiness`.
- `docs/final_state/report_claim_checklist.md` — `Statistical claim boundaries`.
- `docs/final_state/negative_results.md` — `clDice/light augmentation`.
