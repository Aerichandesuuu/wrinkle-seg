# Previous bounded local runtime validation

**APP_RUNTIME_VALIDATED = YES_FOR_PREVIOUS_RECORDED_CONFIGURATION. PUBLICATION_READY = NO.** The preceding RC1 final review did not run a model or rerun the golden case.

On2026-11-26, the existing Windows/Python3.10.20 environment used PyTorch2.5.1, torchvision0.20.1, CUDA12.1/cuDNN90100 and an RTX4050 Laptop GPU. The canonical U-Net and BiSeNet checkpoints loaded strictly once each; exactly100 finite frozen reference rows loaded without fitting a new distribution.

One genuine existing historical case was replayed through the actual GUI service/backend. The validation-only harness reused initialized objects to keep one checkpoint load per model. All five established artifact hashes, whole-face/ROI dictionaries and six WBAL fields matched the original exact policy:13/13 checks. This was software regression, not new accuracy/clinical evaluation.

The local-only Streamlit server returned healthy HTTP/root responses. AppTest executed the initial page and verified uploader/input modes/disabled Analyze-without-input state without inference. The owned server was stopped. Manual browser/visual QA was not performed. Private temporary face outputs were removed; no image, weight or reference value was added to the candidate.

The recorded configuration used an authorized external parser source directory. The RC1 packaging preserved that setup and the exact four-file hash guard; parser executable source/demo README are not bundled. Application Python/config/math is unchanged by final packaging. Only synthetic/static checks were rerun for this external-source packaging policy.

The result does not establish Linux/macOS/CPU, clean-install, universal-GPU, arbitrary-photo or full-retraining support. Local assets remain required. Morphometry is exploratory, WBAL relative/nonclinical, benchmark512 distinct from application1024, and YOLO preflight-only.

## RC2_GUI_VI presentation regression — 2026-11-27

The Vietnamese GUI refinement retained all scientific source/config/result bytes. After re-verifying the same historical case/expectations and canonical asset identities, exactly one additional authorized replay through the staged GUI service matched the original13/13 exact checks. Each checkpoint loaded once and each model forwarded once. No new accuracy,benchmark,clinical metric or WBAL fit was calculated.

Current UI validation:51 Python files compiled in memory,15 unit tests PASS,AppTest initial/mode/error/result scenarios PASS,zero model/network calls during UI tests. Result rendering used that replay's existing payload; three downloads kept exact bytes. Test-only uploader injection is not a native browser upload check. No new HTTP server check was run in this GUI task.

Browser visual QA was not performed:browser automation failed initialization twice (Windows helper/kernel error). AppTest is not a substitute for screenshots/manual layout review. No screenshots are fabricated. This is a local review candidate,not production-ready or publication-authorized. Prior non-portability/nonclinical limitations remain.
