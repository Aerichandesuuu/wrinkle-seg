# Dataset acquisition and frozen splits
No images, masks, labels, downloads, split IDs or face-derived reference values are included. Dataset identifiers link face records and must not be called anonymous personal data.

## Sources and rights
Use the [official FFHQ dataset](https://github.com/NVlabs/ffhq-dataset) and [FFHQ-Wrinkle annotations](https://github.com/labhai/ffhq-wrinkle-dataset). FFHQ collection metadata/docs use BY-NC-SA4.0 and individual images have their own licenses/credits. FFHQ-Wrinkle states BY-NC-SA4.0 with paper attribution and change notices. Review purpose/noncommercial/share-alike and image attribution obligations before acquiring or distributing anything. This is not a blanket legal clearance. APPA-REAL cross-domain data and age annotations are not packaged ([official source](https://chalearnlap.cvc.uab.es/dataset/26/description/)).

## Expected local layout
```text
data/raw/ffhq_images/<ID>.png
data/raw/manual_wrinkle_masks/<ID>.png
data/raw/face_parsed_labels/<ID>.npy
data/processed/masked_face_images/<ID>.png
data/processed/manifests/supervised_baseline_manifest.csv
data/splits/{train,val,test}.csv
```
Original FFHQ RGB and manual masks are1024. Parsing arrays are512. Weak labels are not required for the1000-sample supervised baseline. The broad historic50,000-image stage is out of this preparation scope.

## Explicit preparation commands (not run by staging)
After reviewing rights/access and selecting the independent Python3.10.20 environment, run from this candidate root:
```text
python scripts/download_official_labels.py manual parsed --extract
python scripts/download_ffhq_images.py --from-manual-masks --download-metadata --download
python scripts/validate_dataset.py
python scripts/build_manifest.py
python -m src.preprocessing.create_masked_faces --dry-run
python -m src.preprocessing.create_masked_faces
python -m src.preprocessing.validate_processed_faces
```
These current interfaces perform explicit acquisition/validation only when you invoke them. URLs/access may require upstream authorization and were not download-tested here. Raw content is not rewritten by deterministic masking. Parsing labels use nearest-neighbor512→1024; retain skin1/nose10 and black outside pixels. No photometric normalization/augmentation is added.

## Frozen split and validation policy
The original supervised manifest and split IDs remain **REVIEW_REQUIRED** and are absent. Obtain the authorized exact split CSVs rather than inferring identities or regenerating a new random split. Then verify them read-only:
```text
python scripts/check_splits.py
```
Required columns: id,original_path,masked_face_path,manual_mask_path,face_parsed_path. The checker verifies800/100/100 unique IDs, zero overlaps,1000-ID union, required columns and referenced file existence. Original recorded split hashes are in results/provenance/split_identity.json; exact reproduction additionally requires those hashes. The retained create_splits source documents seed42 mechanics, but rerunning it is not recommended as a substitute for approved frozen membership. Image-level IDs provide **subject-disjoint UNVERIFIED**, not an identity-disjoint guarantee.
