# Models, losses and attribution

The application uses src/models/unet.py and src/models/losses.py with the canonical Phase5 RGB1024 config. These computation sources/config remain byte-identical; the external checkpoint identity and epoch16 guard are unchanged. Weighted CE + Dice is the recorded training lineage, not a loss evaluated for new training in this release.

Historical RGB512 architectures: local U-Net, MONAI Attention U-Net, segmentation-models-pytorch DeepLabV3+/ResNet50, Transformers SegFormer-B2/MiT-B2 and pinned Swin-Unet. Config/table scope preserves their differing initialization, normalization, learning rate and pooled-BN policies. No portable training factory/queue is provided here.

References: [U-Net](https://arxiv.org/abs/1505.04597), [Attention U-Net](https://arxiv.org/abs/1804.03999), [DeepLabV3+](https://arxiv.org/abs/1802.02611), [SegFormer](https://arxiv.org/abs/2105.15203), [Swin-Unet](https://arxiv.org/abs/2105.05537), [Boundary loss](https://proceedings.mlr.press/v102/kervadec19a.html). Citation is not redistribution permission.

Swin revision46ed94d9ec114feb0fb207a7a6ca327c88742369 is referenced only; whole-project license review remains unresolved. The app's face parser uses external zllrunning source revisiond2e684cf1588b46145635e8fe7bcc29544e5537e with all four file hashes enforced. Only its MIT notice is bundled. Parser weights and the WBAL reference are separate gated assets; see assets.md.
