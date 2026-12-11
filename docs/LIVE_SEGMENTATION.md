# AneuDSAPilot Windows · live segmentation

This local research build is based on v0.0.40. Load the same preprocessed DSA
NIfTI (.nii.gz) used with v0.0.40. Press Load DSA; inference starts automatically.
There is no fixed timer or lookup of a same-named mask. A missing dependency,
inference failure, empty ROI or geometry mismatch is reported instead.

The segmentation backend can use the bundled MambaClinix nnU-Net source. It requires the original plans.json and dataset.json, and fold_0/checkpoint_best.pth for
nnUNetTrainerMambaClinix_DecoderLastBADA, 3d_fullres. It loads tensor weights
strictly, uses the trained mirroring axes and Gaussian sliding-window
aggregation, and runs on the CUDA PyTorch in the local lasso Conda environment.
It reads compatible nnU-Net dependencies from the installed nnUNeT environment.
The Windows Mamba-1 selective scan uses standard PyTorch operations. This is
not the original Linux fused CUDA kernel; small numerical differences are
possible. Do not assume equivalence to Linux cohort-level results without
comparing against the frozen Linux pipeline.

Live results are written to the directory specified by ANEUDSAPILOT_OUTPUT_DIR, or to outputs/live_segmentation by default. These outputs are separate from the historical preview archives.
The four ROI sets, downstream models, controls and CSV layout are unchanged.
Only the segmentation stage uses the new backend. Trained weights and the original training data are external dependencies and are not included.
Research use only.
