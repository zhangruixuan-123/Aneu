# Third-party source modifications

This directory includes the MambaClinix fork of nnU-Net. Original license and
copyright notices remain in place. See [LICENSE](LICENSE).

This distribution removes explanatory comments and docstrings in portions of
the bundled source and replaces workstation-specific paths with configurable
locations or neutral examples. The following files differ from the local
MambaClinix source snapshot used to prepare this repository, before adding
the notices themselves. This is not a comprehensive upstream nnU-Net history.

| Modified file | Release-specific path change |
| --- | --- |
| nnunetv2/batch_running/benchmarking/generate_benchmarking_commands.py | Yes |
| nnunetv2/batch_running/benchmarking/summarize_benchmark_results.py | No |
| nnunetv2/batch_running/collect_results_custom_Decathlon.py | No |
| nnunetv2/batch_running/generate_lsf_runs_customDecathlon.py | Yes |
| nnunetv2/batch_running/release_trainings/nnunetv2_v1/collect_results.py | No |
| nnunetv2/batch_running/release_trainings/nnunetv2_v1/generate_lsf_commands.py | Yes |
| nnunetv2/configuration.py | No |
| nnunetv2/dataset_conversion/convert_MSD_dataset.py | Yes |
| nnunetv2/dataset_conversion/convert_raw_dataset_from_old_nnunet_format.py | No |
| nnunetv2/dataset_conversion/Dataset027_ACDC.py | No |
| nnunetv2/dataset_conversion/Dataset073_Fluo_C3DH_A549_SIM.py | Yes |
| nnunetv2/dataset_conversion/Dataset114_MNMs.py | No |
| nnunetv2/dataset_conversion/Dataset115_EMIDEC.py | No |
| nnunetv2/dataset_conversion/Dataset120_RoadSegmentation.py | Yes |
| nnunetv2/dataset_conversion/Dataset137_BraTS21.py | Yes |
| nnunetv2/dataset_conversion/Dataset218_Amos2022_task1.py | No |
| nnunetv2/dataset_conversion/Dataset219_Amos2022_task2.py | No |
| nnunetv2/dataset_conversion/Dataset220_KiTS2023.py | No |
| nnunetv2/dataset_conversion/Dataset221_AutoPETII_2023.py | Yes |
| nnunetv2/dataset_conversion/Dataset988_dummyDataset4.py | No |
| nnunetv2/dataset_conversion/datasets_for_integration_tests/Dataset996_IntegrationTest_Hippocampus_regions_ignore.py | No |
| nnunetv2/dataset_conversion/datasets_for_integration_tests/Dataset997_IntegrationTest_Hippocampus_regions.py | No |
| nnunetv2/dataset_conversion/datasets_for_integration_tests/Dataset998_IntegrationTest_Hippocampus_ignore.py | No |
| nnunetv2/dataset_conversion/generate_dataset_json.py | No |
| nnunetv2/ensembling/ensemble.py | No |
| nnunetv2/evaluation/accumulate_cv_results.py | No |
| nnunetv2/evaluation/evaluate_predictions.py | Yes |
| nnunetv2/evaluation/find_best_configuration.py | No |
| nnunetv2/experiment_planning/dataset_fingerprint/fingerprint_extractor.py | No |
| nnunetv2/experiment_planning/experiment_planners/default_experiment_planner.py | No |
| nnunetv2/experiment_planning/experiment_planners/network_topology.py | No |
| nnunetv2/experiment_planning/experiment_planners/resencUNet_planner.py | No |
| nnunetv2/experiment_planning/plan_and_preprocess_api.py | No |
| nnunetv2/experiment_planning/plan_and_preprocess_entrypoints.py | No |
| nnunetv2/experiment_planning/plans_for_pretraining/move_plans_between_datasets.py | No |
| nnunetv2/experiment_planning/verify_dataset_integrity.py | No |
| nnunetv2/imageio/base_reader_writer.py | No |
| nnunetv2/imageio/natural_image_reader_writer.py | Yes |
| nnunetv2/imageio/nibabel_reader_writer.py | Yes |
| nnunetv2/imageio/reader_writer_registry.py | No |
| nnunetv2/imageio/simpleitk_reader_writer.py | No |
| nnunetv2/imageio/tif_reader_writer.py | No |
| nnunetv2/inference/data_iterators.py | No |
| nnunetv2/inference/examples.py | No |
| nnunetv2/inference/export_prediction.py | No |
| nnunetv2/inference/predict_from_raw_data.py | No |
| nnunetv2/inference/sliding_window_prediction.py | No |
| nnunetv2/model_sharing/model_download.py | No |
| nnunetv2/model_sharing/model_export.py | Yes |
| nnunetv2/nets/MambaClinix_3d.py | No |
| nnunetv2/paths.py | Yes |
| nnunetv2/postprocessing/remove_connected_components.py | Yes |
| nnunetv2/preprocessing/cropping/cropping.py | No |
| nnunetv2/preprocessing/normalization/default_normalization_schemes.py | No |
| nnunetv2/preprocessing/normalization/map_channel_name_to_normalization.py | No |
| nnunetv2/preprocessing/preprocessors/default_preprocessor.py | Yes |
| nnunetv2/preprocessing/resampling/default_resampling.py | No |
| nnunetv2/run/load_pretrained_weights.py | No |
| nnunetv2/run/run_training.py | No |
| nnunetv2/tests/integration_tests/add_lowres_and_cascade.py | No |
| nnunetv2/tests/integration_tests/cleanup_integration_test.py | No |
| nnunetv2/tests/integration_tests/lsf_commands.sh | Yes |
| nnunetv2/tests/integration_tests/prepare_integration_tests.sh | No |
| nnunetv2/tests/integration_tests/run_integration_test_bestconfig_inference.py | No |
| nnunetv2/training/data_augmentation/custom_transforms/cascade_transforms.py | No |
| nnunetv2/training/data_augmentation/custom_transforms/deep_supervision_donwsampling.py | No |
| nnunetv2/training/data_augmentation/custom_transforms/masking.py | No |
| nnunetv2/training/data_augmentation/custom_transforms/region_based_training.py | No |
| nnunetv2/training/data_augmentation/custom_transforms/transforms_for_dummy_2d.py | No |
| nnunetv2/training/dataloading/base_data_loader.py | No |
| nnunetv2/training/dataloading/data_loader_2d.py | Yes |
| nnunetv2/training/dataloading/data_loader_3d.py | Yes |
| nnunetv2/training/dataloading/nnunet_dataset.py | Yes |
| nnunetv2/training/dataloading/utils.py | Yes |
| nnunetv2/training/logging/nnunet_logger.py | No |
| nnunetv2/training/loss/compound_losses.py | No |
| nnunetv2/training/loss/deep_supervision.py | No |
| nnunetv2/training/loss/dice.py | No |
| nnunetv2/training/loss/mambaclinix_loss.py | No |
| nnunetv2/training/loss/region_specific_tversky_losses.py | No |
| nnunetv2/training/loss/robust_ce_loss.py | No |
| nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py | No |
| nnunetv2/training/nnUNetTrainer/nnUNetTrainerMambaClinix_DecoderLastBADA.py | No |
| nnunetv2/training/nnUNetTrainer/variants/benchmarking/nnUNetTrainerBenchmark_5epochs.py | No |
| nnunetv2/training/nnUNetTrainer/variants/data_augmentation/nnUNetTrainerDA5.py | No |
| nnunetv2/training/nnUNetTrainer/variants/data_augmentation/nnUNetTrainerDAOrd0.py | No |
| nnunetv2/training/nnUNetTrainer/variants/data_augmentation/nnUNetTrainerNoDA.py | No |
| nnunetv2/training/nnUNetTrainer/variants/data_augmentation/nnUNetTrainerNoMirroring.py | No |
| nnunetv2/training/nnUNetTrainer/variants/loss/nnUNetTrainerCELoss.py | No |
| nnunetv2/training/nnUNetTrainer/variants/loss/nnUNetTrainerDiceLoss.py | No |
| nnunetv2/training/nnUNetTrainer/variants/loss/nnUNetTrainerMambaClinixTRS.py | No |
| nnunetv2/training/nnUNetTrainer/variants/loss/nnUNetTrainerTopkLoss.py | No |
| nnunetv2/training/nnUNetTrainer/variants/network_architecture/nnUNetTrainerBN.py | No |
| nnunetv2/training/nnUNetTrainer/variants/optimizer/nnUNetTrainerAdam.py | No |
| nnunetv2/training/nnUNetTrainer/variants/optimizer/nnUNetTrainerAdan.py | No |
| nnunetv2/training/nnUNetTrainer/variants/sampling/nnUNetTrainer_probabilisticOversampling.py | No |
| nnunetv2/training/nnUNetTrainer/variants/training_length/nnUNetTrainer_Xepochs.py | No |
| nnunetv2/utilities/collate_outputs.py | No |
| nnunetv2/utilities/ddp_allgather.py | No |
| nnunetv2/utilities/default_n_proc_DA.py | No |
| nnunetv2/utilities/file_path_utilities.py | Yes |
| nnunetv2/utilities/find_class_by_name.py | No |
| nnunetv2/utilities/get_network_from_plans.py | No |
| nnunetv2/utilities/json_export.py | No |
| nnunetv2/utilities/label_handling/label_handling.py | No |
| nnunetv2/utilities/overlay_plots.py | No |
| nnunetv2/utilities/plans_handling/plans_handler.py | No |
| nnunetv2/utilities/utils.py | No |
| setup.py | No |
