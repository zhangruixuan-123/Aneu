




from __future__ import annotations

import os as _path_os

_RESEARCH_ROOT = _path_os.environ.get(
    "ANEUDSAPILOT_RESEARCH_ROOT",
    _path_os.path.abspath(_path_os.path.join(_path_os.path.dirname(__file__), "..", "data", "research")),
)


import csv
import logging
import math
import os
import platform
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk
import radiomics
from radiomics import featureextractor






OUTPUT_BASE_DIR = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT', '2D_CUT', 'Interal', 'Test', 'Pre')
)

GLOBAL_LOG_PATH = (
    OUTPUT_BASE_DIR / "extract_1834_radiomics_Interal_Test_Pre_3D_Final.log"
)

GLOBAL_SUMMARY_PATH = (
    OUTPUT_BASE_DIR
    / "extract_1834_radiomics_Interal_Test_Pre_3D_Final_summary.csv"
)

LABEL_VALUE = 1


BINARIZE_ALL_POSITIVE_LABELS = True


BIN_WIDTH = 25.0
RESAMPLED_PIXEL_SPACING = (1.0, 1.0, 1.0)
NORMALIZE = False
NORMALIZE_SCALE = 1.0
DISTANCES = (1,)

GEOMETRY_TOLERANCE = 1e-4


AUTO_RESAMPLE_MASK_TO_IMAGE = True


REQUIRE_TRUE_3D_ROI = True


OVERWRITE_OUTPUT = True
CHECKPOINT_EVERY = 2


MAX_CASES_PER_DATASET: Optional[int] = None


FAIL_ON_NONFINITE_FEATURE = False

PYRADIOMICS_VERBOSITY = logging.WARNING






@dataclass(frozen=True)
class DatasetConfig:
    name: str
    image_dir: Path
    label_dir: Path
    output_csv: Path
    mask_type: str

    @property
    def failed_csv(self) -> Path:
        return self.output_csv.with_name(
            self.output_csv.stem + "_failed_cases.csv"
        )


DATASETS: Tuple[DatasetConfig, ...] = (




    DatasetConfig(
        name="Interal_Test_Pre",

        image_dir=Path(
            _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT', '2D_CUT', 'Interal', 'Test', 'Pre', '3D_images')
        ),

        label_dir=Path(
            _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT', '2D_CUT', 'Interal', 'Test', 'Pre', '3D_labels')
        ),

        output_csv=Path(
            _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT', '2D_CUT', 'Interal', 'Test', 'Pre', 'Interal_Test_Pre_3D_radiomics_Final.csv')
        ),

        mask_type="predicted",
    ),
)






EXPECTED_FEATURES: Tuple[str, ...] = (
    'exponential_firstorder_10Percentile',
    'exponential_firstorder_90Percentile',
    'exponential_firstorder_Energy',
    'exponential_firstorder_Entropy',
    'exponential_firstorder_InterquartileRange',
    'exponential_firstorder_Kurtosis',
    'exponential_firstorder_Maximum',
    'exponential_firstorder_Mean',
    'exponential_firstorder_MeanAbsoluteDeviation',
    'exponential_firstorder_Median',
    'exponential_firstorder_Minimum',
    'exponential_firstorder_Range',
    'exponential_firstorder_RobustMeanAbsoluteDeviation',
    'exponential_firstorder_RootMeanSquared',
    'exponential_firstorder_Skewness',
    'exponential_firstorder_TotalEnergy',
    'exponential_firstorder_Uniformity',
    'exponential_firstorder_Variance',
    'exponential_glcm_Autocorrelation',
    'exponential_glcm_ClusterProminence',
    'exponential_glcm_ClusterShade',
    'exponential_glcm_ClusterTendency',
    'exponential_glcm_Contrast',
    'exponential_glcm_Correlation',
    'exponential_glcm_DifferenceAverage',
    'exponential_glcm_DifferenceEntropy',
    'exponential_glcm_DifferenceVariance',
    'exponential_glcm_Id',
    'exponential_glcm_Idm',
    'exponential_glcm_Idmn',
    'exponential_glcm_Idn',
    'exponential_glcm_Imc1',
    'exponential_glcm_Imc2',
    'exponential_glcm_InverseVariance',
    'exponential_glcm_JointAverage',
    'exponential_glcm_JointEnergy',
    'exponential_glcm_JointEntropy',
    'exponential_glcm_MaximumProbability',
    'exponential_glcm_SumEntropy',
    'exponential_glcm_SumSquares',
    'exponential_gldm_DependenceEntropy',
    'exponential_gldm_DependenceNonUniformity',
    'exponential_gldm_DependenceNonUniformityNormalized',
    'exponential_gldm_DependenceVariance',
    'exponential_gldm_GrayLevelNonUniformity',
    'exponential_gldm_GrayLevelVariance',
    'exponential_gldm_HighGrayLevelEmphasis',
    'exponential_gldm_LargeDependenceEmphasis',
    'exponential_gldm_LargeDependenceHighGrayLevelEmphasis',
    'exponential_gldm_LargeDependenceLowGrayLevelEmphasis',
    'exponential_gldm_LowGrayLevelEmphasis',
    'exponential_gldm_SmallDependenceEmphasis',
    'exponential_gldm_SmallDependenceHighGrayLevelEmphasis',
    'exponential_gldm_SmallDependenceLowGrayLevelEmphasis',
    'exponential_glrlm_GrayLevelNonUniformity',
    'exponential_glrlm_GrayLevelNonUniformityNormalized',
    'exponential_glrlm_GrayLevelVariance',
    'exponential_glrlm_HighGrayLevelRunEmphasis',
    'exponential_glrlm_LongRunEmphasis',
    'exponential_glrlm_LongRunHighGrayLevelEmphasis',
    'exponential_glrlm_LongRunLowGrayLevelEmphasis',
    'exponential_glrlm_LowGrayLevelRunEmphasis',
    'exponential_glrlm_RunEntropy',
    'exponential_glrlm_RunLengthNonUniformity',
    'exponential_glrlm_RunLengthNonUniformityNormalized',
    'exponential_glrlm_RunPercentage',
    'exponential_glrlm_RunVariance',
    'exponential_glrlm_ShortRunEmphasis',
    'exponential_glrlm_ShortRunHighGrayLevelEmphasis',
    'exponential_glrlm_ShortRunLowGrayLevelEmphasis',
    'exponential_glszm_GrayLevelNonUniformity',
    'exponential_glszm_GrayLevelNonUniformityNormalized',
    'exponential_glszm_GrayLevelVariance',
    'exponential_glszm_HighGrayLevelZoneEmphasis',
    'exponential_glszm_LargeAreaEmphasis',
    'exponential_glszm_LargeAreaHighGrayLevelEmphasis',
    'exponential_glszm_LargeAreaLowGrayLevelEmphasis',
    'exponential_glszm_LowGrayLevelZoneEmphasis',
    'exponential_glszm_SizeZoneNonUniformity',
    'exponential_glszm_SizeZoneNonUniformityNormalized',
    'exponential_glszm_SmallAreaEmphasis',
    'exponential_glszm_SmallAreaHighGrayLevelEmphasis',
    'exponential_glszm_SmallAreaLowGrayLevelEmphasis',
    'exponential_glszm_ZoneEntropy',
    'exponential_glszm_ZonePercentage',
    'exponential_glszm_ZoneVariance',
    'exponential_ngtdm_Busyness',
    'exponential_ngtdm_Coarseness',
    'exponential_ngtdm_Complexity',
    'exponential_ngtdm_Contrast',
    'exponential_ngtdm_Strength',
    'gradient_firstorder_10Percentile',
    'gradient_firstorder_90Percentile',
    'gradient_firstorder_Energy',
    'gradient_firstorder_Entropy',
    'gradient_firstorder_InterquartileRange',
    'gradient_firstorder_Kurtosis',
    'gradient_firstorder_Maximum',
    'gradient_firstorder_Mean',
    'gradient_firstorder_MeanAbsoluteDeviation',
    'gradient_firstorder_Median',
    'gradient_firstorder_Minimum',
    'gradient_firstorder_Range',
    'gradient_firstorder_RobustMeanAbsoluteDeviation',
    'gradient_firstorder_RootMeanSquared',
    'gradient_firstorder_Skewness',
    'gradient_firstorder_TotalEnergy',
    'gradient_firstorder_Uniformity',
    'gradient_firstorder_Variance',
    'gradient_glcm_Autocorrelation',
    'gradient_glcm_ClusterProminence',
    'gradient_glcm_ClusterShade',
    'gradient_glcm_ClusterTendency',
    'gradient_glcm_Contrast',
    'gradient_glcm_Correlation',
    'gradient_glcm_DifferenceAverage',
    'gradient_glcm_DifferenceEntropy',
    'gradient_glcm_DifferenceVariance',
    'gradient_glcm_Id',
    'gradient_glcm_Idm',
    'gradient_glcm_Idmn',
    'gradient_glcm_Idn',
    'gradient_glcm_Imc1',
    'gradient_glcm_Imc2',
    'gradient_glcm_InverseVariance',
    'gradient_glcm_JointAverage',
    'gradient_glcm_JointEnergy',
    'gradient_glcm_JointEntropy',
    'gradient_glcm_MaximumProbability',
    'gradient_glcm_SumEntropy',
    'gradient_glcm_SumSquares',
    'gradient_gldm_DependenceEntropy',
    'gradient_gldm_DependenceNonUniformity',
    'gradient_gldm_DependenceNonUniformityNormalized',
    'gradient_gldm_DependenceVariance',
    'gradient_gldm_GrayLevelNonUniformity',
    'gradient_gldm_GrayLevelVariance',
    'gradient_gldm_HighGrayLevelEmphasis',
    'gradient_gldm_LargeDependenceEmphasis',
    'gradient_gldm_LargeDependenceHighGrayLevelEmphasis',
    'gradient_gldm_LargeDependenceLowGrayLevelEmphasis',
    'gradient_gldm_LowGrayLevelEmphasis',
    'gradient_gldm_SmallDependenceEmphasis',
    'gradient_gldm_SmallDependenceHighGrayLevelEmphasis',
    'gradient_gldm_SmallDependenceLowGrayLevelEmphasis',
    'gradient_glrlm_GrayLevelNonUniformity',
    'gradient_glrlm_GrayLevelNonUniformityNormalized',
    'gradient_glrlm_GrayLevelVariance',
    'gradient_glrlm_HighGrayLevelRunEmphasis',
    'gradient_glrlm_LongRunEmphasis',
    'gradient_glrlm_LongRunHighGrayLevelEmphasis',
    'gradient_glrlm_LongRunLowGrayLevelEmphasis',
    'gradient_glrlm_LowGrayLevelRunEmphasis',
    'gradient_glrlm_RunEntropy',
    'gradient_glrlm_RunLengthNonUniformity',
    'gradient_glrlm_RunLengthNonUniformityNormalized',
    'gradient_glrlm_RunPercentage',
    'gradient_glrlm_RunVariance',
    'gradient_glrlm_ShortRunEmphasis',
    'gradient_glrlm_ShortRunHighGrayLevelEmphasis',
    'gradient_glrlm_ShortRunLowGrayLevelEmphasis',
    'gradient_glszm_GrayLevelNonUniformity',
    'gradient_glszm_GrayLevelNonUniformityNormalized',
    'gradient_glszm_GrayLevelVariance',
    'gradient_glszm_HighGrayLevelZoneEmphasis',
    'gradient_glszm_LargeAreaEmphasis',
    'gradient_glszm_LargeAreaHighGrayLevelEmphasis',
    'gradient_glszm_LargeAreaLowGrayLevelEmphasis',
    'gradient_glszm_LowGrayLevelZoneEmphasis',
    'gradient_glszm_SizeZoneNonUniformity',
    'gradient_glszm_SizeZoneNonUniformityNormalized',
    'gradient_glszm_SmallAreaEmphasis',
    'gradient_glszm_SmallAreaHighGrayLevelEmphasis',
    'gradient_glszm_SmallAreaLowGrayLevelEmphasis',
    'gradient_glszm_ZoneEntropy',
    'gradient_glszm_ZonePercentage',
    'gradient_glszm_ZoneVariance',
    'gradient_ngtdm_Busyness',
    'gradient_ngtdm_Coarseness',
    'gradient_ngtdm_Complexity',
    'gradient_ngtdm_Contrast',
    'gradient_ngtdm_Strength',
    'lbp_3D_k_firstorder_10Percentile',
    'lbp_3D_k_firstorder_90Percentile',
    'lbp_3D_k_firstorder_Energy',
    'lbp_3D_k_firstorder_Entropy',
    'lbp_3D_k_firstorder_InterquartileRange',
    'lbp_3D_k_firstorder_Kurtosis',
    'lbp_3D_k_firstorder_Maximum',
    'lbp_3D_k_firstorder_Mean',
    'lbp_3D_k_firstorder_MeanAbsoluteDeviation',
    'lbp_3D_k_firstorder_Median',
    'lbp_3D_k_firstorder_Minimum',
    'lbp_3D_k_firstorder_Range',
    'lbp_3D_k_firstorder_RobustMeanAbsoluteDeviation',
    'lbp_3D_k_firstorder_RootMeanSquared',
    'lbp_3D_k_firstorder_Skewness',
    'lbp_3D_k_firstorder_TotalEnergy',
    'lbp_3D_k_firstorder_Uniformity',
    'lbp_3D_k_firstorder_Variance',
    'lbp_3D_k_glcm_Autocorrelation',
    'lbp_3D_k_glcm_ClusterProminence',
    'lbp_3D_k_glcm_ClusterShade',
    'lbp_3D_k_glcm_ClusterTendency',
    'lbp_3D_k_glcm_Contrast',
    'lbp_3D_k_glcm_Correlation',
    'lbp_3D_k_glcm_DifferenceAverage',
    'lbp_3D_k_glcm_DifferenceEntropy',
    'lbp_3D_k_glcm_DifferenceVariance',
    'lbp_3D_k_glcm_Id',
    'lbp_3D_k_glcm_Idm',
    'lbp_3D_k_glcm_Idmn',
    'lbp_3D_k_glcm_Idn',
    'lbp_3D_k_glcm_Imc1',
    'lbp_3D_k_glcm_Imc2',
    'lbp_3D_k_glcm_InverseVariance',
    'lbp_3D_k_glcm_JointAverage',
    'lbp_3D_k_glcm_JointEnergy',
    'lbp_3D_k_glcm_JointEntropy',
    'lbp_3D_k_glcm_MaximumProbability',
    'lbp_3D_k_glcm_SumEntropy',
    'lbp_3D_k_glcm_SumSquares',
    'lbp_3D_k_gldm_DependenceEntropy',
    'lbp_3D_k_gldm_DependenceNonUniformity',
    'lbp_3D_k_gldm_DependenceNonUniformityNormalized',
    'lbp_3D_k_gldm_DependenceVariance',
    'lbp_3D_k_gldm_GrayLevelNonUniformity',
    'lbp_3D_k_gldm_GrayLevelVariance',
    'lbp_3D_k_gldm_HighGrayLevelEmphasis',
    'lbp_3D_k_gldm_LargeDependenceEmphasis',
    'lbp_3D_k_gldm_LargeDependenceHighGrayLevelEmphasis',
    'lbp_3D_k_gldm_LargeDependenceLowGrayLevelEmphasis',
    'lbp_3D_k_gldm_LowGrayLevelEmphasis',
    'lbp_3D_k_gldm_SmallDependenceEmphasis',
    'lbp_3D_k_gldm_SmallDependenceHighGrayLevelEmphasis',
    'lbp_3D_k_gldm_SmallDependenceLowGrayLevelEmphasis',
    'lbp_3D_k_glrlm_GrayLevelNonUniformity',
    'lbp_3D_k_glrlm_GrayLevelNonUniformityNormalized',
    'lbp_3D_k_glrlm_GrayLevelVariance',
    'lbp_3D_k_glrlm_HighGrayLevelRunEmphasis',
    'lbp_3D_k_glrlm_LongRunEmphasis',
    'lbp_3D_k_glrlm_LongRunHighGrayLevelEmphasis',
    'lbp_3D_k_glrlm_LongRunLowGrayLevelEmphasis',
    'lbp_3D_k_glrlm_LowGrayLevelRunEmphasis',
    'lbp_3D_k_glrlm_RunEntropy',
    'lbp_3D_k_glrlm_RunLengthNonUniformity',
    'lbp_3D_k_glrlm_RunLengthNonUniformityNormalized',
    'lbp_3D_k_glrlm_RunPercentage',
    'lbp_3D_k_glrlm_RunVariance',
    'lbp_3D_k_glrlm_ShortRunEmphasis',
    'lbp_3D_k_glrlm_ShortRunHighGrayLevelEmphasis',
    'lbp_3D_k_glrlm_ShortRunLowGrayLevelEmphasis',
    'lbp_3D_k_glszm_GrayLevelNonUniformity',
    'lbp_3D_k_glszm_GrayLevelNonUniformityNormalized',
    'lbp_3D_k_glszm_GrayLevelVariance',
    'lbp_3D_k_glszm_HighGrayLevelZoneEmphasis',
    'lbp_3D_k_glszm_LargeAreaEmphasis',
    'lbp_3D_k_glszm_LargeAreaHighGrayLevelEmphasis',
    'lbp_3D_k_glszm_LargeAreaLowGrayLevelEmphasis',
    'lbp_3D_k_glszm_LowGrayLevelZoneEmphasis',
    'lbp_3D_k_glszm_SizeZoneNonUniformity',
    'lbp_3D_k_glszm_SizeZoneNonUniformityNormalized',
    'lbp_3D_k_glszm_SmallAreaEmphasis',
    'lbp_3D_k_glszm_SmallAreaHighGrayLevelEmphasis',
    'lbp_3D_k_glszm_SmallAreaLowGrayLevelEmphasis',
    'lbp_3D_k_glszm_ZoneEntropy',
    'lbp_3D_k_glszm_ZonePercentage',
    'lbp_3D_k_glszm_ZoneVariance',
    'lbp_3D_k_ngtdm_Busyness',
    'lbp_3D_k_ngtdm_Coarseness',
    'lbp_3D_k_ngtdm_Complexity',
    'lbp_3D_k_ngtdm_Contrast',
    'lbp_3D_k_ngtdm_Strength',
    'lbp_3D_m1_firstorder_10Percentile',
    'lbp_3D_m1_firstorder_90Percentile',
    'lbp_3D_m1_firstorder_Energy',
    'lbp_3D_m1_firstorder_Entropy',
    'lbp_3D_m1_firstorder_InterquartileRange',
    'lbp_3D_m1_firstorder_Kurtosis',
    'lbp_3D_m1_firstorder_Maximum',
    'lbp_3D_m1_firstorder_Mean',
    'lbp_3D_m1_firstorder_MeanAbsoluteDeviation',
    'lbp_3D_m1_firstorder_Median',
    'lbp_3D_m1_firstorder_Minimum',
    'lbp_3D_m1_firstorder_Range',
    'lbp_3D_m1_firstorder_RobustMeanAbsoluteDeviation',
    'lbp_3D_m1_firstorder_RootMeanSquared',
    'lbp_3D_m1_firstorder_Skewness',
    'lbp_3D_m1_firstorder_TotalEnergy',
    'lbp_3D_m1_firstorder_Uniformity',
    'lbp_3D_m1_firstorder_Variance',
    'lbp_3D_m1_glcm_Autocorrelation',
    'lbp_3D_m1_glcm_ClusterProminence',
    'lbp_3D_m1_glcm_ClusterShade',
    'lbp_3D_m1_glcm_ClusterTendency',
    'lbp_3D_m1_glcm_Contrast',
    'lbp_3D_m1_glcm_Correlation',
    'lbp_3D_m1_glcm_DifferenceAverage',
    'lbp_3D_m1_glcm_DifferenceEntropy',
    'lbp_3D_m1_glcm_DifferenceVariance',
    'lbp_3D_m1_glcm_Id',
    'lbp_3D_m1_glcm_Idm',
    'lbp_3D_m1_glcm_Idmn',
    'lbp_3D_m1_glcm_Idn',
    'lbp_3D_m1_glcm_Imc1',
    'lbp_3D_m1_glcm_Imc2',
    'lbp_3D_m1_glcm_InverseVariance',
    'lbp_3D_m1_glcm_JointAverage',
    'lbp_3D_m1_glcm_JointEnergy',
    'lbp_3D_m1_glcm_JointEntropy',
    'lbp_3D_m1_glcm_MaximumProbability',
    'lbp_3D_m1_glcm_SumEntropy',
    'lbp_3D_m1_glcm_SumSquares',
    'lbp_3D_m1_gldm_DependenceEntropy',
    'lbp_3D_m1_gldm_DependenceNonUniformity',
    'lbp_3D_m1_gldm_DependenceNonUniformityNormalized',
    'lbp_3D_m1_gldm_DependenceVariance',
    'lbp_3D_m1_gldm_GrayLevelNonUniformity',
    'lbp_3D_m1_gldm_GrayLevelVariance',
    'lbp_3D_m1_gldm_HighGrayLevelEmphasis',
    'lbp_3D_m1_gldm_LargeDependenceEmphasis',
    'lbp_3D_m1_gldm_LargeDependenceHighGrayLevelEmphasis',
    'lbp_3D_m1_gldm_LargeDependenceLowGrayLevelEmphasis',
    'lbp_3D_m1_gldm_LowGrayLevelEmphasis',
    'lbp_3D_m1_gldm_SmallDependenceEmphasis',
    'lbp_3D_m1_gldm_SmallDependenceHighGrayLevelEmphasis',
    'lbp_3D_m1_gldm_SmallDependenceLowGrayLevelEmphasis',
    'lbp_3D_m1_glrlm_GrayLevelNonUniformity',
    'lbp_3D_m1_glrlm_GrayLevelNonUniformityNormalized',
    'lbp_3D_m1_glrlm_GrayLevelVariance',
    'lbp_3D_m1_glrlm_HighGrayLevelRunEmphasis',
    'lbp_3D_m1_glrlm_LongRunEmphasis',
    'lbp_3D_m1_glrlm_LongRunHighGrayLevelEmphasis',
    'lbp_3D_m1_glrlm_LongRunLowGrayLevelEmphasis',
    'lbp_3D_m1_glrlm_LowGrayLevelRunEmphasis',
    'lbp_3D_m1_glrlm_RunEntropy',
    'lbp_3D_m1_glrlm_RunLengthNonUniformity',
    'lbp_3D_m1_glrlm_RunLengthNonUniformityNormalized',
    'lbp_3D_m1_glrlm_RunPercentage',
    'lbp_3D_m1_glrlm_RunVariance',
    'lbp_3D_m1_glrlm_ShortRunEmphasis',
    'lbp_3D_m1_glrlm_ShortRunHighGrayLevelEmphasis',
    'lbp_3D_m1_glrlm_ShortRunLowGrayLevelEmphasis',
    'lbp_3D_m1_glszm_GrayLevelNonUniformity',
    'lbp_3D_m1_glszm_GrayLevelNonUniformityNormalized',
    'lbp_3D_m1_glszm_GrayLevelVariance',
    'lbp_3D_m1_glszm_HighGrayLevelZoneEmphasis',
    'lbp_3D_m1_glszm_LargeAreaEmphasis',
    'lbp_3D_m1_glszm_LargeAreaHighGrayLevelEmphasis',
    'lbp_3D_m1_glszm_LargeAreaLowGrayLevelEmphasis',
    'lbp_3D_m1_glszm_LowGrayLevelZoneEmphasis',
    'lbp_3D_m1_glszm_SizeZoneNonUniformity',
    'lbp_3D_m1_glszm_SizeZoneNonUniformityNormalized',
    'lbp_3D_m1_glszm_SmallAreaEmphasis',
    'lbp_3D_m1_glszm_SmallAreaHighGrayLevelEmphasis',
    'lbp_3D_m1_glszm_SmallAreaLowGrayLevelEmphasis',
    'lbp_3D_m1_glszm_ZoneEntropy',
    'lbp_3D_m1_glszm_ZonePercentage',
    'lbp_3D_m1_glszm_ZoneVariance',
    'lbp_3D_m1_ngtdm_Busyness',
    'lbp_3D_m1_ngtdm_Coarseness',
    'lbp_3D_m1_ngtdm_Complexity',
    'lbp_3D_m1_ngtdm_Contrast',
    'lbp_3D_m1_ngtdm_Strength',
    'lbp_3D_m2_firstorder_10Percentile',
    'lbp_3D_m2_firstorder_90Percentile',
    'lbp_3D_m2_firstorder_Energy',
    'lbp_3D_m2_firstorder_Entropy',
    'lbp_3D_m2_firstorder_InterquartileRange',
    'lbp_3D_m2_firstorder_Kurtosis',
    'lbp_3D_m2_firstorder_Maximum',
    'lbp_3D_m2_firstorder_Mean',
    'lbp_3D_m2_firstorder_MeanAbsoluteDeviation',
    'lbp_3D_m2_firstorder_Median',
    'lbp_3D_m2_firstorder_Minimum',
    'lbp_3D_m2_firstorder_Range',
    'lbp_3D_m2_firstorder_RobustMeanAbsoluteDeviation',
    'lbp_3D_m2_firstorder_RootMeanSquared',
    'lbp_3D_m2_firstorder_Skewness',
    'lbp_3D_m2_firstorder_TotalEnergy',
    'lbp_3D_m2_firstorder_Uniformity',
    'lbp_3D_m2_firstorder_Variance',
    'lbp_3D_m2_glcm_Autocorrelation',
    'lbp_3D_m2_glcm_ClusterProminence',
    'lbp_3D_m2_glcm_ClusterShade',
    'lbp_3D_m2_glcm_ClusterTendency',
    'lbp_3D_m2_glcm_Contrast',
    'lbp_3D_m2_glcm_Correlation',
    'lbp_3D_m2_glcm_DifferenceAverage',
    'lbp_3D_m2_glcm_DifferenceEntropy',
    'lbp_3D_m2_glcm_DifferenceVariance',
    'lbp_3D_m2_glcm_Id',
    'lbp_3D_m2_glcm_Idm',
    'lbp_3D_m2_glcm_Idmn',
    'lbp_3D_m2_glcm_Idn',
    'lbp_3D_m2_glcm_Imc1',
    'lbp_3D_m2_glcm_Imc2',
    'lbp_3D_m2_glcm_InverseVariance',
    'lbp_3D_m2_glcm_JointAverage',
    'lbp_3D_m2_glcm_JointEnergy',
    'lbp_3D_m2_glcm_JointEntropy',
    'lbp_3D_m2_glcm_MaximumProbability',
    'lbp_3D_m2_glcm_SumEntropy',
    'lbp_3D_m2_glcm_SumSquares',
    'lbp_3D_m2_gldm_DependenceEntropy',
    'lbp_3D_m2_gldm_DependenceNonUniformity',
    'lbp_3D_m2_gldm_DependenceNonUniformityNormalized',
    'lbp_3D_m2_gldm_DependenceVariance',
    'lbp_3D_m2_gldm_GrayLevelNonUniformity',
    'lbp_3D_m2_gldm_GrayLevelVariance',
    'lbp_3D_m2_gldm_HighGrayLevelEmphasis',
    'lbp_3D_m2_gldm_LargeDependenceEmphasis',
    'lbp_3D_m2_gldm_LargeDependenceHighGrayLevelEmphasis',
    'lbp_3D_m2_gldm_LargeDependenceLowGrayLevelEmphasis',
    'lbp_3D_m2_gldm_LowGrayLevelEmphasis',
    'lbp_3D_m2_gldm_SmallDependenceEmphasis',
    'lbp_3D_m2_gldm_SmallDependenceHighGrayLevelEmphasis',
    'lbp_3D_m2_gldm_SmallDependenceLowGrayLevelEmphasis',
    'lbp_3D_m2_glrlm_GrayLevelNonUniformity',
    'lbp_3D_m2_glrlm_GrayLevelNonUniformityNormalized',
    'lbp_3D_m2_glrlm_GrayLevelVariance',
    'lbp_3D_m2_glrlm_HighGrayLevelRunEmphasis',
    'lbp_3D_m2_glrlm_LongRunEmphasis',
    'lbp_3D_m2_glrlm_LongRunHighGrayLevelEmphasis',
    'lbp_3D_m2_glrlm_LongRunLowGrayLevelEmphasis',
    'lbp_3D_m2_glrlm_LowGrayLevelRunEmphasis',
    'lbp_3D_m2_glrlm_RunEntropy',
    'lbp_3D_m2_glrlm_RunLengthNonUniformity',
    'lbp_3D_m2_glrlm_RunLengthNonUniformityNormalized',
    'lbp_3D_m2_glrlm_RunPercentage',
    'lbp_3D_m2_glrlm_RunVariance',
    'lbp_3D_m2_glrlm_ShortRunEmphasis',
    'lbp_3D_m2_glrlm_ShortRunHighGrayLevelEmphasis',
    'lbp_3D_m2_glrlm_ShortRunLowGrayLevelEmphasis',
    'lbp_3D_m2_glszm_GrayLevelNonUniformity',
    'lbp_3D_m2_glszm_GrayLevelNonUniformityNormalized',
    'lbp_3D_m2_glszm_GrayLevelVariance',
    'lbp_3D_m2_glszm_HighGrayLevelZoneEmphasis',
    'lbp_3D_m2_glszm_LargeAreaEmphasis',
    'lbp_3D_m2_glszm_LargeAreaHighGrayLevelEmphasis',
    'lbp_3D_m2_glszm_LargeAreaLowGrayLevelEmphasis',
    'lbp_3D_m2_glszm_LowGrayLevelZoneEmphasis',
    'lbp_3D_m2_glszm_SizeZoneNonUniformity',
    'lbp_3D_m2_glszm_SizeZoneNonUniformityNormalized',
    'lbp_3D_m2_glszm_SmallAreaEmphasis',
    'lbp_3D_m2_glszm_SmallAreaHighGrayLevelEmphasis',
    'lbp_3D_m2_glszm_SmallAreaLowGrayLevelEmphasis',
    'lbp_3D_m2_glszm_ZoneEntropy',
    'lbp_3D_m2_glszm_ZonePercentage',
    'lbp_3D_m2_glszm_ZoneVariance',
    'lbp_3D_m2_ngtdm_Busyness',
    'lbp_3D_m2_ngtdm_Coarseness',
    'lbp_3D_m2_ngtdm_Complexity',
    'lbp_3D_m2_ngtdm_Contrast',
    'lbp_3D_m2_ngtdm_Strength',
    'log_sigma_1_0_mm_3D_firstorder_10Percentile',
    'log_sigma_1_0_mm_3D_firstorder_90Percentile',
    'log_sigma_1_0_mm_3D_firstorder_Energy',
    'log_sigma_1_0_mm_3D_firstorder_Entropy',
    'log_sigma_1_0_mm_3D_firstorder_InterquartileRange',
    'log_sigma_1_0_mm_3D_firstorder_Kurtosis',
    'log_sigma_1_0_mm_3D_firstorder_Maximum',
    'log_sigma_1_0_mm_3D_firstorder_Mean',
    'log_sigma_1_0_mm_3D_firstorder_MeanAbsoluteDeviation',
    'log_sigma_1_0_mm_3D_firstorder_Median',
    'log_sigma_1_0_mm_3D_firstorder_Minimum',
    'log_sigma_1_0_mm_3D_firstorder_Range',
    'log_sigma_1_0_mm_3D_firstorder_RobustMeanAbsoluteDeviation',
    'log_sigma_1_0_mm_3D_firstorder_RootMeanSquared',
    'log_sigma_1_0_mm_3D_firstorder_Skewness',
    'log_sigma_1_0_mm_3D_firstorder_TotalEnergy',
    'log_sigma_1_0_mm_3D_firstorder_Uniformity',
    'log_sigma_1_0_mm_3D_firstorder_Variance',
    'log_sigma_1_0_mm_3D_glcm_Autocorrelation',
    'log_sigma_1_0_mm_3D_glcm_ClusterProminence',
    'log_sigma_1_0_mm_3D_glcm_ClusterShade',
    'log_sigma_1_0_mm_3D_glcm_ClusterTendency',
    'log_sigma_1_0_mm_3D_glcm_Contrast',
    'log_sigma_1_0_mm_3D_glcm_Correlation',
    'log_sigma_1_0_mm_3D_glcm_DifferenceAverage',
    'log_sigma_1_0_mm_3D_glcm_DifferenceEntropy',
    'log_sigma_1_0_mm_3D_glcm_DifferenceVariance',
    'log_sigma_1_0_mm_3D_glcm_Id',
    'log_sigma_1_0_mm_3D_glcm_Idm',
    'log_sigma_1_0_mm_3D_glcm_Idmn',
    'log_sigma_1_0_mm_3D_glcm_Idn',
    'log_sigma_1_0_mm_3D_glcm_Imc1',
    'log_sigma_1_0_mm_3D_glcm_Imc2',
    'log_sigma_1_0_mm_3D_glcm_InverseVariance',
    'log_sigma_1_0_mm_3D_glcm_JointAverage',
    'log_sigma_1_0_mm_3D_glcm_JointEnergy',
    'log_sigma_1_0_mm_3D_glcm_JointEntropy',
    'log_sigma_1_0_mm_3D_glcm_MaximumProbability',
    'log_sigma_1_0_mm_3D_glcm_SumEntropy',
    'log_sigma_1_0_mm_3D_glcm_SumSquares',
    'log_sigma_1_0_mm_3D_gldm_DependenceEntropy',
    'log_sigma_1_0_mm_3D_gldm_DependenceNonUniformity',
    'log_sigma_1_0_mm_3D_gldm_DependenceNonUniformityNormalized',
    'log_sigma_1_0_mm_3D_gldm_DependenceVariance',
    'log_sigma_1_0_mm_3D_gldm_GrayLevelNonUniformity',
    'log_sigma_1_0_mm_3D_gldm_GrayLevelVariance',
    'log_sigma_1_0_mm_3D_gldm_HighGrayLevelEmphasis',
    'log_sigma_1_0_mm_3D_gldm_LargeDependenceEmphasis',
    'log_sigma_1_0_mm_3D_gldm_LargeDependenceHighGrayLevelEmphasis',
    'log_sigma_1_0_mm_3D_gldm_LargeDependenceLowGrayLevelEmphasis',
    'log_sigma_1_0_mm_3D_gldm_LowGrayLevelEmphasis',
    'log_sigma_1_0_mm_3D_gldm_SmallDependenceEmphasis',
    'log_sigma_1_0_mm_3D_gldm_SmallDependenceHighGrayLevelEmphasis',
    'log_sigma_1_0_mm_3D_gldm_SmallDependenceLowGrayLevelEmphasis',
    'log_sigma_1_0_mm_3D_glrlm_GrayLevelNonUniformity',
    'log_sigma_1_0_mm_3D_glrlm_GrayLevelNonUniformityNormalized',
    'log_sigma_1_0_mm_3D_glrlm_GrayLevelVariance',
    'log_sigma_1_0_mm_3D_glrlm_HighGrayLevelRunEmphasis',
    'log_sigma_1_0_mm_3D_glrlm_LongRunEmphasis',
    'log_sigma_1_0_mm_3D_glrlm_LongRunHighGrayLevelEmphasis',
    'log_sigma_1_0_mm_3D_glrlm_LongRunLowGrayLevelEmphasis',
    'log_sigma_1_0_mm_3D_glrlm_LowGrayLevelRunEmphasis',
    'log_sigma_1_0_mm_3D_glrlm_RunEntropy',
    'log_sigma_1_0_mm_3D_glrlm_RunLengthNonUniformity',
    'log_sigma_1_0_mm_3D_glrlm_RunLengthNonUniformityNormalized',
    'log_sigma_1_0_mm_3D_glrlm_RunPercentage',
    'log_sigma_1_0_mm_3D_glrlm_RunVariance',
    'log_sigma_1_0_mm_3D_glrlm_ShortRunEmphasis',
    'log_sigma_1_0_mm_3D_glrlm_ShortRunHighGrayLevelEmphasis',
    'log_sigma_1_0_mm_3D_glrlm_ShortRunLowGrayLevelEmphasis',
    'log_sigma_1_0_mm_3D_glszm_GrayLevelNonUniformity',
    'log_sigma_1_0_mm_3D_glszm_GrayLevelNonUniformityNormalized',
    'log_sigma_1_0_mm_3D_glszm_GrayLevelVariance',
    'log_sigma_1_0_mm_3D_glszm_HighGrayLevelZoneEmphasis',
    'log_sigma_1_0_mm_3D_glszm_LargeAreaEmphasis',
    'log_sigma_1_0_mm_3D_glszm_LargeAreaHighGrayLevelEmphasis',
    'log_sigma_1_0_mm_3D_glszm_LargeAreaLowGrayLevelEmphasis',
    'log_sigma_1_0_mm_3D_glszm_LowGrayLevelZoneEmphasis',
    'log_sigma_1_0_mm_3D_glszm_SizeZoneNonUniformity',
    'log_sigma_1_0_mm_3D_glszm_SizeZoneNonUniformityNormalized',
    'log_sigma_1_0_mm_3D_glszm_SmallAreaEmphasis',
    'log_sigma_1_0_mm_3D_glszm_SmallAreaHighGrayLevelEmphasis',
    'log_sigma_1_0_mm_3D_glszm_SmallAreaLowGrayLevelEmphasis',
    'log_sigma_1_0_mm_3D_glszm_ZoneEntropy',
    'log_sigma_1_0_mm_3D_glszm_ZonePercentage',
    'log_sigma_1_0_mm_3D_glszm_ZoneVariance',
    'log_sigma_1_0_mm_3D_ngtdm_Busyness',
    'log_sigma_1_0_mm_3D_ngtdm_Coarseness',
    'log_sigma_1_0_mm_3D_ngtdm_Complexity',
    'log_sigma_1_0_mm_3D_ngtdm_Contrast',
    'log_sigma_1_0_mm_3D_ngtdm_Strength',
    'log_sigma_2_0_mm_3D_firstorder_10Percentile',
    'log_sigma_2_0_mm_3D_firstorder_90Percentile',
    'log_sigma_2_0_mm_3D_firstorder_Energy',
    'log_sigma_2_0_mm_3D_firstorder_Entropy',
    'log_sigma_2_0_mm_3D_firstorder_InterquartileRange',
    'log_sigma_2_0_mm_3D_firstorder_Kurtosis',
    'log_sigma_2_0_mm_3D_firstorder_Maximum',
    'log_sigma_2_0_mm_3D_firstorder_Mean',
    'log_sigma_2_0_mm_3D_firstorder_MeanAbsoluteDeviation',
    'log_sigma_2_0_mm_3D_firstorder_Median',
    'log_sigma_2_0_mm_3D_firstorder_Minimum',
    'log_sigma_2_0_mm_3D_firstorder_Range',
    'log_sigma_2_0_mm_3D_firstorder_RobustMeanAbsoluteDeviation',
    'log_sigma_2_0_mm_3D_firstorder_RootMeanSquared',
    'log_sigma_2_0_mm_3D_firstorder_Skewness',
    'log_sigma_2_0_mm_3D_firstorder_TotalEnergy',
    'log_sigma_2_0_mm_3D_firstorder_Uniformity',
    'log_sigma_2_0_mm_3D_firstorder_Variance',
    'log_sigma_2_0_mm_3D_glcm_Autocorrelation',
    'log_sigma_2_0_mm_3D_glcm_ClusterProminence',
    'log_sigma_2_0_mm_3D_glcm_ClusterShade',
    'log_sigma_2_0_mm_3D_glcm_ClusterTendency',
    'log_sigma_2_0_mm_3D_glcm_Contrast',
    'log_sigma_2_0_mm_3D_glcm_Correlation',
    'log_sigma_2_0_mm_3D_glcm_DifferenceAverage',
    'log_sigma_2_0_mm_3D_glcm_DifferenceEntropy',
    'log_sigma_2_0_mm_3D_glcm_DifferenceVariance',
    'log_sigma_2_0_mm_3D_glcm_Id',
    'log_sigma_2_0_mm_3D_glcm_Idm',
    'log_sigma_2_0_mm_3D_glcm_Idmn',
    'log_sigma_2_0_mm_3D_glcm_Idn',
    'log_sigma_2_0_mm_3D_glcm_Imc1',
    'log_sigma_2_0_mm_3D_glcm_Imc2',
    'log_sigma_2_0_mm_3D_glcm_InverseVariance',
    'log_sigma_2_0_mm_3D_glcm_JointAverage',
    'log_sigma_2_0_mm_3D_glcm_JointEnergy',
    'log_sigma_2_0_mm_3D_glcm_JointEntropy',
    'log_sigma_2_0_mm_3D_glcm_MaximumProbability',
    'log_sigma_2_0_mm_3D_glcm_SumEntropy',
    'log_sigma_2_0_mm_3D_glcm_SumSquares',
    'log_sigma_2_0_mm_3D_gldm_DependenceEntropy',
    'log_sigma_2_0_mm_3D_gldm_DependenceNonUniformity',
    'log_sigma_2_0_mm_3D_gldm_DependenceNonUniformityNormalized',
    'log_sigma_2_0_mm_3D_gldm_DependenceVariance',
    'log_sigma_2_0_mm_3D_gldm_GrayLevelNonUniformity',
    'log_sigma_2_0_mm_3D_gldm_GrayLevelVariance',
    'log_sigma_2_0_mm_3D_gldm_HighGrayLevelEmphasis',
    'log_sigma_2_0_mm_3D_gldm_LargeDependenceEmphasis',
    'log_sigma_2_0_mm_3D_gldm_LargeDependenceHighGrayLevelEmphasis',
    'log_sigma_2_0_mm_3D_gldm_LargeDependenceLowGrayLevelEmphasis',
    'log_sigma_2_0_mm_3D_gldm_LowGrayLevelEmphasis',
    'log_sigma_2_0_mm_3D_gldm_SmallDependenceEmphasis',
    'log_sigma_2_0_mm_3D_gldm_SmallDependenceHighGrayLevelEmphasis',
    'log_sigma_2_0_mm_3D_gldm_SmallDependenceLowGrayLevelEmphasis',
    'log_sigma_2_0_mm_3D_glrlm_GrayLevelNonUniformity',
    'log_sigma_2_0_mm_3D_glrlm_GrayLevelNonUniformityNormalized',
    'log_sigma_2_0_mm_3D_glrlm_GrayLevelVariance',
    'log_sigma_2_0_mm_3D_glrlm_HighGrayLevelRunEmphasis',
    'log_sigma_2_0_mm_3D_glrlm_LongRunEmphasis',
    'log_sigma_2_0_mm_3D_glrlm_LongRunHighGrayLevelEmphasis',
    'log_sigma_2_0_mm_3D_glrlm_LongRunLowGrayLevelEmphasis',
    'log_sigma_2_0_mm_3D_glrlm_LowGrayLevelRunEmphasis',
    'log_sigma_2_0_mm_3D_glrlm_RunEntropy',
    'log_sigma_2_0_mm_3D_glrlm_RunLengthNonUniformity',
    'log_sigma_2_0_mm_3D_glrlm_RunLengthNonUniformityNormalized',
    'log_sigma_2_0_mm_3D_glrlm_RunPercentage',
    'log_sigma_2_0_mm_3D_glrlm_RunVariance',
    'log_sigma_2_0_mm_3D_glrlm_ShortRunEmphasis',
    'log_sigma_2_0_mm_3D_glrlm_ShortRunHighGrayLevelEmphasis',
    'log_sigma_2_0_mm_3D_glrlm_ShortRunLowGrayLevelEmphasis',
    'log_sigma_2_0_mm_3D_glszm_GrayLevelNonUniformity',
    'log_sigma_2_0_mm_3D_glszm_GrayLevelNonUniformityNormalized',
    'log_sigma_2_0_mm_3D_glszm_GrayLevelVariance',
    'log_sigma_2_0_mm_3D_glszm_HighGrayLevelZoneEmphasis',
    'log_sigma_2_0_mm_3D_glszm_LargeAreaEmphasis',
    'log_sigma_2_0_mm_3D_glszm_LargeAreaHighGrayLevelEmphasis',
    'log_sigma_2_0_mm_3D_glszm_LargeAreaLowGrayLevelEmphasis',
    'log_sigma_2_0_mm_3D_glszm_LowGrayLevelZoneEmphasis',
    'log_sigma_2_0_mm_3D_glszm_SizeZoneNonUniformity',
    'log_sigma_2_0_mm_3D_glszm_SizeZoneNonUniformityNormalized',
    'log_sigma_2_0_mm_3D_glszm_SmallAreaEmphasis',
    'log_sigma_2_0_mm_3D_glszm_SmallAreaHighGrayLevelEmphasis',
    'log_sigma_2_0_mm_3D_glszm_SmallAreaLowGrayLevelEmphasis',
    'log_sigma_2_0_mm_3D_glszm_ZoneEntropy',
    'log_sigma_2_0_mm_3D_glszm_ZonePercentage',
    'log_sigma_2_0_mm_3D_glszm_ZoneVariance',
    'log_sigma_2_0_mm_3D_ngtdm_Busyness',
    'log_sigma_2_0_mm_3D_ngtdm_Coarseness',
    'log_sigma_2_0_mm_3D_ngtdm_Complexity',
    'log_sigma_2_0_mm_3D_ngtdm_Contrast',
    'log_sigma_2_0_mm_3D_ngtdm_Strength',
    'log_sigma_3_0_mm_3D_firstorder_10Percentile',
    'log_sigma_3_0_mm_3D_firstorder_90Percentile',
    'log_sigma_3_0_mm_3D_firstorder_Energy',
    'log_sigma_3_0_mm_3D_firstorder_Entropy',
    'log_sigma_3_0_mm_3D_firstorder_InterquartileRange',
    'log_sigma_3_0_mm_3D_firstorder_Kurtosis',
    'log_sigma_3_0_mm_3D_firstorder_Maximum',
    'log_sigma_3_0_mm_3D_firstorder_Mean',
    'log_sigma_3_0_mm_3D_firstorder_MeanAbsoluteDeviation',
    'log_sigma_3_0_mm_3D_firstorder_Median',
    'log_sigma_3_0_mm_3D_firstorder_Minimum',
    'log_sigma_3_0_mm_3D_firstorder_Range',
    'log_sigma_3_0_mm_3D_firstorder_RobustMeanAbsoluteDeviation',
    'log_sigma_3_0_mm_3D_firstorder_RootMeanSquared',
    'log_sigma_3_0_mm_3D_firstorder_Skewness',
    'log_sigma_3_0_mm_3D_firstorder_TotalEnergy',
    'log_sigma_3_0_mm_3D_firstorder_Uniformity',
    'log_sigma_3_0_mm_3D_firstorder_Variance',
    'log_sigma_3_0_mm_3D_glcm_Autocorrelation',
    'log_sigma_3_0_mm_3D_glcm_ClusterProminence',
    'log_sigma_3_0_mm_3D_glcm_ClusterShade',
    'log_sigma_3_0_mm_3D_glcm_ClusterTendency',
    'log_sigma_3_0_mm_3D_glcm_Contrast',
    'log_sigma_3_0_mm_3D_glcm_Correlation',
    'log_sigma_3_0_mm_3D_glcm_DifferenceAverage',
    'log_sigma_3_0_mm_3D_glcm_DifferenceEntropy',
    'log_sigma_3_0_mm_3D_glcm_DifferenceVariance',
    'log_sigma_3_0_mm_3D_glcm_Id',
    'log_sigma_3_0_mm_3D_glcm_Idm',
    'log_sigma_3_0_mm_3D_glcm_Idmn',
    'log_sigma_3_0_mm_3D_glcm_Idn',
    'log_sigma_3_0_mm_3D_glcm_Imc1',
    'log_sigma_3_0_mm_3D_glcm_Imc2',
    'log_sigma_3_0_mm_3D_glcm_InverseVariance',
    'log_sigma_3_0_mm_3D_glcm_JointAverage',
    'log_sigma_3_0_mm_3D_glcm_JointEnergy',
    'log_sigma_3_0_mm_3D_glcm_JointEntropy',
    'log_sigma_3_0_mm_3D_glcm_MaximumProbability',
    'log_sigma_3_0_mm_3D_glcm_SumEntropy',
    'log_sigma_3_0_mm_3D_glcm_SumSquares',
    'log_sigma_3_0_mm_3D_gldm_DependenceEntropy',
    'log_sigma_3_0_mm_3D_gldm_DependenceNonUniformity',
    'log_sigma_3_0_mm_3D_gldm_DependenceNonUniformityNormalized',
    'log_sigma_3_0_mm_3D_gldm_DependenceVariance',
    'log_sigma_3_0_mm_3D_gldm_GrayLevelNonUniformity',
    'log_sigma_3_0_mm_3D_gldm_GrayLevelVariance',
    'log_sigma_3_0_mm_3D_gldm_HighGrayLevelEmphasis',
    'log_sigma_3_0_mm_3D_gldm_LargeDependenceEmphasis',
    'log_sigma_3_0_mm_3D_gldm_LargeDependenceHighGrayLevelEmphasis',
    'log_sigma_3_0_mm_3D_gldm_LargeDependenceLowGrayLevelEmphasis',
    'log_sigma_3_0_mm_3D_gldm_LowGrayLevelEmphasis',
    'log_sigma_3_0_mm_3D_gldm_SmallDependenceEmphasis',
    'log_sigma_3_0_mm_3D_gldm_SmallDependenceHighGrayLevelEmphasis',
    'log_sigma_3_0_mm_3D_gldm_SmallDependenceLowGrayLevelEmphasis',
    'log_sigma_3_0_mm_3D_glrlm_GrayLevelNonUniformity',
    'log_sigma_3_0_mm_3D_glrlm_GrayLevelNonUniformityNormalized',
    'log_sigma_3_0_mm_3D_glrlm_GrayLevelVariance',
    'log_sigma_3_0_mm_3D_glrlm_HighGrayLevelRunEmphasis',
    'log_sigma_3_0_mm_3D_glrlm_LongRunEmphasis',
    'log_sigma_3_0_mm_3D_glrlm_LongRunHighGrayLevelEmphasis',
    'log_sigma_3_0_mm_3D_glrlm_LongRunLowGrayLevelEmphasis',
    'log_sigma_3_0_mm_3D_glrlm_LowGrayLevelRunEmphasis',
    'log_sigma_3_0_mm_3D_glrlm_RunEntropy',
    'log_sigma_3_0_mm_3D_glrlm_RunLengthNonUniformity',
    'log_sigma_3_0_mm_3D_glrlm_RunLengthNonUniformityNormalized',
    'log_sigma_3_0_mm_3D_glrlm_RunPercentage',
    'log_sigma_3_0_mm_3D_glrlm_RunVariance',
    'log_sigma_3_0_mm_3D_glrlm_ShortRunEmphasis',
    'log_sigma_3_0_mm_3D_glrlm_ShortRunHighGrayLevelEmphasis',
    'log_sigma_3_0_mm_3D_glrlm_ShortRunLowGrayLevelEmphasis',
    'log_sigma_3_0_mm_3D_glszm_GrayLevelNonUniformity',
    'log_sigma_3_0_mm_3D_glszm_GrayLevelNonUniformityNormalized',
    'log_sigma_3_0_mm_3D_glszm_GrayLevelVariance',
    'log_sigma_3_0_mm_3D_glszm_HighGrayLevelZoneEmphasis',
    'log_sigma_3_0_mm_3D_glszm_LargeAreaEmphasis',
    'log_sigma_3_0_mm_3D_glszm_LargeAreaHighGrayLevelEmphasis',
    'log_sigma_3_0_mm_3D_glszm_LargeAreaLowGrayLevelEmphasis',
    'log_sigma_3_0_mm_3D_glszm_LowGrayLevelZoneEmphasis',
    'log_sigma_3_0_mm_3D_glszm_SizeZoneNonUniformity',
    'log_sigma_3_0_mm_3D_glszm_SizeZoneNonUniformityNormalized',
    'log_sigma_3_0_mm_3D_glszm_SmallAreaEmphasis',
    'log_sigma_3_0_mm_3D_glszm_SmallAreaHighGrayLevelEmphasis',
    'log_sigma_3_0_mm_3D_glszm_SmallAreaLowGrayLevelEmphasis',
    'log_sigma_3_0_mm_3D_glszm_ZoneEntropy',
    'log_sigma_3_0_mm_3D_glszm_ZonePercentage',
    'log_sigma_3_0_mm_3D_glszm_ZoneVariance',
    'log_sigma_3_0_mm_3D_ngtdm_Busyness',
    'log_sigma_3_0_mm_3D_ngtdm_Coarseness',
    'log_sigma_3_0_mm_3D_ngtdm_Complexity',
    'log_sigma_3_0_mm_3D_ngtdm_Contrast',
    'log_sigma_3_0_mm_3D_ngtdm_Strength',
    'logarithm_firstorder_10Percentile',
    'logarithm_firstorder_90Percentile',
    'logarithm_firstorder_Energy',
    'logarithm_firstorder_Entropy',
    'logarithm_firstorder_InterquartileRange',
    'logarithm_firstorder_Kurtosis',
    'logarithm_firstorder_Maximum',
    'logarithm_firstorder_Mean',
    'logarithm_firstorder_MeanAbsoluteDeviation',
    'logarithm_firstorder_Median',
    'logarithm_firstorder_Minimum',
    'logarithm_firstorder_Range',
    'logarithm_firstorder_RobustMeanAbsoluteDeviation',
    'logarithm_firstorder_RootMeanSquared',
    'logarithm_firstorder_Skewness',
    'logarithm_firstorder_TotalEnergy',
    'logarithm_firstorder_Uniformity',
    'logarithm_firstorder_Variance',
    'logarithm_glcm_Autocorrelation',
    'logarithm_glcm_ClusterProminence',
    'logarithm_glcm_ClusterShade',
    'logarithm_glcm_ClusterTendency',
    'logarithm_glcm_Contrast',
    'logarithm_glcm_Correlation',
    'logarithm_glcm_DifferenceAverage',
    'logarithm_glcm_DifferenceEntropy',
    'logarithm_glcm_DifferenceVariance',
    'logarithm_glcm_Id',
    'logarithm_glcm_Idm',
    'logarithm_glcm_Idmn',
    'logarithm_glcm_Idn',
    'logarithm_glcm_Imc1',
    'logarithm_glcm_Imc2',
    'logarithm_glcm_InverseVariance',
    'logarithm_glcm_JointAverage',
    'logarithm_glcm_JointEnergy',
    'logarithm_glcm_JointEntropy',
    'logarithm_glcm_MaximumProbability',
    'logarithm_glcm_SumEntropy',
    'logarithm_glcm_SumSquares',
    'logarithm_gldm_DependenceEntropy',
    'logarithm_gldm_DependenceNonUniformity',
    'logarithm_gldm_DependenceNonUniformityNormalized',
    'logarithm_gldm_DependenceVariance',
    'logarithm_gldm_GrayLevelNonUniformity',
    'logarithm_gldm_GrayLevelVariance',
    'logarithm_gldm_HighGrayLevelEmphasis',
    'logarithm_gldm_LargeDependenceEmphasis',
    'logarithm_gldm_LargeDependenceHighGrayLevelEmphasis',
    'logarithm_gldm_LargeDependenceLowGrayLevelEmphasis',
    'logarithm_gldm_LowGrayLevelEmphasis',
    'logarithm_gldm_SmallDependenceEmphasis',
    'logarithm_gldm_SmallDependenceHighGrayLevelEmphasis',
    'logarithm_gldm_SmallDependenceLowGrayLevelEmphasis',
    'logarithm_glrlm_GrayLevelNonUniformity',
    'logarithm_glrlm_GrayLevelNonUniformityNormalized',
    'logarithm_glrlm_GrayLevelVariance',
    'logarithm_glrlm_HighGrayLevelRunEmphasis',
    'logarithm_glrlm_LongRunEmphasis',
    'logarithm_glrlm_LongRunHighGrayLevelEmphasis',
    'logarithm_glrlm_LongRunLowGrayLevelEmphasis',
    'logarithm_glrlm_LowGrayLevelRunEmphasis',
    'logarithm_glrlm_RunEntropy',
    'logarithm_glrlm_RunLengthNonUniformity',
    'logarithm_glrlm_RunLengthNonUniformityNormalized',
    'logarithm_glrlm_RunPercentage',
    'logarithm_glrlm_RunVariance',
    'logarithm_glrlm_ShortRunEmphasis',
    'logarithm_glrlm_ShortRunHighGrayLevelEmphasis',
    'logarithm_glrlm_ShortRunLowGrayLevelEmphasis',
    'logarithm_glszm_GrayLevelNonUniformity',
    'logarithm_glszm_GrayLevelNonUniformityNormalized',
    'logarithm_glszm_GrayLevelVariance',
    'logarithm_glszm_HighGrayLevelZoneEmphasis',
    'logarithm_glszm_LargeAreaEmphasis',
    'logarithm_glszm_LargeAreaHighGrayLevelEmphasis',
    'logarithm_glszm_LargeAreaLowGrayLevelEmphasis',
    'logarithm_glszm_LowGrayLevelZoneEmphasis',
    'logarithm_glszm_SizeZoneNonUniformity',
    'logarithm_glszm_SizeZoneNonUniformityNormalized',
    'logarithm_glszm_SmallAreaEmphasis',
    'logarithm_glszm_SmallAreaHighGrayLevelEmphasis',
    'logarithm_glszm_SmallAreaLowGrayLevelEmphasis',
    'logarithm_glszm_ZoneEntropy',
    'logarithm_glszm_ZonePercentage',
    'logarithm_glszm_ZoneVariance',
    'logarithm_ngtdm_Busyness',
    'logarithm_ngtdm_Coarseness',
    'logarithm_ngtdm_Complexity',
    'logarithm_ngtdm_Contrast',
    'logarithm_ngtdm_Strength',
    'original_firstorder_10Percentile',
    'original_firstorder_90Percentile',
    'original_firstorder_Energy',
    'original_firstorder_Entropy',
    'original_firstorder_InterquartileRange',
    'original_firstorder_Kurtosis',
    'original_firstorder_Maximum',
    'original_firstorder_Mean',
    'original_firstorder_MeanAbsoluteDeviation',
    'original_firstorder_Median',
    'original_firstorder_Minimum',
    'original_firstorder_Range',
    'original_firstorder_RobustMeanAbsoluteDeviation',
    'original_firstorder_RootMeanSquared',
    'original_firstorder_Skewness',
    'original_firstorder_TotalEnergy',
    'original_firstorder_Uniformity',
    'original_firstorder_Variance',
    'original_glcm_Autocorrelation',
    'original_glcm_ClusterProminence',
    'original_glcm_ClusterShade',
    'original_glcm_ClusterTendency',
    'original_glcm_Contrast',
    'original_glcm_Correlation',
    'original_glcm_DifferenceAverage',
    'original_glcm_DifferenceEntropy',
    'original_glcm_DifferenceVariance',
    'original_glcm_Id',
    'original_glcm_Idm',
    'original_glcm_Idmn',
    'original_glcm_Idn',
    'original_glcm_Imc1',
    'original_glcm_Imc2',
    'original_glcm_InverseVariance',
    'original_glcm_JointAverage',
    'original_glcm_JointEnergy',
    'original_glcm_JointEntropy',
    'original_glcm_MaximumProbability',
    'original_glcm_SumEntropy',
    'original_glcm_SumSquares',
    'original_gldm_DependenceEntropy',
    'original_gldm_DependenceNonUniformity',
    'original_gldm_DependenceNonUniformityNormalized',
    'original_gldm_DependenceVariance',
    'original_gldm_GrayLevelNonUniformity',
    'original_gldm_GrayLevelVariance',
    'original_gldm_HighGrayLevelEmphasis',
    'original_gldm_LargeDependenceEmphasis',
    'original_gldm_LargeDependenceHighGrayLevelEmphasis',
    'original_gldm_LargeDependenceLowGrayLevelEmphasis',
    'original_gldm_LowGrayLevelEmphasis',
    'original_gldm_SmallDependenceEmphasis',
    'original_gldm_SmallDependenceHighGrayLevelEmphasis',
    'original_gldm_SmallDependenceLowGrayLevelEmphasis',
    'original_glrlm_GrayLevelNonUniformity',
    'original_glrlm_GrayLevelNonUniformityNormalized',
    'original_glrlm_GrayLevelVariance',
    'original_glrlm_HighGrayLevelRunEmphasis',
    'original_glrlm_LongRunEmphasis',
    'original_glrlm_LongRunHighGrayLevelEmphasis',
    'original_glrlm_LongRunLowGrayLevelEmphasis',
    'original_glrlm_LowGrayLevelRunEmphasis',
    'original_glrlm_RunEntropy',
    'original_glrlm_RunLengthNonUniformity',
    'original_glrlm_RunLengthNonUniformityNormalized',
    'original_glrlm_RunPercentage',
    'original_glrlm_RunVariance',
    'original_glrlm_ShortRunEmphasis',
    'original_glrlm_ShortRunHighGrayLevelEmphasis',
    'original_glrlm_ShortRunLowGrayLevelEmphasis',
    'original_glszm_GrayLevelNonUniformity',
    'original_glszm_GrayLevelNonUniformityNormalized',
    'original_glszm_GrayLevelVariance',
    'original_glszm_HighGrayLevelZoneEmphasis',
    'original_glszm_LargeAreaEmphasis',
    'original_glszm_LargeAreaHighGrayLevelEmphasis',
    'original_glszm_LargeAreaLowGrayLevelEmphasis',
    'original_glszm_LowGrayLevelZoneEmphasis',
    'original_glszm_SizeZoneNonUniformity',
    'original_glszm_SizeZoneNonUniformityNormalized',
    'original_glszm_SmallAreaEmphasis',
    'original_glszm_SmallAreaHighGrayLevelEmphasis',
    'original_glszm_SmallAreaLowGrayLevelEmphasis',
    'original_glszm_ZoneEntropy',
    'original_glszm_ZonePercentage',
    'original_glszm_ZoneVariance',
    'original_ngtdm_Busyness',
    'original_ngtdm_Coarseness',
    'original_ngtdm_Complexity',
    'original_ngtdm_Contrast',
    'original_ngtdm_Strength',
    'original_shape_Elongation',
    'original_shape_Flatness',
    'original_shape_LeastAxisLength',
    'original_shape_MajorAxisLength',
    'original_shape_Maximum2DDiameterColumn',
    'original_shape_Maximum2DDiameterRow',
    'original_shape_Maximum2DDiameterSlice',
    'original_shape_Maximum3DDiameter',
    'original_shape_MeshVolume',
    'original_shape_MinorAxisLength',
    'original_shape_Sphericity',
    'original_shape_SurfaceArea',
    'original_shape_SurfaceVolumeRatio',
    'original_shape_VoxelVolume',
    'square_firstorder_10Percentile',
    'square_firstorder_90Percentile',
    'square_firstorder_Energy',
    'square_firstorder_Entropy',
    'square_firstorder_InterquartileRange',
    'square_firstorder_Kurtosis',
    'square_firstorder_Maximum',
    'square_firstorder_Mean',
    'square_firstorder_MeanAbsoluteDeviation',
    'square_firstorder_Median',
    'square_firstorder_Minimum',
    'square_firstorder_Range',
    'square_firstorder_RobustMeanAbsoluteDeviation',
    'square_firstorder_RootMeanSquared',
    'square_firstorder_Skewness',
    'square_firstorder_TotalEnergy',
    'square_firstorder_Uniformity',
    'square_firstorder_Variance',
    'square_glcm_Autocorrelation',
    'square_glcm_ClusterProminence',
    'square_glcm_ClusterShade',
    'square_glcm_ClusterTendency',
    'square_glcm_Contrast',
    'square_glcm_Correlation',
    'square_glcm_DifferenceAverage',
    'square_glcm_DifferenceEntropy',
    'square_glcm_DifferenceVariance',
    'square_glcm_Id',
    'square_glcm_Idm',
    'square_glcm_Idmn',
    'square_glcm_Idn',
    'square_glcm_Imc1',
    'square_glcm_Imc2',
    'square_glcm_InverseVariance',
    'square_glcm_JointAverage',
    'square_glcm_JointEnergy',
    'square_glcm_JointEntropy',
    'square_glcm_MaximumProbability',
    'square_glcm_SumEntropy',
    'square_glcm_SumSquares',
    'square_gldm_DependenceEntropy',
    'square_gldm_DependenceNonUniformity',
    'square_gldm_DependenceNonUniformityNormalized',
    'square_gldm_DependenceVariance',
    'square_gldm_GrayLevelNonUniformity',
    'square_gldm_GrayLevelVariance',
    'square_gldm_HighGrayLevelEmphasis',
    'square_gldm_LargeDependenceEmphasis',
    'square_gldm_LargeDependenceHighGrayLevelEmphasis',
    'square_gldm_LargeDependenceLowGrayLevelEmphasis',
    'square_gldm_LowGrayLevelEmphasis',
    'square_gldm_SmallDependenceEmphasis',
    'square_gldm_SmallDependenceHighGrayLevelEmphasis',
    'square_gldm_SmallDependenceLowGrayLevelEmphasis',
    'square_glrlm_GrayLevelNonUniformity',
    'square_glrlm_GrayLevelNonUniformityNormalized',
    'square_glrlm_GrayLevelVariance',
    'square_glrlm_HighGrayLevelRunEmphasis',
    'square_glrlm_LongRunEmphasis',
    'square_glrlm_LongRunHighGrayLevelEmphasis',
    'square_glrlm_LongRunLowGrayLevelEmphasis',
    'square_glrlm_LowGrayLevelRunEmphasis',
    'square_glrlm_RunEntropy',
    'square_glrlm_RunLengthNonUniformity',
    'square_glrlm_RunLengthNonUniformityNormalized',
    'square_glrlm_RunPercentage',
    'square_glrlm_RunVariance',
    'square_glrlm_ShortRunEmphasis',
    'square_glrlm_ShortRunHighGrayLevelEmphasis',
    'square_glrlm_ShortRunLowGrayLevelEmphasis',
    'square_glszm_GrayLevelNonUniformity',
    'square_glszm_GrayLevelNonUniformityNormalized',
    'square_glszm_GrayLevelVariance',
    'square_glszm_HighGrayLevelZoneEmphasis',
    'square_glszm_LargeAreaEmphasis',
    'square_glszm_LargeAreaHighGrayLevelEmphasis',
    'square_glszm_LargeAreaLowGrayLevelEmphasis',
    'square_glszm_LowGrayLevelZoneEmphasis',
    'square_glszm_SizeZoneNonUniformity',
    'square_glszm_SizeZoneNonUniformityNormalized',
    'square_glszm_SmallAreaEmphasis',
    'square_glszm_SmallAreaHighGrayLevelEmphasis',
    'square_glszm_SmallAreaLowGrayLevelEmphasis',
    'square_glszm_ZoneEntropy',
    'square_glszm_ZonePercentage',
    'square_glszm_ZoneVariance',
    'square_ngtdm_Busyness',
    'square_ngtdm_Coarseness',
    'square_ngtdm_Complexity',
    'square_ngtdm_Contrast',
    'square_ngtdm_Strength',
    'squareroot_firstorder_10Percentile',
    'squareroot_firstorder_90Percentile',
    'squareroot_firstorder_Energy',
    'squareroot_firstorder_Entropy',
    'squareroot_firstorder_InterquartileRange',
    'squareroot_firstorder_Kurtosis',
    'squareroot_firstorder_Maximum',
    'squareroot_firstorder_Mean',
    'squareroot_firstorder_MeanAbsoluteDeviation',
    'squareroot_firstorder_Median',
    'squareroot_firstorder_Minimum',
    'squareroot_firstorder_Range',
    'squareroot_firstorder_RobustMeanAbsoluteDeviation',
    'squareroot_firstorder_RootMeanSquared',
    'squareroot_firstorder_Skewness',
    'squareroot_firstorder_TotalEnergy',
    'squareroot_firstorder_Uniformity',
    'squareroot_firstorder_Variance',
    'squareroot_glcm_Autocorrelation',
    'squareroot_glcm_ClusterProminence',
    'squareroot_glcm_ClusterShade',
    'squareroot_glcm_ClusterTendency',
    'squareroot_glcm_Contrast',
    'squareroot_glcm_Correlation',
    'squareroot_glcm_DifferenceAverage',
    'squareroot_glcm_DifferenceEntropy',
    'squareroot_glcm_DifferenceVariance',
    'squareroot_glcm_Id',
    'squareroot_glcm_Idm',
    'squareroot_glcm_Idmn',
    'squareroot_glcm_Idn',
    'squareroot_glcm_Imc1',
    'squareroot_glcm_Imc2',
    'squareroot_glcm_InverseVariance',
    'squareroot_glcm_JointAverage',
    'squareroot_glcm_JointEnergy',
    'squareroot_glcm_JointEntropy',
    'squareroot_glcm_MaximumProbability',
    'squareroot_glcm_SumEntropy',
    'squareroot_glcm_SumSquares',
    'squareroot_gldm_DependenceEntropy',
    'squareroot_gldm_DependenceNonUniformity',
    'squareroot_gldm_DependenceNonUniformityNormalized',
    'squareroot_gldm_DependenceVariance',
    'squareroot_gldm_GrayLevelNonUniformity',
    'squareroot_gldm_GrayLevelVariance',
    'squareroot_gldm_HighGrayLevelEmphasis',
    'squareroot_gldm_LargeDependenceEmphasis',
    'squareroot_gldm_LargeDependenceHighGrayLevelEmphasis',
    'squareroot_gldm_LargeDependenceLowGrayLevelEmphasis',
    'squareroot_gldm_LowGrayLevelEmphasis',
    'squareroot_gldm_SmallDependenceEmphasis',
    'squareroot_gldm_SmallDependenceHighGrayLevelEmphasis',
    'squareroot_gldm_SmallDependenceLowGrayLevelEmphasis',
    'squareroot_glrlm_GrayLevelNonUniformity',
    'squareroot_glrlm_GrayLevelNonUniformityNormalized',
    'squareroot_glrlm_GrayLevelVariance',
    'squareroot_glrlm_HighGrayLevelRunEmphasis',
    'squareroot_glrlm_LongRunEmphasis',
    'squareroot_glrlm_LongRunHighGrayLevelEmphasis',
    'squareroot_glrlm_LongRunLowGrayLevelEmphasis',
    'squareroot_glrlm_LowGrayLevelRunEmphasis',
    'squareroot_glrlm_RunEntropy',
    'squareroot_glrlm_RunLengthNonUniformity',
    'squareroot_glrlm_RunLengthNonUniformityNormalized',
    'squareroot_glrlm_RunPercentage',
    'squareroot_glrlm_RunVariance',
    'squareroot_glrlm_ShortRunEmphasis',
    'squareroot_glrlm_ShortRunHighGrayLevelEmphasis',
    'squareroot_glrlm_ShortRunLowGrayLevelEmphasis',
    'squareroot_glszm_GrayLevelNonUniformity',
    'squareroot_glszm_GrayLevelNonUniformityNormalized',
    'squareroot_glszm_GrayLevelVariance',
    'squareroot_glszm_HighGrayLevelZoneEmphasis',
    'squareroot_glszm_LargeAreaEmphasis',
    'squareroot_glszm_LargeAreaHighGrayLevelEmphasis',
    'squareroot_glszm_LargeAreaLowGrayLevelEmphasis',
    'squareroot_glszm_LowGrayLevelZoneEmphasis',
    'squareroot_glszm_SizeZoneNonUniformity',
    'squareroot_glszm_SizeZoneNonUniformityNormalized',
    'squareroot_glszm_SmallAreaEmphasis',
    'squareroot_glszm_SmallAreaHighGrayLevelEmphasis',
    'squareroot_glszm_SmallAreaLowGrayLevelEmphasis',
    'squareroot_glszm_ZoneEntropy',
    'squareroot_glszm_ZonePercentage',
    'squareroot_glszm_ZoneVariance',
    'squareroot_ngtdm_Busyness',
    'squareroot_ngtdm_Coarseness',
    'squareroot_ngtdm_Complexity',
    'squareroot_ngtdm_Contrast',
    'squareroot_ngtdm_Strength',
    'wavelet_HHH_firstorder_10Percentile',
    'wavelet_HHH_firstorder_90Percentile',
    'wavelet_HHH_firstorder_Energy',
    'wavelet_HHH_firstorder_Entropy',
    'wavelet_HHH_firstorder_InterquartileRange',
    'wavelet_HHH_firstorder_Kurtosis',
    'wavelet_HHH_firstorder_Maximum',
    'wavelet_HHH_firstorder_Mean',
    'wavelet_HHH_firstorder_MeanAbsoluteDeviation',
    'wavelet_HHH_firstorder_Median',
    'wavelet_HHH_firstorder_Minimum',
    'wavelet_HHH_firstorder_Range',
    'wavelet_HHH_firstorder_RobustMeanAbsoluteDeviation',
    'wavelet_HHH_firstorder_RootMeanSquared',
    'wavelet_HHH_firstorder_Skewness',
    'wavelet_HHH_firstorder_TotalEnergy',
    'wavelet_HHH_firstorder_Uniformity',
    'wavelet_HHH_firstorder_Variance',
    'wavelet_HHH_glcm_Autocorrelation',
    'wavelet_HHH_glcm_ClusterProminence',
    'wavelet_HHH_glcm_ClusterShade',
    'wavelet_HHH_glcm_ClusterTendency',
    'wavelet_HHH_glcm_Contrast',
    'wavelet_HHH_glcm_Correlation',
    'wavelet_HHH_glcm_DifferenceAverage',
    'wavelet_HHH_glcm_DifferenceEntropy',
    'wavelet_HHH_glcm_DifferenceVariance',
    'wavelet_HHH_glcm_Id',
    'wavelet_HHH_glcm_Idm',
    'wavelet_HHH_glcm_Idmn',
    'wavelet_HHH_glcm_Idn',
    'wavelet_HHH_glcm_Imc1',
    'wavelet_HHH_glcm_Imc2',
    'wavelet_HHH_glcm_InverseVariance',
    'wavelet_HHH_glcm_JointAverage',
    'wavelet_HHH_glcm_JointEnergy',
    'wavelet_HHH_glcm_JointEntropy',
    'wavelet_HHH_glcm_MaximumProbability',
    'wavelet_HHH_glcm_SumEntropy',
    'wavelet_HHH_glcm_SumSquares',
    'wavelet_HHH_gldm_DependenceEntropy',
    'wavelet_HHH_gldm_DependenceNonUniformity',
    'wavelet_HHH_gldm_DependenceNonUniformityNormalized',
    'wavelet_HHH_gldm_DependenceVariance',
    'wavelet_HHH_gldm_GrayLevelNonUniformity',
    'wavelet_HHH_gldm_GrayLevelVariance',
    'wavelet_HHH_gldm_HighGrayLevelEmphasis',
    'wavelet_HHH_gldm_LargeDependenceEmphasis',
    'wavelet_HHH_gldm_LargeDependenceHighGrayLevelEmphasis',
    'wavelet_HHH_gldm_LargeDependenceLowGrayLevelEmphasis',
    'wavelet_HHH_gldm_LowGrayLevelEmphasis',
    'wavelet_HHH_gldm_SmallDependenceEmphasis',
    'wavelet_HHH_gldm_SmallDependenceHighGrayLevelEmphasis',
    'wavelet_HHH_gldm_SmallDependenceLowGrayLevelEmphasis',
    'wavelet_HHH_glrlm_GrayLevelNonUniformity',
    'wavelet_HHH_glrlm_GrayLevelNonUniformityNormalized',
    'wavelet_HHH_glrlm_GrayLevelVariance',
    'wavelet_HHH_glrlm_HighGrayLevelRunEmphasis',
    'wavelet_HHH_glrlm_LongRunEmphasis',
    'wavelet_HHH_glrlm_LongRunHighGrayLevelEmphasis',
    'wavelet_HHH_glrlm_LongRunLowGrayLevelEmphasis',
    'wavelet_HHH_glrlm_LowGrayLevelRunEmphasis',
    'wavelet_HHH_glrlm_RunEntropy',
    'wavelet_HHH_glrlm_RunLengthNonUniformity',
    'wavelet_HHH_glrlm_RunLengthNonUniformityNormalized',
    'wavelet_HHH_glrlm_RunPercentage',
    'wavelet_HHH_glrlm_RunVariance',
    'wavelet_HHH_glrlm_ShortRunEmphasis',
    'wavelet_HHH_glrlm_ShortRunHighGrayLevelEmphasis',
    'wavelet_HHH_glrlm_ShortRunLowGrayLevelEmphasis',
    'wavelet_HHH_glszm_GrayLevelNonUniformity',
    'wavelet_HHH_glszm_GrayLevelNonUniformityNormalized',
    'wavelet_HHH_glszm_GrayLevelVariance',
    'wavelet_HHH_glszm_HighGrayLevelZoneEmphasis',
    'wavelet_HHH_glszm_LargeAreaEmphasis',
    'wavelet_HHH_glszm_LargeAreaHighGrayLevelEmphasis',
    'wavelet_HHH_glszm_LargeAreaLowGrayLevelEmphasis',
    'wavelet_HHH_glszm_LowGrayLevelZoneEmphasis',
    'wavelet_HHH_glszm_SizeZoneNonUniformity',
    'wavelet_HHH_glszm_SizeZoneNonUniformityNormalized',
    'wavelet_HHH_glszm_SmallAreaEmphasis',
    'wavelet_HHH_glszm_SmallAreaHighGrayLevelEmphasis',
    'wavelet_HHH_glszm_SmallAreaLowGrayLevelEmphasis',
    'wavelet_HHH_glszm_ZoneEntropy',
    'wavelet_HHH_glszm_ZonePercentage',
    'wavelet_HHH_glszm_ZoneVariance',
    'wavelet_HHH_ngtdm_Busyness',
    'wavelet_HHH_ngtdm_Coarseness',
    'wavelet_HHH_ngtdm_Complexity',
    'wavelet_HHH_ngtdm_Contrast',
    'wavelet_HHH_ngtdm_Strength',
    'wavelet_HHL_firstorder_10Percentile',
    'wavelet_HHL_firstorder_90Percentile',
    'wavelet_HHL_firstorder_Energy',
    'wavelet_HHL_firstorder_Entropy',
    'wavelet_HHL_firstorder_InterquartileRange',
    'wavelet_HHL_firstorder_Kurtosis',
    'wavelet_HHL_firstorder_Maximum',
    'wavelet_HHL_firstorder_Mean',
    'wavelet_HHL_firstorder_MeanAbsoluteDeviation',
    'wavelet_HHL_firstorder_Median',
    'wavelet_HHL_firstorder_Minimum',
    'wavelet_HHL_firstorder_Range',
    'wavelet_HHL_firstorder_RobustMeanAbsoluteDeviation',
    'wavelet_HHL_firstorder_RootMeanSquared',
    'wavelet_HHL_firstorder_Skewness',
    'wavelet_HHL_firstorder_TotalEnergy',
    'wavelet_HHL_firstorder_Uniformity',
    'wavelet_HHL_firstorder_Variance',
    'wavelet_HHL_glcm_Autocorrelation',
    'wavelet_HHL_glcm_ClusterProminence',
    'wavelet_HHL_glcm_ClusterShade',
    'wavelet_HHL_glcm_ClusterTendency',
    'wavelet_HHL_glcm_Contrast',
    'wavelet_HHL_glcm_Correlation',
    'wavelet_HHL_glcm_DifferenceAverage',
    'wavelet_HHL_glcm_DifferenceEntropy',
    'wavelet_HHL_glcm_DifferenceVariance',
    'wavelet_HHL_glcm_Id',
    'wavelet_HHL_glcm_Idm',
    'wavelet_HHL_glcm_Idmn',
    'wavelet_HHL_glcm_Idn',
    'wavelet_HHL_glcm_Imc1',
    'wavelet_HHL_glcm_Imc2',
    'wavelet_HHL_glcm_InverseVariance',
    'wavelet_HHL_glcm_JointAverage',
    'wavelet_HHL_glcm_JointEnergy',
    'wavelet_HHL_glcm_JointEntropy',
    'wavelet_HHL_glcm_MaximumProbability',
    'wavelet_HHL_glcm_SumEntropy',
    'wavelet_HHL_glcm_SumSquares',
    'wavelet_HHL_gldm_DependenceEntropy',
    'wavelet_HHL_gldm_DependenceNonUniformity',
    'wavelet_HHL_gldm_DependenceNonUniformityNormalized',
    'wavelet_HHL_gldm_DependenceVariance',
    'wavelet_HHL_gldm_GrayLevelNonUniformity',
    'wavelet_HHL_gldm_GrayLevelVariance',
    'wavelet_HHL_gldm_HighGrayLevelEmphasis',
    'wavelet_HHL_gldm_LargeDependenceEmphasis',
    'wavelet_HHL_gldm_LargeDependenceHighGrayLevelEmphasis',
    'wavelet_HHL_gldm_LargeDependenceLowGrayLevelEmphasis',
    'wavelet_HHL_gldm_LowGrayLevelEmphasis',
    'wavelet_HHL_gldm_SmallDependenceEmphasis',
    'wavelet_HHL_gldm_SmallDependenceHighGrayLevelEmphasis',
    'wavelet_HHL_gldm_SmallDependenceLowGrayLevelEmphasis',
    'wavelet_HHL_glrlm_GrayLevelNonUniformity',
    'wavelet_HHL_glrlm_GrayLevelNonUniformityNormalized',
    'wavelet_HHL_glrlm_GrayLevelVariance',
    'wavelet_HHL_glrlm_HighGrayLevelRunEmphasis',
    'wavelet_HHL_glrlm_LongRunEmphasis',
    'wavelet_HHL_glrlm_LongRunHighGrayLevelEmphasis',
    'wavelet_HHL_glrlm_LongRunLowGrayLevelEmphasis',
    'wavelet_HHL_glrlm_LowGrayLevelRunEmphasis',
    'wavelet_HHL_glrlm_RunEntropy',
    'wavelet_HHL_glrlm_RunLengthNonUniformity',
    'wavelet_HHL_glrlm_RunLengthNonUniformityNormalized',
    'wavelet_HHL_glrlm_RunPercentage',
    'wavelet_HHL_glrlm_RunVariance',
    'wavelet_HHL_glrlm_ShortRunEmphasis',
    'wavelet_HHL_glrlm_ShortRunHighGrayLevelEmphasis',
    'wavelet_HHL_glrlm_ShortRunLowGrayLevelEmphasis',
    'wavelet_HHL_glszm_GrayLevelNonUniformity',
    'wavelet_HHL_glszm_GrayLevelNonUniformityNormalized',
    'wavelet_HHL_glszm_GrayLevelVariance',
    'wavelet_HHL_glszm_HighGrayLevelZoneEmphasis',
    'wavelet_HHL_glszm_LargeAreaEmphasis',
    'wavelet_HHL_glszm_LargeAreaHighGrayLevelEmphasis',
    'wavelet_HHL_glszm_LargeAreaLowGrayLevelEmphasis',
    'wavelet_HHL_glszm_LowGrayLevelZoneEmphasis',
    'wavelet_HHL_glszm_SizeZoneNonUniformity',
    'wavelet_HHL_glszm_SizeZoneNonUniformityNormalized',
    'wavelet_HHL_glszm_SmallAreaEmphasis',
    'wavelet_HHL_glszm_SmallAreaHighGrayLevelEmphasis',
    'wavelet_HHL_glszm_SmallAreaLowGrayLevelEmphasis',
    'wavelet_HHL_glszm_ZoneEntropy',
    'wavelet_HHL_glszm_ZonePercentage',
    'wavelet_HHL_glszm_ZoneVariance',
    'wavelet_HHL_ngtdm_Busyness',
    'wavelet_HHL_ngtdm_Coarseness',
    'wavelet_HHL_ngtdm_Complexity',
    'wavelet_HHL_ngtdm_Contrast',
    'wavelet_HHL_ngtdm_Strength',
    'wavelet_HLH_firstorder_10Percentile',
    'wavelet_HLH_firstorder_90Percentile',
    'wavelet_HLH_firstorder_Energy',
    'wavelet_HLH_firstorder_Entropy',
    'wavelet_HLH_firstorder_InterquartileRange',
    'wavelet_HLH_firstorder_Kurtosis',
    'wavelet_HLH_firstorder_Maximum',
    'wavelet_HLH_firstorder_Mean',
    'wavelet_HLH_firstorder_MeanAbsoluteDeviation',
    'wavelet_HLH_firstorder_Median',
    'wavelet_HLH_firstorder_Minimum',
    'wavelet_HLH_firstorder_Range',
    'wavelet_HLH_firstorder_RobustMeanAbsoluteDeviation',
    'wavelet_HLH_firstorder_RootMeanSquared',
    'wavelet_HLH_firstorder_Skewness',
    'wavelet_HLH_firstorder_TotalEnergy',
    'wavelet_HLH_firstorder_Uniformity',
    'wavelet_HLH_firstorder_Variance',
    'wavelet_HLH_glcm_Autocorrelation',
    'wavelet_HLH_glcm_ClusterProminence',
    'wavelet_HLH_glcm_ClusterShade',
    'wavelet_HLH_glcm_ClusterTendency',
    'wavelet_HLH_glcm_Contrast',
    'wavelet_HLH_glcm_Correlation',
    'wavelet_HLH_glcm_DifferenceAverage',
    'wavelet_HLH_glcm_DifferenceEntropy',
    'wavelet_HLH_glcm_DifferenceVariance',
    'wavelet_HLH_glcm_Id',
    'wavelet_HLH_glcm_Idm',
    'wavelet_HLH_glcm_Idmn',
    'wavelet_HLH_glcm_Idn',
    'wavelet_HLH_glcm_Imc1',
    'wavelet_HLH_glcm_Imc2',
    'wavelet_HLH_glcm_InverseVariance',
    'wavelet_HLH_glcm_JointAverage',
    'wavelet_HLH_glcm_JointEnergy',
    'wavelet_HLH_glcm_JointEntropy',
    'wavelet_HLH_glcm_MaximumProbability',
    'wavelet_HLH_glcm_SumEntropy',
    'wavelet_HLH_glcm_SumSquares',
    'wavelet_HLH_gldm_DependenceEntropy',
    'wavelet_HLH_gldm_DependenceNonUniformity',
    'wavelet_HLH_gldm_DependenceNonUniformityNormalized',
    'wavelet_HLH_gldm_DependenceVariance',
    'wavelet_HLH_gldm_GrayLevelNonUniformity',
    'wavelet_HLH_gldm_GrayLevelVariance',
    'wavelet_HLH_gldm_HighGrayLevelEmphasis',
    'wavelet_HLH_gldm_LargeDependenceEmphasis',
    'wavelet_HLH_gldm_LargeDependenceHighGrayLevelEmphasis',
    'wavelet_HLH_gldm_LargeDependenceLowGrayLevelEmphasis',
    'wavelet_HLH_gldm_LowGrayLevelEmphasis',
    'wavelet_HLH_gldm_SmallDependenceEmphasis',
    'wavelet_HLH_gldm_SmallDependenceHighGrayLevelEmphasis',
    'wavelet_HLH_gldm_SmallDependenceLowGrayLevelEmphasis',
    'wavelet_HLH_glrlm_GrayLevelNonUniformity',
    'wavelet_HLH_glrlm_GrayLevelNonUniformityNormalized',
    'wavelet_HLH_glrlm_GrayLevelVariance',
    'wavelet_HLH_glrlm_HighGrayLevelRunEmphasis',
    'wavelet_HLH_glrlm_LongRunEmphasis',
    'wavelet_HLH_glrlm_LongRunHighGrayLevelEmphasis',
    'wavelet_HLH_glrlm_LongRunLowGrayLevelEmphasis',
    'wavelet_HLH_glrlm_LowGrayLevelRunEmphasis',
    'wavelet_HLH_glrlm_RunEntropy',
    'wavelet_HLH_glrlm_RunLengthNonUniformity',
    'wavelet_HLH_glrlm_RunLengthNonUniformityNormalized',
    'wavelet_HLH_glrlm_RunPercentage',
    'wavelet_HLH_glrlm_RunVariance',
    'wavelet_HLH_glrlm_ShortRunEmphasis',
    'wavelet_HLH_glrlm_ShortRunHighGrayLevelEmphasis',
    'wavelet_HLH_glrlm_ShortRunLowGrayLevelEmphasis',
    'wavelet_HLH_glszm_GrayLevelNonUniformity',
    'wavelet_HLH_glszm_GrayLevelNonUniformityNormalized',
    'wavelet_HLH_glszm_GrayLevelVariance',
    'wavelet_HLH_glszm_HighGrayLevelZoneEmphasis',
    'wavelet_HLH_glszm_LargeAreaEmphasis',
    'wavelet_HLH_glszm_LargeAreaHighGrayLevelEmphasis',
    'wavelet_HLH_glszm_LargeAreaLowGrayLevelEmphasis',
    'wavelet_HLH_glszm_LowGrayLevelZoneEmphasis',
    'wavelet_HLH_glszm_SizeZoneNonUniformity',
    'wavelet_HLH_glszm_SizeZoneNonUniformityNormalized',
    'wavelet_HLH_glszm_SmallAreaEmphasis',
    'wavelet_HLH_glszm_SmallAreaHighGrayLevelEmphasis',
    'wavelet_HLH_glszm_SmallAreaLowGrayLevelEmphasis',
    'wavelet_HLH_glszm_ZoneEntropy',
    'wavelet_HLH_glszm_ZonePercentage',
    'wavelet_HLH_glszm_ZoneVariance',
    'wavelet_HLH_ngtdm_Busyness',
    'wavelet_HLH_ngtdm_Coarseness',
    'wavelet_HLH_ngtdm_Complexity',
    'wavelet_HLH_ngtdm_Contrast',
    'wavelet_HLH_ngtdm_Strength',
    'wavelet_HLL_firstorder_10Percentile',
    'wavelet_HLL_firstorder_90Percentile',
    'wavelet_HLL_firstorder_Energy',
    'wavelet_HLL_firstorder_Entropy',
    'wavelet_HLL_firstorder_InterquartileRange',
    'wavelet_HLL_firstorder_Kurtosis',
    'wavelet_HLL_firstorder_Maximum',
    'wavelet_HLL_firstorder_Mean',
    'wavelet_HLL_firstorder_MeanAbsoluteDeviation',
    'wavelet_HLL_firstorder_Median',
    'wavelet_HLL_firstorder_Minimum',
    'wavelet_HLL_firstorder_Range',
    'wavelet_HLL_firstorder_RobustMeanAbsoluteDeviation',
    'wavelet_HLL_firstorder_RootMeanSquared',
    'wavelet_HLL_firstorder_Skewness',
    'wavelet_HLL_firstorder_TotalEnergy',
    'wavelet_HLL_firstorder_Uniformity',
    'wavelet_HLL_firstorder_Variance',
    'wavelet_HLL_glcm_Autocorrelation',
    'wavelet_HLL_glcm_ClusterProminence',
    'wavelet_HLL_glcm_ClusterShade',
    'wavelet_HLL_glcm_ClusterTendency',
    'wavelet_HLL_glcm_Contrast',
    'wavelet_HLL_glcm_Correlation',
    'wavelet_HLL_glcm_DifferenceAverage',
    'wavelet_HLL_glcm_DifferenceEntropy',
    'wavelet_HLL_glcm_DifferenceVariance',
    'wavelet_HLL_glcm_Id',
    'wavelet_HLL_glcm_Idm',
    'wavelet_HLL_glcm_Idmn',
    'wavelet_HLL_glcm_Idn',
    'wavelet_HLL_glcm_Imc1',
    'wavelet_HLL_glcm_Imc2',
    'wavelet_HLL_glcm_InverseVariance',
    'wavelet_HLL_glcm_JointAverage',
    'wavelet_HLL_glcm_JointEnergy',
    'wavelet_HLL_glcm_JointEntropy',
    'wavelet_HLL_glcm_MaximumProbability',
    'wavelet_HLL_glcm_SumEntropy',
    'wavelet_HLL_glcm_SumSquares',
    'wavelet_HLL_gldm_DependenceEntropy',
    'wavelet_HLL_gldm_DependenceNonUniformity',
    'wavelet_HLL_gldm_DependenceNonUniformityNormalized',
    'wavelet_HLL_gldm_DependenceVariance',
    'wavelet_HLL_gldm_GrayLevelNonUniformity',
    'wavelet_HLL_gldm_GrayLevelVariance',
    'wavelet_HLL_gldm_HighGrayLevelEmphasis',
    'wavelet_HLL_gldm_LargeDependenceEmphasis',
    'wavelet_HLL_gldm_LargeDependenceHighGrayLevelEmphasis',
    'wavelet_HLL_gldm_LargeDependenceLowGrayLevelEmphasis',
    'wavelet_HLL_gldm_LowGrayLevelEmphasis',
    'wavelet_HLL_gldm_SmallDependenceEmphasis',
    'wavelet_HLL_gldm_SmallDependenceHighGrayLevelEmphasis',
    'wavelet_HLL_gldm_SmallDependenceLowGrayLevelEmphasis',
    'wavelet_HLL_glrlm_GrayLevelNonUniformity',
    'wavelet_HLL_glrlm_GrayLevelNonUniformityNormalized',
    'wavelet_HLL_glrlm_GrayLevelVariance',
    'wavelet_HLL_glrlm_HighGrayLevelRunEmphasis',
    'wavelet_HLL_glrlm_LongRunEmphasis',
    'wavelet_HLL_glrlm_LongRunHighGrayLevelEmphasis',
    'wavelet_HLL_glrlm_LongRunLowGrayLevelEmphasis',
    'wavelet_HLL_glrlm_LowGrayLevelRunEmphasis',
    'wavelet_HLL_glrlm_RunEntropy',
    'wavelet_HLL_glrlm_RunLengthNonUniformity',
    'wavelet_HLL_glrlm_RunLengthNonUniformityNormalized',
    'wavelet_HLL_glrlm_RunPercentage',
    'wavelet_HLL_glrlm_RunVariance',
    'wavelet_HLL_glrlm_ShortRunEmphasis',
    'wavelet_HLL_glrlm_ShortRunHighGrayLevelEmphasis',
    'wavelet_HLL_glrlm_ShortRunLowGrayLevelEmphasis',
    'wavelet_HLL_glszm_GrayLevelNonUniformity',
    'wavelet_HLL_glszm_GrayLevelNonUniformityNormalized',
    'wavelet_HLL_glszm_GrayLevelVariance',
    'wavelet_HLL_glszm_HighGrayLevelZoneEmphasis',
    'wavelet_HLL_glszm_LargeAreaEmphasis',
    'wavelet_HLL_glszm_LargeAreaHighGrayLevelEmphasis',
    'wavelet_HLL_glszm_LargeAreaLowGrayLevelEmphasis',
    'wavelet_HLL_glszm_LowGrayLevelZoneEmphasis',
    'wavelet_HLL_glszm_SizeZoneNonUniformity',
    'wavelet_HLL_glszm_SizeZoneNonUniformityNormalized',
    'wavelet_HLL_glszm_SmallAreaEmphasis',
    'wavelet_HLL_glszm_SmallAreaHighGrayLevelEmphasis',
    'wavelet_HLL_glszm_SmallAreaLowGrayLevelEmphasis',
    'wavelet_HLL_glszm_ZoneEntropy',
    'wavelet_HLL_glszm_ZonePercentage',
    'wavelet_HLL_glszm_ZoneVariance',
    'wavelet_HLL_ngtdm_Busyness',
    'wavelet_HLL_ngtdm_Coarseness',
    'wavelet_HLL_ngtdm_Complexity',
    'wavelet_HLL_ngtdm_Contrast',
    'wavelet_HLL_ngtdm_Strength',
    'wavelet_LHH_firstorder_10Percentile',
    'wavelet_LHH_firstorder_90Percentile',
    'wavelet_LHH_firstorder_Energy',
    'wavelet_LHH_firstorder_Entropy',
    'wavelet_LHH_firstorder_InterquartileRange',
    'wavelet_LHH_firstorder_Kurtosis',
    'wavelet_LHH_firstorder_Maximum',
    'wavelet_LHH_firstorder_Mean',
    'wavelet_LHH_firstorder_MeanAbsoluteDeviation',
    'wavelet_LHH_firstorder_Median',
    'wavelet_LHH_firstorder_Minimum',
    'wavelet_LHH_firstorder_Range',
    'wavelet_LHH_firstorder_RobustMeanAbsoluteDeviation',
    'wavelet_LHH_firstorder_RootMeanSquared',
    'wavelet_LHH_firstorder_Skewness',
    'wavelet_LHH_firstorder_TotalEnergy',
    'wavelet_LHH_firstorder_Uniformity',
    'wavelet_LHH_firstorder_Variance',
    'wavelet_LHH_glcm_Autocorrelation',
    'wavelet_LHH_glcm_ClusterProminence',
    'wavelet_LHH_glcm_ClusterShade',
    'wavelet_LHH_glcm_ClusterTendency',
    'wavelet_LHH_glcm_Contrast',
    'wavelet_LHH_glcm_Correlation',
    'wavelet_LHH_glcm_DifferenceAverage',
    'wavelet_LHH_glcm_DifferenceEntropy',
    'wavelet_LHH_glcm_DifferenceVariance',
    'wavelet_LHH_glcm_Id',
    'wavelet_LHH_glcm_Idm',
    'wavelet_LHH_glcm_Idmn',
    'wavelet_LHH_glcm_Idn',
    'wavelet_LHH_glcm_Imc1',
    'wavelet_LHH_glcm_Imc2',
    'wavelet_LHH_glcm_InverseVariance',
    'wavelet_LHH_glcm_JointAverage',
    'wavelet_LHH_glcm_JointEnergy',
    'wavelet_LHH_glcm_JointEntropy',
    'wavelet_LHH_glcm_MaximumProbability',
    'wavelet_LHH_glcm_SumEntropy',
    'wavelet_LHH_glcm_SumSquares',
    'wavelet_LHH_gldm_DependenceEntropy',
    'wavelet_LHH_gldm_DependenceNonUniformity',
    'wavelet_LHH_gldm_DependenceNonUniformityNormalized',
    'wavelet_LHH_gldm_DependenceVariance',
    'wavelet_LHH_gldm_GrayLevelNonUniformity',
    'wavelet_LHH_gldm_GrayLevelVariance',
    'wavelet_LHH_gldm_HighGrayLevelEmphasis',
    'wavelet_LHH_gldm_LargeDependenceEmphasis',
    'wavelet_LHH_gldm_LargeDependenceHighGrayLevelEmphasis',
    'wavelet_LHH_gldm_LargeDependenceLowGrayLevelEmphasis',
    'wavelet_LHH_gldm_LowGrayLevelEmphasis',
    'wavelet_LHH_gldm_SmallDependenceEmphasis',
    'wavelet_LHH_gldm_SmallDependenceHighGrayLevelEmphasis',
    'wavelet_LHH_gldm_SmallDependenceLowGrayLevelEmphasis',
    'wavelet_LHH_glrlm_GrayLevelNonUniformity',
    'wavelet_LHH_glrlm_GrayLevelNonUniformityNormalized',
    'wavelet_LHH_glrlm_GrayLevelVariance',
    'wavelet_LHH_glrlm_HighGrayLevelRunEmphasis',
    'wavelet_LHH_glrlm_LongRunEmphasis',
    'wavelet_LHH_glrlm_LongRunHighGrayLevelEmphasis',
    'wavelet_LHH_glrlm_LongRunLowGrayLevelEmphasis',
    'wavelet_LHH_glrlm_LowGrayLevelRunEmphasis',
    'wavelet_LHH_glrlm_RunEntropy',
    'wavelet_LHH_glrlm_RunLengthNonUniformity',
    'wavelet_LHH_glrlm_RunLengthNonUniformityNormalized',
    'wavelet_LHH_glrlm_RunPercentage',
    'wavelet_LHH_glrlm_RunVariance',
    'wavelet_LHH_glrlm_ShortRunEmphasis',
    'wavelet_LHH_glrlm_ShortRunHighGrayLevelEmphasis',
    'wavelet_LHH_glrlm_ShortRunLowGrayLevelEmphasis',
    'wavelet_LHH_glszm_GrayLevelNonUniformity',
    'wavelet_LHH_glszm_GrayLevelNonUniformityNormalized',
    'wavelet_LHH_glszm_GrayLevelVariance',
    'wavelet_LHH_glszm_HighGrayLevelZoneEmphasis',
    'wavelet_LHH_glszm_LargeAreaEmphasis',
    'wavelet_LHH_glszm_LargeAreaHighGrayLevelEmphasis',
    'wavelet_LHH_glszm_LargeAreaLowGrayLevelEmphasis',
    'wavelet_LHH_glszm_LowGrayLevelZoneEmphasis',
    'wavelet_LHH_glszm_SizeZoneNonUniformity',
    'wavelet_LHH_glszm_SizeZoneNonUniformityNormalized',
    'wavelet_LHH_glszm_SmallAreaEmphasis',
    'wavelet_LHH_glszm_SmallAreaHighGrayLevelEmphasis',
    'wavelet_LHH_glszm_SmallAreaLowGrayLevelEmphasis',
    'wavelet_LHH_glszm_ZoneEntropy',
    'wavelet_LHH_glszm_ZonePercentage',
    'wavelet_LHH_glszm_ZoneVariance',
    'wavelet_LHH_ngtdm_Busyness',
    'wavelet_LHH_ngtdm_Coarseness',
    'wavelet_LHH_ngtdm_Complexity',
    'wavelet_LHH_ngtdm_Contrast',
    'wavelet_LHH_ngtdm_Strength',
    'wavelet_LHL_firstorder_10Percentile',
    'wavelet_LHL_firstorder_90Percentile',
    'wavelet_LHL_firstorder_Energy',
    'wavelet_LHL_firstorder_Entropy',
    'wavelet_LHL_firstorder_InterquartileRange',
    'wavelet_LHL_firstorder_Kurtosis',
    'wavelet_LHL_firstorder_Maximum',
    'wavelet_LHL_firstorder_Mean',
    'wavelet_LHL_firstorder_MeanAbsoluteDeviation',
    'wavelet_LHL_firstorder_Median',
    'wavelet_LHL_firstorder_Minimum',
    'wavelet_LHL_firstorder_Range',
    'wavelet_LHL_firstorder_RobustMeanAbsoluteDeviation',
    'wavelet_LHL_firstorder_RootMeanSquared',
    'wavelet_LHL_firstorder_Skewness',
    'wavelet_LHL_firstorder_TotalEnergy',
    'wavelet_LHL_firstorder_Uniformity',
    'wavelet_LHL_firstorder_Variance',
    'wavelet_LHL_glcm_Autocorrelation',
    'wavelet_LHL_glcm_ClusterProminence',
    'wavelet_LHL_glcm_ClusterShade',
    'wavelet_LHL_glcm_ClusterTendency',
    'wavelet_LHL_glcm_Contrast',
    'wavelet_LHL_glcm_Correlation',
    'wavelet_LHL_glcm_DifferenceAverage',
    'wavelet_LHL_glcm_DifferenceEntropy',
    'wavelet_LHL_glcm_DifferenceVariance',
    'wavelet_LHL_glcm_Id',
    'wavelet_LHL_glcm_Idm',
    'wavelet_LHL_glcm_Idmn',
    'wavelet_LHL_glcm_Idn',
    'wavelet_LHL_glcm_Imc1',
    'wavelet_LHL_glcm_Imc2',
    'wavelet_LHL_glcm_InverseVariance',
    'wavelet_LHL_glcm_JointAverage',
    'wavelet_LHL_glcm_JointEnergy',
    'wavelet_LHL_glcm_JointEntropy',
    'wavelet_LHL_glcm_MaximumProbability',
    'wavelet_LHL_glcm_SumEntropy',
    'wavelet_LHL_glcm_SumSquares',
    'wavelet_LHL_gldm_DependenceEntropy',
    'wavelet_LHL_gldm_DependenceNonUniformity',
    'wavelet_LHL_gldm_DependenceNonUniformityNormalized',
    'wavelet_LHL_gldm_DependenceVariance',
    'wavelet_LHL_gldm_GrayLevelNonUniformity',
    'wavelet_LHL_gldm_GrayLevelVariance',
    'wavelet_LHL_gldm_HighGrayLevelEmphasis',
    'wavelet_LHL_gldm_LargeDependenceEmphasis',
    'wavelet_LHL_gldm_LargeDependenceHighGrayLevelEmphasis',
    'wavelet_LHL_gldm_LargeDependenceLowGrayLevelEmphasis',
    'wavelet_LHL_gldm_LowGrayLevelEmphasis',
    'wavelet_LHL_gldm_SmallDependenceEmphasis',
    'wavelet_LHL_gldm_SmallDependenceHighGrayLevelEmphasis',
    'wavelet_LHL_gldm_SmallDependenceLowGrayLevelEmphasis',
    'wavelet_LHL_glrlm_GrayLevelNonUniformity',
    'wavelet_LHL_glrlm_GrayLevelNonUniformityNormalized',
    'wavelet_LHL_glrlm_GrayLevelVariance',
    'wavelet_LHL_glrlm_HighGrayLevelRunEmphasis',
    'wavelet_LHL_glrlm_LongRunEmphasis',
    'wavelet_LHL_glrlm_LongRunHighGrayLevelEmphasis',
    'wavelet_LHL_glrlm_LongRunLowGrayLevelEmphasis',
    'wavelet_LHL_glrlm_LowGrayLevelRunEmphasis',
    'wavelet_LHL_glrlm_RunEntropy',
    'wavelet_LHL_glrlm_RunLengthNonUniformity',
    'wavelet_LHL_glrlm_RunLengthNonUniformityNormalized',
    'wavelet_LHL_glrlm_RunPercentage',
    'wavelet_LHL_glrlm_RunVariance',
    'wavelet_LHL_glrlm_ShortRunEmphasis',
    'wavelet_LHL_glrlm_ShortRunHighGrayLevelEmphasis',
    'wavelet_LHL_glrlm_ShortRunLowGrayLevelEmphasis',
    'wavelet_LHL_glszm_GrayLevelNonUniformity',
    'wavelet_LHL_glszm_GrayLevelNonUniformityNormalized',
    'wavelet_LHL_glszm_GrayLevelVariance',
    'wavelet_LHL_glszm_HighGrayLevelZoneEmphasis',
    'wavelet_LHL_glszm_LargeAreaEmphasis',
    'wavelet_LHL_glszm_LargeAreaHighGrayLevelEmphasis',
    'wavelet_LHL_glszm_LargeAreaLowGrayLevelEmphasis',
    'wavelet_LHL_glszm_LowGrayLevelZoneEmphasis',
    'wavelet_LHL_glszm_SizeZoneNonUniformity',
    'wavelet_LHL_glszm_SizeZoneNonUniformityNormalized',
    'wavelet_LHL_glszm_SmallAreaEmphasis',
    'wavelet_LHL_glszm_SmallAreaHighGrayLevelEmphasis',
    'wavelet_LHL_glszm_SmallAreaLowGrayLevelEmphasis',
    'wavelet_LHL_glszm_ZoneEntropy',
    'wavelet_LHL_glszm_ZonePercentage',
    'wavelet_LHL_glszm_ZoneVariance',
    'wavelet_LHL_ngtdm_Busyness',
    'wavelet_LHL_ngtdm_Coarseness',
    'wavelet_LHL_ngtdm_Complexity',
    'wavelet_LHL_ngtdm_Contrast',
    'wavelet_LHL_ngtdm_Strength',
    'wavelet_LLH_firstorder_10Percentile',
    'wavelet_LLH_firstorder_90Percentile',
    'wavelet_LLH_firstorder_Energy',
    'wavelet_LLH_firstorder_Entropy',
    'wavelet_LLH_firstorder_InterquartileRange',
    'wavelet_LLH_firstorder_Kurtosis',
    'wavelet_LLH_firstorder_Maximum',
    'wavelet_LLH_firstorder_Mean',
    'wavelet_LLH_firstorder_MeanAbsoluteDeviation',
    'wavelet_LLH_firstorder_Median',
    'wavelet_LLH_firstorder_Minimum',
    'wavelet_LLH_firstorder_Range',
    'wavelet_LLH_firstorder_RobustMeanAbsoluteDeviation',
    'wavelet_LLH_firstorder_RootMeanSquared',
    'wavelet_LLH_firstorder_Skewness',
    'wavelet_LLH_firstorder_TotalEnergy',
    'wavelet_LLH_firstorder_Uniformity',
    'wavelet_LLH_firstorder_Variance',
    'wavelet_LLH_glcm_Autocorrelation',
    'wavelet_LLH_glcm_ClusterProminence',
    'wavelet_LLH_glcm_ClusterShade',
    'wavelet_LLH_glcm_ClusterTendency',
    'wavelet_LLH_glcm_Contrast',
    'wavelet_LLH_glcm_Correlation',
    'wavelet_LLH_glcm_DifferenceAverage',
    'wavelet_LLH_glcm_DifferenceEntropy',
    'wavelet_LLH_glcm_DifferenceVariance',
    'wavelet_LLH_glcm_Id',
    'wavelet_LLH_glcm_Idm',
    'wavelet_LLH_glcm_Idmn',
    'wavelet_LLH_glcm_Idn',
    'wavelet_LLH_glcm_Imc1',
    'wavelet_LLH_glcm_Imc2',
    'wavelet_LLH_glcm_InverseVariance',
    'wavelet_LLH_glcm_JointAverage',
    'wavelet_LLH_glcm_JointEnergy',
    'wavelet_LLH_glcm_JointEntropy',
    'wavelet_LLH_glcm_MaximumProbability',
    'wavelet_LLH_glcm_SumEntropy',
    'wavelet_LLH_glcm_SumSquares',
    'wavelet_LLH_gldm_DependenceEntropy',
    'wavelet_LLH_gldm_DependenceNonUniformity',
    'wavelet_LLH_gldm_DependenceNonUniformityNormalized',
    'wavelet_LLH_gldm_DependenceVariance',
    'wavelet_LLH_gldm_GrayLevelNonUniformity',
    'wavelet_LLH_gldm_GrayLevelVariance',
    'wavelet_LLH_gldm_HighGrayLevelEmphasis',
    'wavelet_LLH_gldm_LargeDependenceEmphasis',
    'wavelet_LLH_gldm_LargeDependenceHighGrayLevelEmphasis',
    'wavelet_LLH_gldm_LargeDependenceLowGrayLevelEmphasis',
    'wavelet_LLH_gldm_LowGrayLevelEmphasis',
    'wavelet_LLH_gldm_SmallDependenceEmphasis',
    'wavelet_LLH_gldm_SmallDependenceHighGrayLevelEmphasis',
    'wavelet_LLH_gldm_SmallDependenceLowGrayLevelEmphasis',
    'wavelet_LLH_glrlm_GrayLevelNonUniformity',
    'wavelet_LLH_glrlm_GrayLevelNonUniformityNormalized',
    'wavelet_LLH_glrlm_GrayLevelVariance',
    'wavelet_LLH_glrlm_HighGrayLevelRunEmphasis',
    'wavelet_LLH_glrlm_LongRunEmphasis',
    'wavelet_LLH_glrlm_LongRunHighGrayLevelEmphasis',
    'wavelet_LLH_glrlm_LongRunLowGrayLevelEmphasis',
    'wavelet_LLH_glrlm_LowGrayLevelRunEmphasis',
    'wavelet_LLH_glrlm_RunEntropy',
    'wavelet_LLH_glrlm_RunLengthNonUniformity',
    'wavelet_LLH_glrlm_RunLengthNonUniformityNormalized',
    'wavelet_LLH_glrlm_RunPercentage',
    'wavelet_LLH_glrlm_RunVariance',
    'wavelet_LLH_glrlm_ShortRunEmphasis',
    'wavelet_LLH_glrlm_ShortRunHighGrayLevelEmphasis',
    'wavelet_LLH_glrlm_ShortRunLowGrayLevelEmphasis',
    'wavelet_LLH_glszm_GrayLevelNonUniformity',
    'wavelet_LLH_glszm_GrayLevelNonUniformityNormalized',
    'wavelet_LLH_glszm_GrayLevelVariance',
    'wavelet_LLH_glszm_HighGrayLevelZoneEmphasis',
    'wavelet_LLH_glszm_LargeAreaEmphasis',
    'wavelet_LLH_glszm_LargeAreaHighGrayLevelEmphasis',
    'wavelet_LLH_glszm_LargeAreaLowGrayLevelEmphasis',
    'wavelet_LLH_glszm_LowGrayLevelZoneEmphasis',
    'wavelet_LLH_glszm_SizeZoneNonUniformity',
    'wavelet_LLH_glszm_SizeZoneNonUniformityNormalized',
    'wavelet_LLH_glszm_SmallAreaEmphasis',
    'wavelet_LLH_glszm_SmallAreaHighGrayLevelEmphasis',
    'wavelet_LLH_glszm_SmallAreaLowGrayLevelEmphasis',
    'wavelet_LLH_glszm_ZoneEntropy',
    'wavelet_LLH_glszm_ZonePercentage',
    'wavelet_LLH_glszm_ZoneVariance',
    'wavelet_LLH_ngtdm_Busyness',
    'wavelet_LLH_ngtdm_Coarseness',
    'wavelet_LLH_ngtdm_Complexity',
    'wavelet_LLH_ngtdm_Contrast',
    'wavelet_LLH_ngtdm_Strength',
    'wavelet_LLL_firstorder_10Percentile',
    'wavelet_LLL_firstorder_90Percentile',
    'wavelet_LLL_firstorder_Energy',
    'wavelet_LLL_firstorder_Entropy',
    'wavelet_LLL_firstorder_InterquartileRange',
    'wavelet_LLL_firstorder_Kurtosis',
    'wavelet_LLL_firstorder_Maximum',
    'wavelet_LLL_firstorder_Mean',
    'wavelet_LLL_firstorder_MeanAbsoluteDeviation',
    'wavelet_LLL_firstorder_Median',
    'wavelet_LLL_firstorder_Minimum',
    'wavelet_LLL_firstorder_Range',
    'wavelet_LLL_firstorder_RobustMeanAbsoluteDeviation',
    'wavelet_LLL_firstorder_RootMeanSquared',
    'wavelet_LLL_firstorder_Skewness',
    'wavelet_LLL_firstorder_TotalEnergy',
    'wavelet_LLL_firstorder_Uniformity',
    'wavelet_LLL_firstorder_Variance',
    'wavelet_LLL_glcm_Autocorrelation',
    'wavelet_LLL_glcm_ClusterProminence',
    'wavelet_LLL_glcm_ClusterShade',
    'wavelet_LLL_glcm_ClusterTendency',
    'wavelet_LLL_glcm_Contrast',
    'wavelet_LLL_glcm_Correlation',
    'wavelet_LLL_glcm_DifferenceAverage',
    'wavelet_LLL_glcm_DifferenceEntropy',
    'wavelet_LLL_glcm_DifferenceVariance',
    'wavelet_LLL_glcm_Id',
    'wavelet_LLL_glcm_Idm',
    'wavelet_LLL_glcm_Idmn',
    'wavelet_LLL_glcm_Idn',
    'wavelet_LLL_glcm_Imc1',
    'wavelet_LLL_glcm_Imc2',
    'wavelet_LLL_glcm_InverseVariance',
    'wavelet_LLL_glcm_JointAverage',
    'wavelet_LLL_glcm_JointEnergy',
    'wavelet_LLL_glcm_JointEntropy',
    'wavelet_LLL_glcm_MaximumProbability',
    'wavelet_LLL_glcm_SumEntropy',
    'wavelet_LLL_glcm_SumSquares',
    'wavelet_LLL_gldm_DependenceEntropy',
    'wavelet_LLL_gldm_DependenceNonUniformity',
    'wavelet_LLL_gldm_DependenceNonUniformityNormalized',
    'wavelet_LLL_gldm_DependenceVariance',
    'wavelet_LLL_gldm_GrayLevelNonUniformity',
    'wavelet_LLL_gldm_GrayLevelVariance',
    'wavelet_LLL_gldm_HighGrayLevelEmphasis',
    'wavelet_LLL_gldm_LargeDependenceEmphasis',
    'wavelet_LLL_gldm_LargeDependenceHighGrayLevelEmphasis',
    'wavelet_LLL_gldm_LargeDependenceLowGrayLevelEmphasis',
    'wavelet_LLL_gldm_LowGrayLevelEmphasis',
    'wavelet_LLL_gldm_SmallDependenceEmphasis',
    'wavelet_LLL_gldm_SmallDependenceHighGrayLevelEmphasis',
    'wavelet_LLL_gldm_SmallDependenceLowGrayLevelEmphasis',
    'wavelet_LLL_glrlm_GrayLevelNonUniformity',
    'wavelet_LLL_glrlm_GrayLevelNonUniformityNormalized',
    'wavelet_LLL_glrlm_GrayLevelVariance',
    'wavelet_LLL_glrlm_HighGrayLevelRunEmphasis',
    'wavelet_LLL_glrlm_LongRunEmphasis',
    'wavelet_LLL_glrlm_LongRunHighGrayLevelEmphasis',
    'wavelet_LLL_glrlm_LongRunLowGrayLevelEmphasis',
    'wavelet_LLL_glrlm_LowGrayLevelRunEmphasis',
    'wavelet_LLL_glrlm_RunEntropy',
    'wavelet_LLL_glrlm_RunLengthNonUniformity',
    'wavelet_LLL_glrlm_RunLengthNonUniformityNormalized',
    'wavelet_LLL_glrlm_RunPercentage',
    'wavelet_LLL_glrlm_RunVariance',
    'wavelet_LLL_glrlm_ShortRunEmphasis',
    'wavelet_LLL_glrlm_ShortRunHighGrayLevelEmphasis',
    'wavelet_LLL_glrlm_ShortRunLowGrayLevelEmphasis',
    'wavelet_LLL_glszm_GrayLevelNonUniformity',
    'wavelet_LLL_glszm_GrayLevelNonUniformityNormalized',
    'wavelet_LLL_glszm_GrayLevelVariance',
    'wavelet_LLL_glszm_HighGrayLevelZoneEmphasis',
    'wavelet_LLL_glszm_LargeAreaEmphasis',
    'wavelet_LLL_glszm_LargeAreaHighGrayLevelEmphasis',
    'wavelet_LLL_glszm_LargeAreaLowGrayLevelEmphasis',
    'wavelet_LLL_glszm_LowGrayLevelZoneEmphasis',
    'wavelet_LLL_glszm_SizeZoneNonUniformity',
    'wavelet_LLL_glszm_SizeZoneNonUniformityNormalized',
    'wavelet_LLL_glszm_SmallAreaEmphasis',
    'wavelet_LLL_glszm_SmallAreaHighGrayLevelEmphasis',
    'wavelet_LLL_glszm_SmallAreaLowGrayLevelEmphasis',
    'wavelet_LLL_glszm_ZoneEntropy',
    'wavelet_LLL_glszm_ZonePercentage',
    'wavelet_LLL_glszm_ZoneVariance',
    'wavelet_LLL_ngtdm_Busyness',
    'wavelet_LLL_ngtdm_Coarseness',
    'wavelet_LLL_ngtdm_Complexity',
    'wavelet_LLL_ngtdm_Contrast',
    'wavelet_LLL_ngtdm_Strength'
)

EXPECTED_COLUMNS: Tuple[str, ...] = ("ID",) + EXPECTED_FEATURES






MAIN_FEATURE_CLASSES: Tuple[str, ...] = (
    "shape",
    "firstorder",
    "glcm",
    "gldm",
    "glrlm",
    "glszm",
    "ngtdm",
)

EXPECTED_IMAGE_GROUP_COUNTS: Dict[str, int] = {
    "exponential": 91,
    "gradient": 91,
    "lbp_3D_k": 91,
    "lbp_3D_m1": 91,
    "lbp_3D_m2": 91,
    "log_sigma_1_0_mm_3D": 91,
    "log_sigma_2_0_mm_3D": 91,
    "log_sigma_3_0_mm_3D": 91,
    "logarithm": 91,
    "original": 105,  
    "square": 91,
    "squareroot": 91,
    "wavelet_HHH": 91,
    "wavelet_HHL": 91,
    "wavelet_HLH": 91,
    "wavelet_HLL": 91,
    "wavelet_LHH": 91,
    "wavelet_LHL": 91,
    "wavelet_LLH": 91,
    "wavelet_LLL": 91,
}






def configure_logging() -> None:
    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    file_handler = logging.FileHandler(
        GLOBAL_LOG_PATH,
        mode="w",
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    radiomics.setVerbosity(PYRADIOMICS_VERBOSITY)






def is_nifti_file(path: Path) -> bool:
    lower_name = path.name.lower()
    return path.is_file() and (
        lower_name.endswith(".nii.gz")
        or lower_name.endswith(".nii")
    )


def exact_case_filename(filename: str) -> str:

    return filename


def natural_sort_key(text: str) -> List[object]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", text)
    ]


def build_file_index(directory: Path) -> Dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f'Directory does not exist: {directory}')

    index: Dict[str, Path] = {}

    for path in sorted(
        directory.iterdir(),
        key=lambda item: natural_sort_key(item.name),
    ):
        if not is_nifti_file(path):
            continue

        exact_filename = exact_case_filename(path.name)

        if exact_filename in index:
            raise RuntimeError(
                f'Duplicate full filename found: {exact_filename}\nFile 1: {index[exact_filename]}\nFile 2: {path}'
            )

        index[exact_filename] = path

    if not index:
        raise RuntimeError(
            f'No .nii or .nii.gz files found in the directory: {directory}'
        )

    return index






def geometry_matches(
    image: sitk.Image,
    mask: sitk.Image,
    atol: float = GEOMETRY_TOLERANCE,
) -> bool:
    if image.GetDimension() != mask.GetDimension():
        return False

    if image.GetSize() != mask.GetSize():
        return False

    return bool(
        np.allclose(
            image.GetSpacing(),
            mask.GetSpacing(),
            atol=atol,
            rtol=0.0,
        )
        and np.allclose(
            image.GetOrigin(),
            mask.GetOrigin(),
            atol=atol,
            rtol=0.0,
        )
        and np.allclose(
            image.GetDirection(),
            mask.GetDirection(),
            atol=atol,
            rtol=0.0,
        )
    )


def resample_mask_to_image(
    mask: sitk.Image,
    image: sitk.Image,
) -> sitk.Image:
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(image)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    return resampler.Execute(mask)


def prepare_binary_mask(
    mask: sitk.Image,
) -> Tuple[sitk.Image, Dict[str, object]]:
    mask_array = sitk.GetArrayFromImage(mask)

    if mask_array.size == 0:
        raise ValueError('Label array is empty.')

    if not np.all(np.isfinite(mask_array)):
        raise ValueError('Label contains NaN or Inf.')

    if BINARIZE_ALL_POSITIVE_LABELS:
        binary_array = (mask_array > 0).astype(np.uint8)
    else:
        rounded_mask = np.rint(mask_array).astype(np.int64)
        binary_array = (
            rounded_mask == LABEL_VALUE
        ).astype(np.uint8)

    foreground_indices = np.argwhere(binary_array > 0)
    foreground_count = int(foreground_indices.shape[0])

    if foreground_count == 0:
        raise ValueError('Label is empty; no foreground voxels were found.')

    if foreground_count == 1:
        raise ValueError(
            'The label contains only one foreground voxel; 3D radiomics cannot be computed.'
        )


    axis_spans_zyx = (
        np.ptp(foreground_indices, axis=0) + 1
    ).astype(int)

    non_singleton_dimensions = int(
        np.count_nonzero(axis_spans_zyx > 1)
    )

    if REQUIRE_TRUE_3D_ROI and non_singleton_dimensions < 3:
        raise ValueError(
            f'ROI is not genuinely 3D: z/y/x spans={tuple(axis_spans_zyx.tolist())}; at least one axis spans only one slice, so 3D radiomics cannot be computed.'
        )

    binary_mask = sitk.GetImageFromArray(binary_array)
    binary_mask.CopyInformation(mask)
    binary_mask = sitk.Cast(binary_mask, sitk.sitkUInt8)

    metadata = {
        "foreground_voxels": foreground_count,
        "roi_span_z": int(axis_spans_zyx[0]),
        "roi_span_y": int(axis_spans_zyx[1]),
        "roi_span_x": int(axis_spans_zyx[2]),
        "roi_dimensions": non_singleton_dimensions,
    }

    return binary_mask, metadata


def load_and_prepare_case(
    image_path: Path,
    mask_path: Path,
) -> Tuple[sitk.Image, sitk.Image, Dict[str, object]]:
    image = sitk.ReadImage(str(image_path))
    mask = sitk.ReadImage(str(mask_path))

    if image.GetDimension() != 3:
        raise ValueError(
            f'Image is not 3D: dimension={image.GetDimension()}'
        )

    if mask.GetDimension() != 3:
        raise ValueError(
            f'Label is not 3D: dimension={mask.GetDimension()}'
        )

    mask_was_resampled = False

    if not geometry_matches(image, mask):
        if not AUTO_RESAMPLE_MASK_TO_IMAGE:
            raise ValueError(
                f'Image and label geometry differ, and automatic alignment is disabled.\nImage size={image.GetSize()}, spacing={image.GetSpacing()}, origin={image.GetOrigin()}\nlabel size={mask.GetSize()}, spacing={mask.GetSpacing()}, origin={mask.GetOrigin()}'
            )

        logging.warning(
            'Label and image geometry differ; aligning the label with nearest-neighbor interpolation: %s',
            mask_path.name,
        )

        mask = resample_mask_to_image(
            mask=mask,
            image=image,
        )
        mask_was_resampled = True

    binary_mask, roi_metadata = prepare_binary_mask(mask)


    image = sitk.Cast(image, sitk.sitkFloat32)

    metadata: Dict[str, object] = {
        **roi_metadata,
        "mask_resampled": mask_was_resampled,
        "image_size": "x".join(map(str, image.GetSize())),
        "image_spacing": "x".join(
            f"{value:.8g}" for value in image.GetSpacing()
        ),
    }

    return image, binary_mask, metadata






def build_3d_extractor(
) -> featureextractor.RadiomicsFeatureExtractor:
    settings = {
        "binWidth": BIN_WIDTH,
        "resampledPixelSpacing": list(
            RESAMPLED_PIXEL_SPACING
        ),
        "interpolator": sitk.sitkBSpline,
        "normalize": NORMALIZE,
        "normalizeScale": NORMALIZE_SCALE,
        "distances": list(DISTANCES),
        "minimumROIDimensions": 3,
        "correctMask": True,
        "label": LABEL_VALUE,
        "geometryTolerance": GEOMETRY_TOLERANCE,
        "additionalInfo": False,


        "force2D": False,
    }

    extractor = featureextractor.RadiomicsFeatureExtractor(
        **settings
    )

    extractor.disableAllImageTypes()

    extractor.enableImageTypeByName("Original")
    extractor.enableImageTypeByName("Exponential")
    extractor.enableImageTypeByName("Gradient")
    extractor.enableImageTypeByName("Logarithm")
    extractor.enableImageTypeByName("Square")
    extractor.enableImageTypeByName("SquareRoot")
    extractor.enableImageTypeByName("Wavelet")





    extractor.enableImageTypeByName(
        "LoG",
        customArgs={
            "sigma": [1.0, 2.0, 3.0],
        },
    )


    extractor.enableImageTypeByName(
        "LBP3D",
        customArgs={
            "lbp3DLevels": 2,
            "lbp3DIcosphereRadius": 1,
            "lbp3DIcosphereSubdivision": 1,
        },
    )

    extractor.disableAllFeatures()

    for feature_class in MAIN_FEATURE_CLASSES:
        extractor.enableFeatureClassByName(feature_class)

    return extractor


EXTRACTOR = build_3d_extractor()






def remove_diagnostics(
    result: Mapping[str, object],
) -> Dict[str, object]:
    return {
        key: value
        for key, value in result.items()
        if not key.startswith("diagnostics_")
    }


def normalize_feature_name(name: str) -> str:

    return name.replace("-", "_")


def normalize_result_keys(
    result: Mapping[str, object],
) -> Dict[str, object]:
    normalized: Dict[str, object] = {}

    for raw_name, value in result.items():
        normalized_name = normalize_feature_name(raw_name)

        if normalized_name in normalized:
            raise RuntimeError(
                f'Feature name collision after normalization: {raw_name} -> {normalized_name}'
            )

        normalized[normalized_name] = value

    return normalized


def scalar_to_python(
    value: object,
    feature_name: str,
) -> float:
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError(
                f'Feature {feature_name}Returned a nonscalar array: shape={value.shape}'
            )

        value = value.reshape(-1)[0]

    if isinstance(value, np.generic):
        value = value.item()

    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f'Feature {feature_name}Cannot convert to float: {value!r}'
        ) from exc

    if not math.isfinite(number) and FAIL_ON_NONFINITE_FEATURE:
        raise ValueError(
            f'Feature {feature_name} is NaN or Inf: {number}'
        )

    return number


def extract_1834_features(
    image_path: Path,
    mask_path: Path,
) -> Tuple[Dict[str, float], Dict[str, object]]:
    image, binary_mask, metadata = load_and_prepare_case(
        image_path=image_path,
        mask_path=mask_path,
    )

    logging.info(
        '  size=%s | spacing=%s | ROI voxels=%s | ROI spans (z,y,x)=(%s,%s,%s)',
        image.GetSize(),
        tuple(round(value, 6) for value in image.GetSpacing()),
        metadata["foreground_voxels"],
        metadata["roi_span_z"],
        metadata["roi_span_y"],
        metadata["roi_span_x"],
    )

    raw_result = remove_diagnostics(
        EXTRACTOR.execute(
            image,
            binary_mask,
            label=LABEL_VALUE,
        )
    )

    normalized_result = normalize_result_keys(raw_result)

    missing_features = [
        feature_name
        for feature_name in EXPECTED_FEATURES
        if feature_name not in normalized_result
    ]

    if missing_features:
        missing_preview = ", ".join(missing_features[:40])
        missing_suffix = (
            " ..."
            if len(missing_features) > 40
            else ""
        )

        available_prefixes = sorted({
            name.split("_firstorder_", 1)[0]
            .split("_glcm_", 1)[0]
            .split("_gldm_", 1)[0]
            .split("_glrlm_", 1)[0]
            .split("_glszm_", 1)[0]
            .split("_ngtdm_", 1)[0]
            .split("_shape_", 1)[0]
            for name in normalized_result
        })

        raise KeyError(
            f'Missing {len(missing_features)} reference features: {missing_preview}{missing_suffix}\nAvailable image-type prefixes: {available_prefixes}\nCommon causes: differences in PyRadiomics versions, missing scikit-image/SciPy/PyWavelets, or failure to generate LBP3D or LoG features.'
        )

    ordered_features: Dict[str, float] = {
        feature_name: scalar_to_python(
            normalized_result[feature_name],
            feature_name,
        )
        for feature_name in EXPECTED_FEATURES
    }

    if len(ordered_features) != 1834:
        raise RuntimeError(
            f'Incorrect feature count: expected 1834, actual {len(ordered_features)}'
        )

    nonfinite_features = [
        feature_name
        for feature_name, feature_value
        in ordered_features.items()
        if not math.isfinite(feature_value)
    ]

    metadata.update({
        "raw_feature_count": len(raw_result),
        "selected_feature_count": len(ordered_features),
        "nonfinite_count": len(nonfinite_features),
        "nonfinite_features": ";".join(nonfinite_features),
    })

    return ordered_features, metadata






def save_dataframe_atomic(
    dataframe: pd.DataFrame,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if output_path.exists() and not OVERWRITE_OUTPUT:
        raise FileExistsError(
            f'Output file already exists and OVERWRITE_OUTPUT=False: {output_path}'
        )

    temporary_path = output_path.with_name(
        f".{output_path.name}.{os.getpid()}.tmp"
    )

    try:
        dataframe.to_csv(
            temporary_path,
            index=False,
            encoding="utf-8-sig",
            float_format="%.15g",
        )

        os.replace(
            temporary_path,
            output_path,
        )

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def save_failed_cases(
    failed_rows: Sequence[Mapping[str, object]],
    failed_csv: Path,
) -> None:
    failed_columns = (
        "dataset",
        "mask_type",
        "ID",
        "case_id",
        "image_path",
        "label_path",
        "error_type",
        "error",
        "traceback",
    )

    failed_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with failed_csv.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=failed_columns,
            extrasaction="ignore",
        )

        writer.writeheader()

        for failed_row in failed_rows:
            writer.writerow(failed_row)






def feature_group_name(
    feature_name: str,
) -> str:
    if feature_name.startswith("lbp_3D_k_"):
        return "lbp_3D_k"

    if feature_name.startswith("lbp_3D_m1_"):
        return "lbp_3D_m1"

    if feature_name.startswith("lbp_3D_m2_"):
        return "lbp_3D_m2"

    for sigma_prefix in (
        "log_sigma_1_0_mm_3D_",
        "log_sigma_2_0_mm_3D_",
        "log_sigma_3_0_mm_3D_",
    ):
        if feature_name.startswith(sigma_prefix):
            return sigma_prefix[:-1]

    if feature_name.startswith("wavelet_"):
        parts = feature_name.split("_", 2)
        return "_".join(parts[:2])

    return feature_name.split("_", 1)[0]


def validate_reference_features() -> None:
    if len(EXPECTED_FEATURES) != 1834:
        raise RuntimeError(
            f'Expected 1834 built-in reference features; actual: {len(EXPECTED_FEATURES)}'
        )

    if len(set(EXPECTED_FEATURES)) != 1834:
        raise RuntimeError('Duplicate built-in reference feature names.')

    actual_group_counts: Dict[str, int] = {}

    for feature_name in EXPECTED_FEATURES:
        group_name = feature_group_name(feature_name)
        actual_group_counts[group_name] = (
            actual_group_counts.get(group_name, 0) + 1
        )

    if actual_group_counts != EXPECTED_IMAGE_GROUP_COUNTS:
        raise RuntimeError(
            f'Unexpected 3D feature composition in the reference table.\nActual: {actual_group_counts}\nExpected: {EXPECTED_IMAGE_GROUP_COUNTS}'
        )

    shape_features = [
        feature_name
        for feature_name in EXPECTED_FEATURES
        if "_shape_" in feature_name
    ]

    if len(shape_features) != 14:
        raise RuntimeError(
            f'The reference table must contain 14 3D shape features; actual={len(shape_features)}'
        )

    if any("shape2D" in name for name in EXPECTED_FEATURES):
        raise RuntimeError(
            'The reference table contains shape2D features and cannot be used as a purely 3D feature table.'
        )


def validate_dataset_configuration() -> None:
    output_paths = set()

    for dataset in DATASETS:
        output_path_string = str(dataset.output_csv)

        if output_path_string in output_paths:
            raise RuntimeError(
                f'Duplicate output path: {dataset.output_csv}'
            )

        output_paths.add(output_path_string)






def process_dataset(
    dataset: DatasetConfig,
) -> Dict[str, object]:
    logging.info("=" * 110)
    logging.info('Dataset: %s', dataset.name)
    logging.info('Label type: %s', dataset.mask_type)
    logging.info('Image directory: %s', dataset.image_dir)
    logging.info('Label directory: %s', dataset.label_dir)
    logging.info('Results CSV: %s', dataset.output_csv)

    image_index = build_file_index(dataset.image_dir)
    label_index = build_file_index(dataset.label_dir)

    matched_filenames = sorted(
        set(image_index) & set(label_index),
        key=natural_sort_key,
    )

    images_without_labels = sorted(
        set(image_index) - set(label_index),
        key=natural_sort_key,
    )

    labels_without_images = sorted(
        set(label_index) - set(image_index),
        key=natural_sort_key,
    )

    if MAX_CASES_PER_DATASET is not None:
        matched_filenames = matched_filenames[
            :MAX_CASES_PER_DATASET
        ]

    logging.info('Image count: %d', len(image_index))
    logging.info('Label count: %d', len(label_index))
    logging.info('Cases matched by exact filename: %d', len(matched_filenames))
    logging.info('Images without a label: %d', len(images_without_labels))
    logging.info('Labels without an image: %d', len(labels_without_images))

    if images_without_labels:
        logging.warning(
            'First 10 files without a matching label: %s',
            ", ".join(images_without_labels[:10]),
        )

    if labels_without_images:
        logging.warning(
            'First 10 files without a matching image: %s',
            ", ".join(labels_without_images[:10]),
        )

    if not matched_filenames:
        raise RuntimeError(
            f'Dataset {dataset.name}No image and label pairs have exactly matching full filenames.'
        )

    successful_rows: List[Dict[str, object]] = []
    failed_rows: List[Dict[str, object]] = []

    mask_resampled_count = 0
    nonfinite_case_count = 0

    for case_index, filename in enumerate(
        matched_filenames,
        start=1,
    ):
        image_path = image_index[filename]
        label_path = label_index[filename]

        if image_path.name != label_path.name:
            raise RuntimeError(
                f'Internal matching error: image and label filenames differ: image={image_path.name}, label={label_path.name}'
            )


        output_id = filename

        logging.info(
            '[%s] [%d/%d] Processing: %s',
            dataset.name,
            case_index,
            len(matched_filenames),
            output_id,
        )

        try:
            features, metadata = extract_1834_features(
                image_path=image_path,
                mask_path=label_path,
            )

            output_row: Dict[str, object] = {
                "ID": output_id,
            }
            output_row.update(features)
            successful_rows.append(output_row)

            if bool(metadata["mask_resampled"]):
                mask_resampled_count += 1

            nonfinite_count = int(
                metadata["nonfinite_count"]
            )

            if nonfinite_count > 0:
                nonfinite_case_count += 1

                logging.warning(
                    '[%s] %s has %d NaN/Inf features: %s',
                    dataset.name,
                    output_id,
                    nonfinite_count,
                    metadata["nonfinite_features"],
                )

            logging.info(
                '[%s] Success: %s | selected features=%d | raw features returned=%d',
                dataset.name,
                output_id,
                metadata["selected_feature_count"],
                metadata["raw_feature_count"],
            )

        except Exception as exc:
            failed_rows.append({
                "dataset": dataset.name,
                "mask_type": dataset.mask_type,
                "ID": output_id,
                "case_id": filename,
                "image_path": str(image_path),
                "label_path": str(label_path),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })

            logging.error(
                '[%s] Failed: %s | %s: %s',
                dataset.name,
                output_id,
                type(exc).__name__,
                exc,
            )

        should_save_checkpoint = (
            case_index % CHECKPOINT_EVERY == 0
            or case_index == len(matched_filenames)
        )

        if should_save_checkpoint:
            checkpoint_dataframe = pd.DataFrame(
                successful_rows,
                columns=EXPECTED_COLUMNS,
            )

            save_dataframe_atomic(
                checkpoint_dataframe,
                dataset.output_csv,
            )

            save_failed_cases(
                failed_rows,
                dataset.failed_csv,
            )

            logging.info(
                '[%s] Saved checkpoint: successful=%d, failed=%d',
                dataset.name,
                len(successful_rows),
                len(failed_rows),
            )

    final_dataframe = pd.DataFrame(
        successful_rows,
        columns=EXPECTED_COLUMNS,
    )

    if final_dataframe.shape[1] != 1835:
        raise RuntimeError(
            f'Dataset {dataset.name}Incorrect output column count: expected 1835, actual {final_dataframe.shape[1]}'
        )

    if tuple(final_dataframe.columns) != EXPECTED_COLUMNS:
        raise RuntimeError(
            f'Dataset {dataset.name}Invalid header names or order.'
        )

    save_dataframe_atomic(
        final_dataframe,
        dataset.output_csv,
    )

    save_failed_cases(
        failed_rows,
        dataset.failed_csv,
    )

    status = (
        "success"
        if len(failed_rows) == 0
        else "partial_failure"
    )

    summary: Dict[str, object] = {
        "dataset": dataset.name,
        "mask_type": dataset.mask_type,
        "image_count": len(image_index),
        "label_count": len(label_index),
        "matched_count": len(matched_filenames),
        "success_count": len(successful_rows),
        "failed_count": len(failed_rows),
        "images_without_labels": len(images_without_labels),
        "labels_without_images": len(labels_without_images),
        "mask_resampled_count": mask_resampled_count,
        "nonfinite_case_count": nonfinite_case_count,
        "feature_count": 1834,
        "output_csv": str(dataset.output_csv),
        "failed_csv": str(dataset.failed_csv),
        "status": status,
        "dataset_error": "",
    }

    logging.info(
        '[%s] Finished: successful=%d, failed=%d, results=%s',
        dataset.name,
        len(successful_rows),
        len(failed_rows),
        dataset.output_csv,
    )

    return summary






def main() -> int:
    configure_logging()
    validate_reference_features()
    validate_dataset_configuration()

    logging.info("=" * 110)
    logging.info('Extracting all 1834 3D radiomics features for the Interal_Test_Pre dataset.')
    logging.info("Python：%s", platform.python_version())
    logging.info(
        "PyRadiomics：%s",
        getattr(radiomics, "__version__", "unknown"),
    )
    logging.info(
        "SimpleITK：%s",
        sitk.Version_VersionString(),
    )
    logging.info('Reference feature count: %d', len(EXPECTED_FEATURES))
    logging.info('Final CSV column count: %d', len(EXPECTED_COLUMNS))
    logging.info("binWidth：%s", BIN_WIDTH)
    logging.info(
        'Resampling spacing: %s',
        RESAMPLED_PIXEL_SPACING,
    )
    logging.info("normalize：%s", NORMALIZE)
    logging.info("force2D：False")
    logging.info('Files are matched by exact full filename.')
    logging.info('A genuinely 3D ROI is required: %s', REQUIRE_TRUE_3D_ROI)

    dataset_summaries: List[Dict[str, object]] = []

    for dataset in DATASETS:
        try:
            dataset_summary = process_dataset(dataset)
            dataset_summaries.append(dataset_summary)

        except Exception as exc:
            logging.exception(
                'Dataset failed: %s | %s: %s',
                dataset.name,
                type(exc).__name__,
                exc,
            )

            dataset_summaries.append({
                "dataset": dataset.name,
                "mask_type": dataset.mask_type,
                "image_count": "",
                "label_count": "",
                "matched_count": "",
                "success_count": 0,
                "failed_count": "",
                "images_without_labels": "",
                "labels_without_images": "",
                "mask_resampled_count": "",
                "nonfinite_case_count": "",
                "feature_count": 1834,
                "output_csv": str(dataset.output_csv),
                "failed_csv": str(dataset.failed_csv),
                "status": "dataset_failure",
                "dataset_error": (
                    f"{type(exc).__name__}: {exc}"
                ),
            })

    summary_dataframe = pd.DataFrame(
        dataset_summaries
    )

    save_dataframe_atomic(
        summary_dataframe,
        GLOBAL_SUMMARY_PATH,
    )

    total_success = int(
        pd.to_numeric(
            summary_dataframe["success_count"],
            errors="coerce",
        ).fillna(0).sum()
    )

    total_failed = int(
        pd.to_numeric(
            summary_dataframe["failed_count"],
            errors="coerce",
        ).fillna(0).sum()
    )

    abnormal_datasets = summary_dataframe[
        summary_dataframe["status"] != "success"
    ]

    logging.info("=" * 110)
    logging.info('Finished processing the Interal_Test_Pre dataset.')
    logging.info('Total successful cases: %d', total_success)
    logging.info('Total failed cases: %d', total_failed)
    logging.info(
        'Datasets with failed or partially failed processing: %d',
        len(abnormal_datasets),
    )
    logging.info('Global summary: %s', GLOBAL_SUMMARY_PATH)
    logging.info('Global log: %s', GLOBAL_LOG_PATH)

    if len(abnormal_datasets) > 0:
        logging.warning(
            'Some cases or datasets failed. Successful results were saved. Check the failed_cases.csv files and the global summary.'
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
