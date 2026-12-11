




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
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk
import radiomics
from radiomics import featureextractor






BASE_DIR = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT', '2D_CUT')
)

GLOBAL_LOG_PATH = (
    BASE_DIR / "Interal/Test/Pre/"
    "extract_953_radiomics_Interal_Test_Pre_Final.log"
)
GLOBAL_SUMMARY_PATH = (
    BASE_DIR / "Interal/Test/Pre/"
    "extract_953_radiomics_Interal_Test_Pre_Final_summary.csv"
)

LABEL_VALUE = 1


BINARIZE_ALL_POSITIVE_LABELS = True


BIN_WIDTH = 25.0
MAIN_RESAMPLED_PIXEL_SPACING = (1.0, 1.0, 1.0)
NORMALIZE = False
NORMALIZE_SCALE = 1.0


GEOMETRY_TOLERANCE = 1e-4



AUTO_RESAMPLE_MASK_TO_IMAGE = True


OVERWRITE_OUTPUT = True


CHECKPOINT_EVERY = 5


MAX_CASES_PER_DATASET: Optional[int] = None




FAIL_ON_NONFINITE_FEATURE = False


PYRADIOMICS_VERBOSITY = logging.WARNING






@dataclass(frozen=True)
class DatasetConfig:
    name: str
    image_dir: Path
    label_dir: Path
    output_csv: Path

    @property
    def failed_csv(self) -> Path:
        return self.output_csv.with_name(
            self.output_csv.stem + "_failed_cases.csv"
        )




















































































DATASETS: Tuple[DatasetConfig, ...] = (
    DatasetConfig(
        name="Interal_Test_Pre",
        image_dir=BASE_DIR / "Interal/Test/Pre/2D_images",
        label_dir=BASE_DIR / "Interal/Test/Pre/2D_labels",
        output_csv=(
            BASE_DIR
            / "Interal/Test/Pre/"
              "Interal_Test_Pre_2D_radiomics_Final.csv"
        ),
    ),
)





EXPECTED_FEATURES: Tuple[str, ...] = (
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
    'original_firstorder_10Percentile',
    'original_firstorder_90Percentile',
    'original_firstorder_Energy',
    'original_firstorder_Entropy',
    'original_firstorder_InterquartileRange',
    'original_firstorder_Kurtosis',
    'original_firstorder_Maximum',
    'original_firstorder_MeanAbsoluteDeviation',
    'original_firstorder_Mean',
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
    'original_glcm_MCC',
    'original_glcm_MaximumProbability',
    'original_glcm_SumAverage',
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
    'exponential_firstorder_10Percentile',
    'exponential_firstorder_90Percentile',
    'exponential_firstorder_Energy',
    'exponential_firstorder_Entropy',
    'exponential_firstorder_InterquartileRange',
    'exponential_firstorder_Kurtosis',
    'exponential_firstorder_Maximum',
    'exponential_firstorder_MeanAbsoluteDeviation',
    'exponential_firstorder_Mean',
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
    'exponential_glcm_MCC',
    'exponential_glcm_MaximumProbability',
    'exponential_glcm_SumAverage',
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
    'gradient_firstorder_MeanAbsoluteDeviation',
    'gradient_firstorder_Mean',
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
    'gradient_glcm_MCC',
    'gradient_glcm_MaximumProbability',
    'gradient_glcm_SumAverage',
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
    'logarithm_firstorder_10Percentile',
    'logarithm_firstorder_90Percentile',
    'logarithm_firstorder_Energy',
    'logarithm_firstorder_Entropy',
    'logarithm_firstorder_InterquartileRange',
    'logarithm_firstorder_Kurtosis',
    'logarithm_firstorder_Maximum',
    'logarithm_firstorder_MeanAbsoluteDeviation',
    'logarithm_firstorder_Mean',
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
    'logarithm_glcm_MCC',
    'logarithm_glcm_MaximumProbability',
    'logarithm_glcm_SumAverage',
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
    'square_firstorder_10Percentile',
    'square_firstorder_90Percentile',
    'square_firstorder_Energy',
    'square_firstorder_Entropy',
    'square_firstorder_InterquartileRange',
    'square_firstorder_Kurtosis',
    'square_firstorder_Maximum',
    'square_firstorder_MeanAbsoluteDeviation',
    'square_firstorder_Mean',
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
    'square_glcm_MCC',
    'square_glcm_MaximumProbability',
    'square_glcm_SumAverage',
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
    'squareroot_firstorder_MeanAbsoluteDeviation',
    'squareroot_firstorder_Mean',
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
    'squareroot_glcm_MCC',
    'squareroot_glcm_MaximumProbability',
    'squareroot_glcm_SumAverage',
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
    'wavelet-LH_firstorder_10Percentile',
    'wavelet-LH_firstorder_90Percentile',
    'wavelet-LH_firstorder_Energy',
    'wavelet-LH_firstorder_Entropy',
    'wavelet-LH_firstorder_InterquartileRange',
    'wavelet-LH_firstorder_Kurtosis',
    'wavelet-LH_firstorder_Maximum',
    'wavelet-LH_firstorder_MeanAbsoluteDeviation',
    'wavelet-LH_firstorder_Mean',
    'wavelet-LH_firstorder_Median',
    'wavelet-LH_firstorder_Minimum',
    'wavelet-LH_firstorder_Range',
    'wavelet-LH_firstorder_RobustMeanAbsoluteDeviation',
    'wavelet-LH_firstorder_RootMeanSquared',
    'wavelet-LH_firstorder_Skewness',
    'wavelet-LH_firstorder_TotalEnergy',
    'wavelet-LH_firstorder_Uniformity',
    'wavelet-LH_firstorder_Variance',
    'wavelet-LH_glcm_Autocorrelation',
    'wavelet-LH_glcm_ClusterProminence',
    'wavelet-LH_glcm_ClusterShade',
    'wavelet-LH_glcm_ClusterTendency',
    'wavelet-LH_glcm_Contrast',
    'wavelet-LH_glcm_Correlation',
    'wavelet-LH_glcm_DifferenceAverage',
    'wavelet-LH_glcm_DifferenceEntropy',
    'wavelet-LH_glcm_DifferenceVariance',
    'wavelet-LH_glcm_Id',
    'wavelet-LH_glcm_Idm',
    'wavelet-LH_glcm_Idmn',
    'wavelet-LH_glcm_Idn',
    'wavelet-LH_glcm_Imc1',
    'wavelet-LH_glcm_Imc2',
    'wavelet-LH_glcm_InverseVariance',
    'wavelet-LH_glcm_JointAverage',
    'wavelet-LH_glcm_JointEnergy',
    'wavelet-LH_glcm_JointEntropy',
    'wavelet-LH_glcm_MCC',
    'wavelet-LH_glcm_MaximumProbability',
    'wavelet-LH_glcm_SumAverage',
    'wavelet-LH_glcm_SumEntropy',
    'wavelet-LH_glcm_SumSquares',
    'wavelet-LH_gldm_DependenceEntropy',
    'wavelet-LH_gldm_DependenceNonUniformity',
    'wavelet-LH_gldm_DependenceNonUniformityNormalized',
    'wavelet-LH_gldm_DependenceVariance',
    'wavelet-LH_gldm_GrayLevelNonUniformity',
    'wavelet-LH_gldm_GrayLevelVariance',
    'wavelet-LH_gldm_HighGrayLevelEmphasis',
    'wavelet-LH_gldm_LargeDependenceEmphasis',
    'wavelet-LH_gldm_LargeDependenceHighGrayLevelEmphasis',
    'wavelet-LH_gldm_LargeDependenceLowGrayLevelEmphasis',
    'wavelet-LH_gldm_LowGrayLevelEmphasis',
    'wavelet-LH_gldm_SmallDependenceEmphasis',
    'wavelet-LH_gldm_SmallDependenceHighGrayLevelEmphasis',
    'wavelet-LH_gldm_SmallDependenceLowGrayLevelEmphasis',
    'wavelet-LH_glrlm_GrayLevelNonUniformity',
    'wavelet-LH_glrlm_GrayLevelNonUniformityNormalized',
    'wavelet-LH_glrlm_GrayLevelVariance',
    'wavelet-LH_glrlm_HighGrayLevelRunEmphasis',
    'wavelet-LH_glrlm_LongRunEmphasis',
    'wavelet-LH_glrlm_LongRunHighGrayLevelEmphasis',
    'wavelet-LH_glrlm_LongRunLowGrayLevelEmphasis',
    'wavelet-LH_glrlm_LowGrayLevelRunEmphasis',
    'wavelet-LH_glrlm_RunEntropy',
    'wavelet-LH_glrlm_RunLengthNonUniformity',
    'wavelet-LH_glrlm_RunLengthNonUniformityNormalized',
    'wavelet-LH_glrlm_RunPercentage',
    'wavelet-LH_glrlm_RunVariance',
    'wavelet-LH_glrlm_ShortRunEmphasis',
    'wavelet-LH_glrlm_ShortRunHighGrayLevelEmphasis',
    'wavelet-LH_glrlm_ShortRunLowGrayLevelEmphasis',
    'wavelet-LH_glszm_GrayLevelNonUniformity',
    'wavelet-LH_glszm_GrayLevelNonUniformityNormalized',
    'wavelet-LH_glszm_GrayLevelVariance',
    'wavelet-LH_glszm_HighGrayLevelZoneEmphasis',
    'wavelet-LH_glszm_LargeAreaEmphasis',
    'wavelet-LH_glszm_LargeAreaHighGrayLevelEmphasis',
    'wavelet-LH_glszm_LargeAreaLowGrayLevelEmphasis',
    'wavelet-LH_glszm_LowGrayLevelZoneEmphasis',
    'wavelet-LH_glszm_SizeZoneNonUniformity',
    'wavelet-LH_glszm_SizeZoneNonUniformityNormalized',
    'wavelet-LH_glszm_SmallAreaEmphasis',
    'wavelet-LH_glszm_SmallAreaHighGrayLevelEmphasis',
    'wavelet-LH_glszm_SmallAreaLowGrayLevelEmphasis',
    'wavelet-LH_glszm_ZoneEntropy',
    'wavelet-LH_glszm_ZonePercentage',
    'wavelet-LH_glszm_ZoneVariance',
    'wavelet-LH_ngtdm_Busyness',
    'wavelet-LH_ngtdm_Coarseness',
    'wavelet-LH_ngtdm_Complexity',
    'wavelet-LH_ngtdm_Contrast',
    'wavelet-LH_ngtdm_Strength',
    'wavelet-HL_firstorder_10Percentile',
    'wavelet-HL_firstorder_90Percentile',
    'wavelet-HL_firstorder_Energy',
    'wavelet-HL_firstorder_Entropy',
    'wavelet-HL_firstorder_InterquartileRange',
    'wavelet-HL_firstorder_Kurtosis',
    'wavelet-HL_firstorder_Maximum',
    'wavelet-HL_firstorder_MeanAbsoluteDeviation',
    'wavelet-HL_firstorder_Mean',
    'wavelet-HL_firstorder_Median',
    'wavelet-HL_firstorder_Minimum',
    'wavelet-HL_firstorder_Range',
    'wavelet-HL_firstorder_RobustMeanAbsoluteDeviation',
    'wavelet-HL_firstorder_RootMeanSquared',
    'wavelet-HL_firstorder_Skewness',
    'wavelet-HL_firstorder_TotalEnergy',
    'wavelet-HL_firstorder_Uniformity',
    'wavelet-HL_firstorder_Variance',
    'wavelet-HL_glcm_Autocorrelation',
    'wavelet-HL_glcm_ClusterProminence',
    'wavelet-HL_glcm_ClusterShade',
    'wavelet-HL_glcm_ClusterTendency',
    'wavelet-HL_glcm_Contrast',
    'wavelet-HL_glcm_Correlation',
    'wavelet-HL_glcm_DifferenceAverage',
    'wavelet-HL_glcm_DifferenceEntropy',
    'wavelet-HL_glcm_DifferenceVariance',
    'wavelet-HL_glcm_Id',
    'wavelet-HL_glcm_Idm',
    'wavelet-HL_glcm_Idmn',
    'wavelet-HL_glcm_Idn',
    'wavelet-HL_glcm_Imc1',
    'wavelet-HL_glcm_Imc2',
    'wavelet-HL_glcm_InverseVariance',
    'wavelet-HL_glcm_JointAverage',
    'wavelet-HL_glcm_JointEnergy',
    'wavelet-HL_glcm_JointEntropy',
    'wavelet-HL_glcm_MCC',
    'wavelet-HL_glcm_MaximumProbability',
    'wavelet-HL_glcm_SumAverage',
    'wavelet-HL_glcm_SumEntropy',
    'wavelet-HL_glcm_SumSquares',
    'wavelet-HL_gldm_DependenceEntropy',
    'wavelet-HL_gldm_DependenceNonUniformity',
    'wavelet-HL_gldm_DependenceNonUniformityNormalized',
    'wavelet-HL_gldm_DependenceVariance',
    'wavelet-HL_gldm_GrayLevelNonUniformity',
    'wavelet-HL_gldm_GrayLevelVariance',
    'wavelet-HL_gldm_HighGrayLevelEmphasis',
    'wavelet-HL_gldm_LargeDependenceEmphasis',
    'wavelet-HL_gldm_LargeDependenceHighGrayLevelEmphasis',
    'wavelet-HL_gldm_LargeDependenceLowGrayLevelEmphasis',
    'wavelet-HL_gldm_LowGrayLevelEmphasis',
    'wavelet-HL_gldm_SmallDependenceEmphasis',
    'wavelet-HL_gldm_SmallDependenceHighGrayLevelEmphasis',
    'wavelet-HL_gldm_SmallDependenceLowGrayLevelEmphasis',
    'wavelet-HL_glrlm_GrayLevelNonUniformity',
    'wavelet-HL_glrlm_GrayLevelNonUniformityNormalized',
    'wavelet-HL_glrlm_GrayLevelVariance',
    'wavelet-HL_glrlm_HighGrayLevelRunEmphasis',
    'wavelet-HL_glrlm_LongRunEmphasis',
    'wavelet-HL_glrlm_LongRunHighGrayLevelEmphasis',
    'wavelet-HL_glrlm_LongRunLowGrayLevelEmphasis',
    'wavelet-HL_glrlm_LowGrayLevelRunEmphasis',
    'wavelet-HL_glrlm_RunEntropy',
    'wavelet-HL_glrlm_RunLengthNonUniformity',
    'wavelet-HL_glrlm_RunLengthNonUniformityNormalized',
    'wavelet-HL_glrlm_RunPercentage',
    'wavelet-HL_glrlm_RunVariance',
    'wavelet-HL_glrlm_ShortRunEmphasis',
    'wavelet-HL_glrlm_ShortRunHighGrayLevelEmphasis',
    'wavelet-HL_glrlm_ShortRunLowGrayLevelEmphasis',
    'wavelet-HL_glszm_GrayLevelNonUniformity',
    'wavelet-HL_glszm_GrayLevelNonUniformityNormalized',
    'wavelet-HL_glszm_GrayLevelVariance',
    'wavelet-HL_glszm_HighGrayLevelZoneEmphasis',
    'wavelet-HL_glszm_LargeAreaEmphasis',
    'wavelet-HL_glszm_LargeAreaHighGrayLevelEmphasis',
    'wavelet-HL_glszm_LargeAreaLowGrayLevelEmphasis',
    'wavelet-HL_glszm_LowGrayLevelZoneEmphasis',
    'wavelet-HL_glszm_SizeZoneNonUniformity',
    'wavelet-HL_glszm_SizeZoneNonUniformityNormalized',
    'wavelet-HL_glszm_SmallAreaEmphasis',
    'wavelet-HL_glszm_SmallAreaHighGrayLevelEmphasis',
    'wavelet-HL_glszm_SmallAreaLowGrayLevelEmphasis',
    'wavelet-HL_glszm_ZoneEntropy',
    'wavelet-HL_glszm_ZonePercentage',
    'wavelet-HL_glszm_ZoneVariance',
    'wavelet-HL_ngtdm_Busyness',
    'wavelet-HL_ngtdm_Coarseness',
    'wavelet-HL_ngtdm_Complexity',
    'wavelet-HL_ngtdm_Contrast',
    'wavelet-HL_ngtdm_Strength',
    'wavelet-HH_firstorder_10Percentile',
    'wavelet-HH_firstorder_90Percentile',
    'wavelet-HH_firstorder_Energy',
    'wavelet-HH_firstorder_Entropy',
    'wavelet-HH_firstorder_InterquartileRange',
    'wavelet-HH_firstorder_Kurtosis',
    'wavelet-HH_firstorder_Maximum',
    'wavelet-HH_firstorder_MeanAbsoluteDeviation',
    'wavelet-HH_firstorder_Mean',
    'wavelet-HH_firstorder_Median',
    'wavelet-HH_firstorder_Minimum',
    'wavelet-HH_firstorder_Range',
    'wavelet-HH_firstorder_RobustMeanAbsoluteDeviation',
    'wavelet-HH_firstorder_RootMeanSquared',
    'wavelet-HH_firstorder_Skewness',
    'wavelet-HH_firstorder_TotalEnergy',
    'wavelet-HH_firstorder_Uniformity',
    'wavelet-HH_firstorder_Variance',
    'wavelet-HH_glcm_Autocorrelation',
    'wavelet-HH_glcm_ClusterProminence',
    'wavelet-HH_glcm_ClusterShade',
    'wavelet-HH_glcm_ClusterTendency',
    'wavelet-HH_glcm_Contrast',
    'wavelet-HH_glcm_Correlation',
    'wavelet-HH_glcm_DifferenceAverage',
    'wavelet-HH_glcm_DifferenceEntropy',
    'wavelet-HH_glcm_DifferenceVariance',
    'wavelet-HH_glcm_Id',
    'wavelet-HH_glcm_Idm',
    'wavelet-HH_glcm_Idmn',
    'wavelet-HH_glcm_Idn',
    'wavelet-HH_glcm_Imc1',
    'wavelet-HH_glcm_Imc2',
    'wavelet-HH_glcm_InverseVariance',
    'wavelet-HH_glcm_JointAverage',
    'wavelet-HH_glcm_JointEnergy',
    'wavelet-HH_glcm_JointEntropy',
    'wavelet-HH_glcm_MCC',
    'wavelet-HH_glcm_MaximumProbability',
    'wavelet-HH_glcm_SumAverage',
    'wavelet-HH_glcm_SumEntropy',
    'wavelet-HH_glcm_SumSquares',
    'wavelet-HH_gldm_DependenceEntropy',
    'wavelet-HH_gldm_DependenceNonUniformity',
    'wavelet-HH_gldm_DependenceNonUniformityNormalized',
    'wavelet-HH_gldm_DependenceVariance',
    'wavelet-HH_gldm_GrayLevelNonUniformity',
    'wavelet-HH_gldm_GrayLevelVariance',
    'wavelet-HH_gldm_HighGrayLevelEmphasis',
    'wavelet-HH_gldm_LargeDependenceEmphasis',
    'wavelet-HH_gldm_LargeDependenceHighGrayLevelEmphasis',
    'wavelet-HH_gldm_LargeDependenceLowGrayLevelEmphasis',
    'wavelet-HH_gldm_LowGrayLevelEmphasis',
    'wavelet-HH_gldm_SmallDependenceEmphasis',
    'wavelet-HH_gldm_SmallDependenceHighGrayLevelEmphasis',
    'wavelet-HH_gldm_SmallDependenceLowGrayLevelEmphasis',
    'wavelet-HH_glrlm_GrayLevelNonUniformity',
    'wavelet-HH_glrlm_GrayLevelNonUniformityNormalized',
    'wavelet-HH_glrlm_GrayLevelVariance',
    'wavelet-HH_glrlm_HighGrayLevelRunEmphasis',
    'wavelet-HH_glrlm_LongRunEmphasis',
    'wavelet-HH_glrlm_LongRunHighGrayLevelEmphasis',
    'wavelet-HH_glrlm_LongRunLowGrayLevelEmphasis',
    'wavelet-HH_glrlm_LowGrayLevelRunEmphasis',
    'wavelet-HH_glrlm_RunEntropy',
    'wavelet-HH_glrlm_RunLengthNonUniformity',
    'wavelet-HH_glrlm_RunLengthNonUniformityNormalized',
    'wavelet-HH_glrlm_RunPercentage',
    'wavelet-HH_glrlm_RunVariance',
    'wavelet-HH_glrlm_ShortRunEmphasis',
    'wavelet-HH_glrlm_ShortRunHighGrayLevelEmphasis',
    'wavelet-HH_glrlm_ShortRunLowGrayLevelEmphasis',
    'wavelet-HH_glszm_GrayLevelNonUniformity',
    'wavelet-HH_glszm_GrayLevelNonUniformityNormalized',
    'wavelet-HH_glszm_GrayLevelVariance',
    'wavelet-HH_glszm_HighGrayLevelZoneEmphasis',
    'wavelet-HH_glszm_LargeAreaEmphasis',
    'wavelet-HH_glszm_LargeAreaHighGrayLevelEmphasis',
    'wavelet-HH_glszm_LargeAreaLowGrayLevelEmphasis',
    'wavelet-HH_glszm_LowGrayLevelZoneEmphasis',
    'wavelet-HH_glszm_SizeZoneNonUniformity',
    'wavelet-HH_glszm_SizeZoneNonUniformityNormalized',
    'wavelet-HH_glszm_SmallAreaEmphasis',
    'wavelet-HH_glszm_SmallAreaHighGrayLevelEmphasis',
    'wavelet-HH_glszm_SmallAreaLowGrayLevelEmphasis',
    'wavelet-HH_glszm_ZoneEntropy',
    'wavelet-HH_glszm_ZonePercentage',
    'wavelet-HH_glszm_ZoneVariance',
    'wavelet-HH_ngtdm_Busyness',
    'wavelet-HH_ngtdm_Coarseness',
    'wavelet-HH_ngtdm_Complexity',
    'wavelet-HH_ngtdm_Contrast',
    'wavelet-HH_ngtdm_Strength',
    'wavelet-LL_firstorder_10Percentile',
    'wavelet-LL_firstorder_90Percentile',
    'wavelet-LL_firstorder_Energy',
    'wavelet-LL_firstorder_Entropy',
    'wavelet-LL_firstorder_InterquartileRange',
    'wavelet-LL_firstorder_Kurtosis',
    'wavelet-LL_firstorder_Maximum',
    'wavelet-LL_firstorder_MeanAbsoluteDeviation',
    'wavelet-LL_firstorder_Mean',
    'wavelet-LL_firstorder_Median',
    'wavelet-LL_firstorder_Minimum',
    'wavelet-LL_firstorder_Range',
    'wavelet-LL_firstorder_RobustMeanAbsoluteDeviation',
    'wavelet-LL_firstorder_RootMeanSquared',
    'wavelet-LL_firstorder_Skewness',
    'wavelet-LL_firstorder_TotalEnergy',
    'wavelet-LL_firstorder_Uniformity',
    'wavelet-LL_firstorder_Variance',
    'wavelet-LL_glcm_Autocorrelation',
    'wavelet-LL_glcm_ClusterProminence',
    'wavelet-LL_glcm_ClusterShade',
    'wavelet-LL_glcm_ClusterTendency',
    'wavelet-LL_glcm_Contrast',
    'wavelet-LL_glcm_Correlation',
    'wavelet-LL_glcm_DifferenceAverage',
    'wavelet-LL_glcm_DifferenceEntropy',
    'wavelet-LL_glcm_DifferenceVariance',
    'wavelet-LL_glcm_Id',
    'wavelet-LL_glcm_Idm',
    'wavelet-LL_glcm_Idmn',
    'wavelet-LL_glcm_Idn',
    'wavelet-LL_glcm_Imc1',
    'wavelet-LL_glcm_Imc2',
    'wavelet-LL_glcm_InverseVariance',
    'wavelet-LL_glcm_JointAverage',
    'wavelet-LL_glcm_JointEnergy',
    'wavelet-LL_glcm_JointEntropy',
    'wavelet-LL_glcm_MCC',
    'wavelet-LL_glcm_MaximumProbability',
    'wavelet-LL_glcm_SumAverage',
    'wavelet-LL_glcm_SumEntropy',
    'wavelet-LL_glcm_SumSquares',
    'wavelet-LL_gldm_DependenceEntropy',
    'wavelet-LL_gldm_DependenceNonUniformity',
    'wavelet-LL_gldm_DependenceNonUniformityNormalized',
    'wavelet-LL_gldm_DependenceVariance',
    'wavelet-LL_gldm_GrayLevelNonUniformity',
    'wavelet-LL_gldm_GrayLevelVariance',
    'wavelet-LL_gldm_HighGrayLevelEmphasis',
    'wavelet-LL_gldm_LargeDependenceEmphasis',
    'wavelet-LL_gldm_LargeDependenceHighGrayLevelEmphasis',
    'wavelet-LL_gldm_LargeDependenceLowGrayLevelEmphasis',
    'wavelet-LL_gldm_LowGrayLevelEmphasis',
    'wavelet-LL_gldm_SmallDependenceEmphasis',
    'wavelet-LL_gldm_SmallDependenceHighGrayLevelEmphasis',
    'wavelet-LL_gldm_SmallDependenceLowGrayLevelEmphasis',
    'wavelet-LL_glrlm_GrayLevelNonUniformity',
    'wavelet-LL_glrlm_GrayLevelNonUniformityNormalized',
    'wavelet-LL_glrlm_GrayLevelVariance',
    'wavelet-LL_glrlm_HighGrayLevelRunEmphasis',
    'wavelet-LL_glrlm_LongRunEmphasis',
    'wavelet-LL_glrlm_LongRunHighGrayLevelEmphasis',
    'wavelet-LL_glrlm_LongRunLowGrayLevelEmphasis',
    'wavelet-LL_glrlm_LowGrayLevelRunEmphasis',
    'wavelet-LL_glrlm_RunEntropy',
    'wavelet-LL_glrlm_RunLengthNonUniformity',
    'wavelet-LL_glrlm_RunLengthNonUniformityNormalized',
    'wavelet-LL_glrlm_RunPercentage',
    'wavelet-LL_glrlm_RunVariance',
    'wavelet-LL_glrlm_ShortRunEmphasis',
    'wavelet-LL_glrlm_ShortRunHighGrayLevelEmphasis',
    'wavelet-LL_glrlm_ShortRunLowGrayLevelEmphasis',
    'wavelet-LL_glszm_GrayLevelNonUniformity',
    'wavelet-LL_glszm_GrayLevelNonUniformityNormalized',
    'wavelet-LL_glszm_GrayLevelVariance',
    'wavelet-LL_glszm_HighGrayLevelZoneEmphasis',
    'wavelet-LL_glszm_LargeAreaEmphasis',
    'wavelet-LL_glszm_LargeAreaHighGrayLevelEmphasis',
    'wavelet-LL_glszm_LargeAreaLowGrayLevelEmphasis',
    'wavelet-LL_glszm_LowGrayLevelZoneEmphasis',
    'wavelet-LL_glszm_SizeZoneNonUniformity',
    'wavelet-LL_glszm_SizeZoneNonUniformityNormalized',
    'wavelet-LL_glszm_SmallAreaEmphasis',
    'wavelet-LL_glszm_SmallAreaHighGrayLevelEmphasis',
    'wavelet-LL_glszm_SmallAreaLowGrayLevelEmphasis',
    'wavelet-LL_glszm_ZoneEntropy',
    'wavelet-LL_glszm_ZonePercentage',
    'wavelet-LL_glszm_ZoneVariance',
    'wavelet-LL_ngtdm_Busyness',
    'wavelet-LL_ngtdm_Coarseness',
    'wavelet-LL_ngtdm_Complexity',
    'wavelet-LL_ngtdm_Contrast',
    'wavelet-LL_ngtdm_Strength',
    'Elongation',
    'MajorAxisLength',
    'MaximumDiameter',
    'MeshSurface',
    'MinorAxisLength',
    'Perimeter',
    'PerimeterSurfaceRatio',
    'PixelSurface',
    'Sphericity'
)

EXPECTED_COLUMNS: Tuple[str, ...] = ("ID",) + EXPECTED_FEATURES

SHAPE2D_OUTPUT_NAMES: Tuple[str, ...] = (
    "Elongation",
    "MajorAxisLength",
    "MaximumDiameter",
    "MeshSurface",
    "MinorAxisLength",
    "Perimeter",
    "PerimeterSurfaceRatio",
    "PixelSurface",
    "Sphericity",
)

MAIN_IMAGE_TYPES: Tuple[str, ...] = (
    "Original",
    "Exponential",
    "Gradient",
    "Logarithm",
    "Square",
    "SquareRoot",
    "Wavelet",
)

MAIN_FEATURE_CLASSES: Tuple[str, ...] = (
    "shape",
    "firstorder",
    "glcm",
    "glrlm",
    "glszm",
    "gldm",
    "ngtdm",
)






def configure_logging() -> None:
    BASE_DIR.mkdir(parents=True, exist_ok=True)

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
    lower = path.name.lower()
    return path.is_file() and (
        lower.endswith(".nii.gz") or lower.endswith(".nii")
    )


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
        key=lambda p: natural_sort_key(p.name),
    ):
        if not is_nifti_file(path):
            continue

        if path.name in index:
            raise RuntimeError(
                f'Duplicate filenames prevent safe matching: {path.name}'
            )

        index[path.name] = path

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


def prepare_binary_mask(mask: sitk.Image) -> sitk.Image:
    mask_array = sitk.GetArrayFromImage(mask)

    if mask_array.size == 0:
        raise ValueError('Label array is empty.')

    if not np.all(np.isfinite(mask_array)):
        raise ValueError('Label contains NaN or Inf.')

    if BINARIZE_ALL_POSITIVE_LABELS:
        binary_array = (mask_array > 0).astype(np.uint8)
    else:
        binary_array = (
            np.rint(mask_array).astype(np.int64) == LABEL_VALUE
        ).astype(np.uint8)

    foreground_count = int(np.count_nonzero(binary_array))

    if foreground_count == 0:
        raise ValueError('Label is empty; no ROI foreground pixels were found.')

    binary_mask = sitk.GetImageFromArray(binary_array)
    binary_mask.CopyInformation(mask)

    return sitk.Cast(binary_mask, sitk.sitkUInt8)


def get_force2d_dimension(
    image: sitk.Image,
    mask: sitk.Image,
) -> int:

    if image.GetDimension() != 3 or mask.GetDimension() != 3:
        raise ValueError(
            f'Only single-slice 2D NIfTI files stored as 3D are supported. Image dimension={image.GetDimension()}, mask dimension={mask.GetDimension()}'
        )

    if image.GetSize() != mask.GetSize():
        raise ValueError(
            f'Image and label sizes differ: image={image.GetSize()}, mask={mask.GetSize()}'
        )

    image_singleton_axes = [
        axis
        for axis, size in enumerate(image.GetSize())
        if int(size) == 1
    ]
    mask_singleton_axes = [
        axis
        for axis, size in enumerate(mask.GetSize())
        if int(size) == 1
    ]

    if len(image_singleton_axes) != 1:
        raise ValueError(
            f'The image must have exactly one singleton dimension. Image size={image.GetSize()}, singleton axes={image_singleton_axes}'
        )

    if image_singleton_axes != mask_singleton_axes:
        raise ValueError(
            f'The image and label singleton axes differ. Image axes={image_singleton_axes}, mask axes={mask_singleton_axes}'
        )

    sitk_singleton_axis = int(image_singleton_axes[0])
    pyradiomics_dimension = int(2 - sitk_singleton_axis)

    if pyradiomics_dimension not in (0, 1, 2):
        raise RuntimeError(
            f'Invalid force2Ddimension: {pyradiomics_dimension}'
        )

    return pyradiomics_dimension


def load_and_prepare_case(
    image_path: Path,
    mask_path: Path,
) -> Tuple[sitk.Image, sitk.Image, int, bool]:
    image = sitk.ReadImage(str(image_path))
    mask = sitk.ReadImage(str(mask_path))

    if image.GetDimension() != 3 or mask.GetDimension() != 3:
        raise ValueError(
            f'Images and labels must both be single-slice NIfTI files stored as 3D. Image dimension={image.GetDimension()}, label dimension={mask.GetDimension()}'
        )

    mask_was_resampled = False

    if not geometry_matches(image, mask):
        if not AUTO_RESAMPLE_MASK_TO_IMAGE:
            raise ValueError(
                f'Image and label geometry differ, and automatic label alignment is disabled.\nImage size={image.GetSize()}, spacing={image.GetSpacing()}, origin={image.GetOrigin()}\nlabel size={mask.GetSize()}, spacing={mask.GetSpacing()}, origin={mask.GetOrigin()}'
            )

        logging.warning(
            'Label and image geometry differ; aligning the label with nearest-neighbor interpolation: %s',
            mask_path.name,
        )
        mask = resample_mask_to_image(mask, image)
        mask_was_resampled = True

    binary_mask = prepare_binary_mask(mask)
    force2d_dimension = get_force2d_dimension(
        image,
        binary_mask,
    )


    image = sitk.Cast(image, sitk.sitkFloat32)

    return (
        image,
        binary_mask,
        force2d_dimension,
        mask_was_resampled,
    )






_MAIN_EXTRACTOR_CACHE: Dict[
    int,
    featureextractor.RadiomicsFeatureExtractor,
] = {}

_SHAPE2D_EXTRACTOR_CACHE: Dict[
    int,
    featureextractor.RadiomicsFeatureExtractor,
] = {}


def build_main_extractor(
    force2d_dimension: int,
) -> featureextractor.RadiomicsFeatureExtractor:
    settings = {
        "binWidth": BIN_WIDTH,
        "resampledPixelSpacing": list(
            MAIN_RESAMPLED_PIXEL_SPACING
        ),
        "interpolator": sitk.sitkBSpline,
        "normalize": NORMALIZE,
        "normalizeScale": NORMALIZE_SCALE,
        "force2D": True,
        "force2Ddimension": force2d_dimension,
        "minimumROIDimensions": 2,
        "correctMask": True,
        "label": LABEL_VALUE,
        "geometryTolerance": GEOMETRY_TOLERANCE,
        "additionalInfo": False,
    }

    extractor = featureextractor.RadiomicsFeatureExtractor(
        **settings
    )


    extractor.disableAllImageTypes()

    for image_type in MAIN_IMAGE_TYPES:
        extractor.enableImageTypeByName(image_type)


    extractor.disableAllFeatures()

    for feature_class in MAIN_FEATURE_CLASSES:
        extractor.enableFeatureClassByName(feature_class)

    return extractor


def get_main_extractor(
    force2d_dimension: int,
) -> featureextractor.RadiomicsFeatureExtractor:
    if force2d_dimension not in _MAIN_EXTRACTOR_CACHE:
        _MAIN_EXTRACTOR_CACHE[force2d_dimension] = (
            build_main_extractor(force2d_dimension)
        )

    return _MAIN_EXTRACTOR_CACHE[force2d_dimension]


def build_shape2d_extractor(
    force2d_dimension: int,
) -> featureextractor.RadiomicsFeatureExtractor:

    settings = {
        "force2D": True,
        "force2Ddimension": force2d_dimension,
        "minimumROIDimensions": 2,
        "correctMask": True,
        "label": LABEL_VALUE,
        "geometryTolerance": GEOMETRY_TOLERANCE,
        "additionalInfo": False,
    }

    extractor = featureextractor.RadiomicsFeatureExtractor(
        **settings
    )

    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")

    extractor.disableAllFeatures()
    extractor.enableFeatureClassByName("shape2D")

    return extractor


def get_shape2d_extractor(
    force2d_dimension: int,
) -> featureextractor.RadiomicsFeatureExtractor:
    if force2d_dimension not in _SHAPE2D_EXTRACTOR_CACHE:
        _SHAPE2D_EXTRACTOR_CACHE[force2d_dimension] = (
            build_shape2d_extractor(force2d_dimension)
        )

    return _SHAPE2D_EXTRACTOR_CACHE[force2d_dimension]






def remove_diagnostics(
    result: Mapping[str, object],
) -> Dict[str, object]:
    return {
        key: value
        for key, value in result.items()
        if not key.startswith("diagnostics_")
    }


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

    if not math.isfinite(number):
        if FAIL_ON_NONFINITE_FEATURE:
            raise ValueError(
                f'Feature {feature_name} has a nonfinite value: {number}'
            )

    return number


def extract_953_features(
    image_path: Path,
    mask_path: Path,
) -> Tuple[Dict[str, float], Dict[str, object]]:
    (
        image,
        binary_mask,
        force2d_dimension,
        mask_was_resampled,
    ) = load_and_prepare_case(
        image_path=image_path,
        mask_path=mask_path,
    )

    logging.info(
        "  size=%s | spacing=%s | force2Ddimension=%d",
        image.GetSize(),
        tuple(round(v, 6) for v in image.GetSpacing()),
        force2d_dimension,
    )

    main_result = remove_diagnostics(
        get_main_extractor(force2d_dimension).execute(
            image,
            binary_mask,
            label=LABEL_VALUE,
        )
    )

    shape2d_result = remove_diagnostics(
        get_shape2d_extractor(force2d_dimension).execute(
            image,
            binary_mask,
            label=LABEL_VALUE,
        )
    )

    combined: Dict[str, object] = dict(main_result)

    for output_name in SHAPE2D_OUTPUT_NAMES:
        source_name = f"original_shape2D_{output_name}"

        if source_name not in shape2d_result:
            available_shape2d = sorted(
                key
                for key in shape2d_result
                if "shape2D" in key
            )

            raise KeyError(
                f'PyRadiomics did not return the shape2D features required by the reference table: {source_name}. Current force2Ddimension={force2d_dimension}; available shape2D features={available_shape2d}'
            )


        combined[output_name] = shape2d_result[source_name]

    missing_features = [
        feature_name
        for feature_name in EXPECTED_FEATURES
        if feature_name not in combined
    ]

    if missing_features:
        preview = ", ".join(missing_features[:30])
        suffix = " ..." if len(missing_features) > 30 else ""

        raise KeyError(
            f'The output is missing {len(missing_features)} reference features: {preview}{suffix}'
        )

    ordered_features: Dict[str, float] = {
        feature_name: scalar_to_python(
            combined[feature_name],
            feature_name,
        )
        for feature_name in EXPECTED_FEATURES
    }

    if len(ordered_features) != 953:
        raise RuntimeError(
            f'Incorrect feature count: expected 953, actual {len(ordered_features)}'
        )

    nonfinite_features = [
        name
        for name, value in ordered_features.items()
        if not math.isfinite(value)
    ]

    metadata: Dict[str, object] = {
        "force2Ddimension": force2d_dimension,
        "mask_resampled": mask_was_resampled,
        "nonfinite_count": len(nonfinite_features),
        "nonfinite_features": ";".join(nonfinite_features),
    }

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
            f'Output exists and OVERWRITE_OUTPUT=False: {output_path}'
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
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def save_failed_cases(
    failed_rows: Sequence[Mapping[str, object]],
    failed_csv: Path,
) -> None:
    columns = (
        "dataset",
        "ID",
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
            fieldnames=columns,
            extrasaction="ignore",
        )
        writer.writeheader()

        for row in failed_rows:
            writer.writerow(row)






def validate_reference_features() -> None:
    if len(EXPECTED_FEATURES) != 953:
        raise RuntimeError(
            f'Expected 953 built-in reference features; actual: {len(EXPECTED_FEATURES)}'
        )

    if len(set(EXPECTED_FEATURES)) != 953:
        raise RuntimeError('Duplicate reference feature names.')

    if tuple(EXPECTED_FEATURES[-9:]) != SHAPE2D_OUTPUT_NAMES:
        raise RuntimeError(
            'The last nine reference features do not match the shape2D configuration.'
        )

    expected_prefix_counts = {
        "original": 107,
        "exponential": 93,
        "gradient": 93,
        "logarithm": 93,
        "square": 93,
        "squareroot": 93,
        "wavelet-LH": 93,
        "wavelet-HL": 93,
        "wavelet-HH": 93,
        "wavelet-LL": 93,
    }

    actual_prefix_counts: Dict[str, int] = {}

    for feature_name in EXPECTED_FEATURES[:-9]:
        prefix = feature_name.split("_", 1)[0]
        actual_prefix_counts[prefix] = (
            actual_prefix_counts.get(prefix, 0) + 1
        )

    if actual_prefix_counts != expected_prefix_counts:
        raise RuntimeError(
            f'The reference feature layout does not match the expected layout; actual={actual_prefix_counts}'
        )


def validate_dataset_configuration() -> None:
    seen_outputs = set()

    for dataset in DATASETS:
        output_key = str(dataset.output_csv)

        if output_key in seen_outputs:
            raise RuntimeError(
                f'Duplicate output path: {dataset.output_csv}'
            )

        seen_outputs.add(output_key)






def process_dataset(
    dataset: DatasetConfig,
) -> Dict[str, object]:
    logging.info("=" * 100)
    logging.info('Dataset: %s', dataset.name)
    logging.info('Image directory: %s', dataset.image_dir)
    logging.info('Label directory: %s', dataset.label_dir)
    logging.info('Results CSV: %s', dataset.output_csv)

    image_index = build_file_index(dataset.image_dir)
    label_index = build_file_index(dataset.label_dir)

    common_names = sorted(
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
        common_names = common_names[:MAX_CASES_PER_DATASET]

    logging.info('Image count: %d', len(image_index))
    logging.info('Label count: %d', len(label_index))
    logging.info('Exact filename matches: %d', len(common_names))
    logging.info('Missing labels: %d', len(images_without_labels))
    logging.info('Missing images: %d', len(labels_without_images))

    if images_without_labels:
        logging.warning(
            'First 10 images without a matching label: %s',
            ", ".join(images_without_labels[:10]),
        )

    if labels_without_images:
        logging.warning(
            'First 10 labels without a matching image: %s',
            ", ".join(labels_without_images[:10]),
        )

    if not common_names:
        raise RuntimeError(
            f'Dataset {dataset.name}No image and label cases matched by filename.'
        )

    successful_rows: List[Dict[str, object]] = []
    failed_rows: List[Dict[str, object]] = []

    nonfinite_case_count = 0
    resampled_mask_count = 0

    for case_index, filename in enumerate(
        common_names,
        start=1,
    ):
        image_path = image_index[filename]
        label_path = label_index[filename]

        logging.info(
            '[%s] [%d/%d] Processing: %s',
            dataset.name,
            case_index,
            len(common_names),
            filename,
        )

        try:
            features, metadata = extract_953_features(
                image_path=image_path,
                mask_path=label_path,
            )

            row: Dict[str, object] = {"ID": filename}
            row.update(features)
            successful_rows.append(row)

            if bool(metadata["mask_resampled"]):
                resampled_mask_count += 1

            nonfinite_count = int(metadata["nonfinite_count"])

            if nonfinite_count > 0:
                nonfinite_case_count += 1
                logging.warning(
                    '[%s] %s contains %d NaN/Inf features: %s',
                    dataset.name,
                    filename,
                    nonfinite_count,
                    metadata["nonfinite_features"],
                )

            logging.info(
                '[%s] Success: %s | feature count=%d',
                dataset.name,
                filename,
                len(features),
            )

        except Exception as exc:
            failed_rows.append({
                "dataset": dataset.name,
                "ID": filename,
                "image_path": str(image_path),
                "label_path": str(label_path),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })

            logging.error(
                '[%s] Failed: %s | %s: %s',
                dataset.name,
                filename,
                type(exc).__name__,
                exc,
            )

        should_checkpoint = (
            case_index % CHECKPOINT_EVERY == 0
            or case_index == len(common_names)
        )

        if should_checkpoint:
            checkpoint_df = pd.DataFrame(
                successful_rows,
                columns=EXPECTED_COLUMNS,
            )

            save_dataframe_atomic(
                checkpoint_df,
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

    final_df = pd.DataFrame(
        successful_rows,
        columns=EXPECTED_COLUMNS,
    )

    if tuple(final_df.columns) != EXPECTED_COLUMNS:
        raise RuntimeError(
            f'Dataset {dataset.name} has an incorrect final header order.'
        )

    if final_df.shape[1] != 954:
        raise RuntimeError(
            f'Dataset {dataset.name}Incorrect output column count: expected 954, actual {final_df.shape[1]}'
        )

    save_dataframe_atomic(
        final_df,
        dataset.output_csv,
    )

    save_failed_cases(
        failed_rows,
        dataset.failed_csv,
    )

    summary = {
        "dataset": dataset.name,
        "image_count": len(image_index),
        "label_count": len(label_index),
        "matched_count": len(common_names),
        "success_count": len(successful_rows),
        "failed_count": len(failed_rows),
        "images_without_labels": len(images_without_labels),
        "labels_without_images": len(labels_without_images),
        "mask_resampled_count": resampled_mask_count,
        "nonfinite_case_count": nonfinite_case_count,
        "output_csv": str(dataset.output_csv),
        "failed_csv": str(dataset.failed_csv),
        "status": (
            "success"
            if len(failed_rows) == 0
            else "partial_failure"
        ),
        "dataset_error": "",
    }

    logging.info(
        '[%s] Finished: successful=%d, failed=%d, output=%s',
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

    logging.info("=" * 100)
    logging.info('Extracting 953 2D MaxROI radiomics features for Interal_Test_Pre.')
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
    logging.info('Final output column count: %d', len(EXPECTED_COLUMNS))
    logging.info("binWidth：%s", BIN_WIDTH)
    logging.info(
        'Resampling spacing for the main features: %s',
        MAIN_RESAMPLED_PIXEL_SPACING,
    )
    logging.info("normalize：%s", NORMALIZE)

    dataset_summaries: List[Dict[str, object]] = []

    for dataset in DATASETS:
        try:
            dataset_summaries.append(
                process_dataset(dataset)
            )
        except Exception as exc:
            logging.exception(
                'Dataset failed: %s | %s: %s',
                dataset.name,
                type(exc).__name__,
                exc,
            )

            dataset_summaries.append({
                "dataset": dataset.name,
                "image_count": "",
                "label_count": "",
                "matched_count": "",
                "success_count": 0,
                "failed_count": "",
                "images_without_labels": "",
                "labels_without_images": "",
                "mask_resampled_count": "",
                "nonfinite_case_count": "",
                "output_csv": str(dataset.output_csv),
                "failed_csv": str(dataset.failed_csv),
                "status": "dataset_failure",
                "dataset_error": (
                    f"{type(exc).__name__}: {exc}"
                ),
            })

    summary_df = pd.DataFrame(dataset_summaries)
    save_dataframe_atomic(
        summary_df,
        GLOBAL_SUMMARY_PATH,
    )

    total_success = int(
        pd.to_numeric(
            summary_df["success_count"],
            errors="coerce",
        ).fillna(0).sum()
    )

    partial_or_failed = summary_df[
        summary_df["status"] != "success"
    ]

    logging.info("=" * 100)
    logging.info('Finished processing Interal_Test_Pre.')
    logging.info('Total successful cases: %d', total_success)
    logging.info(
        'Datasets with failed or partially failed processing: %d',
        len(partial_or_failed),
    )
    logging.info('Global summary: %s', GLOBAL_SUMMARY_PATH)
    logging.info('Global log: %s', GLOBAL_LOG_PATH)

    if len(partial_or_failed) > 0:
        logging.warning(
            'Some cases or datasets failed. Successful results were saved. Check the failed_cases.csv files and the global log.'
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
