import os as _path_os

_RESEARCH_ROOT = _path_os.environ.get(
    "ANEUDSAPILOT_RESEARCH_ROOT",
    _path_os.path.abspath(_path_os.path.join(_path_os.path.dirname(__file__), "..", "data", "research")),
)

from pathlib import Path

SOURCE = Path(_RESEARCH_ROOT)
STENT = SOURCE / r"Neutoform_Atlas\Result\Merge\Model_Merge\Merge\WholeROI-Rad_MaxROI-Rad_PeriROI-Rad\03_Linear_SVM"
COIL = SOURCE / r"diameter\Data\Result\Merge_Reg_τ_Final_GPU\Model_Merge\WholeROI-Rad_MaxROI-Morp\R05_RBF_SVR"
