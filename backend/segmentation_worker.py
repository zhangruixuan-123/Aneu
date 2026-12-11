
import contextlib
import json
import os
from pathlib import Path
import sys
import types

os.environ.pop("nnUNet_compile", None)
os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = Path(os.environ.get("ANEUDSAPILOT_SEGMENTATION_ROOT", PROJECT_ROOT / "data" / "segmentation"))
MODEL = (MODEL_ROOT / "Data/nnUNet_preprocessed/nnUNet_results/Dataset773_IAsLocation"
         / "nnUNetTrainerMambaClinix_DecoderLastBADA__nnUNetPlans__3d_fullres")
MODEL = Path(os.environ.get("ANEUDSAPILOT_SEGMENTATION_MODEL_DIR", MODEL))
TRAINER = "nnUNetTrainerMambaClinix_DecoderLastBADA"
protocol = sys.stdout


def send(**event):
    print(json.dumps(event), file=protocol, flush=True)


def segment(image, output):
    local_fork = MODEL_ROOT / "mambaclinix"
    bundled_fork = PROJECT_ROOT / "Segmentation"
    source = Path(os.environ.get(
        "ANEUDSAPILOT_SEGMENTATION_SOURCE",
        local_fork if (local_fork / "nnunetv2").is_dir() else bundled_fork,
    ))
    deps = Path(sys.prefix).parent / "nnUNeT/Lib/site-packages"
    checkpoint = MODEL / "fold_0/checkpoint_best.pth"
    if not source.is_dir() or not deps.is_dir():
        raise RuntimeError("The local MambaClinix source or nnUNeT dependencies were not found.")
    if not all(p.is_file() for p in (checkpoint, MODEL/"dataset.json", MODEL/"plans.json")):
        raise RuntimeError("The fold_0 checkpoint, dataset.json or plans.json was not found.")
    sys.path.insert(0, str(source))
    sys.path.append(str(deps))

    import nibabel as nib
    import numpy as np
    import torch
    from windows_mamba import Mamba
    shim = types.ModuleType("mamba_ssm")
    shim.Mamba = Mamba
    sys.modules["mamba_ssm"] = shim
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainerMambaClinix_DecoderLastBADA import (
        nnUNetTrainerMambaClinix_DecoderLastBADA as Trainer,
    )
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the local lasso environment.")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    send(progress=5, stage="Loading model")
    dataset = json.loads((MODEL/"dataset.json").read_text(encoding="utf-8"))
    plans = PlansManager(json.loads((MODEL/"plans.json").read_text(encoding="utf-8")))
    scalar = np.core.multiarray.scalar
    safe = [np.dtype, scalar, (scalar, "numpy.core.multiarray.scalar")]
    safe.extend({type(np.dtype(t)) for t in
                 (np.float16, np.float32, np.float64, np.int8, np.int16,
                  np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64, np.bool_)})
    with torch.serialization.safe_globals(safe):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck["trainer_name"] != TRAINER or ck["init_args"]["configuration"] != "3d_fullres":
        raise RuntimeError("The checkpoint trainer or configuration does not match this application.")
    config = plans.get_configuration("3d_fullres")
    network = Trainer.build_network_architecture(
        plans, dataset, config, determine_num_input_channels(plans, config, dataset),
        enable_deep_supervision=False,
    )
    weights = ck["network_weights"]
    network.load_state_dict(weights, strict=True)
    axes = ck.get("inference_allowed_mirroring_axes")
    del ck

    class Predictor(nnUNetPredictor):
        def _internal_get_sliding_window_slicers(self, image_size):
            windows = super()._internal_get_sliding_window_slicers(image_size)
            self.total = len(windows)
            self.done = 0
            return windows

        def _internal_maybe_mirror_and_predict(self, x):
            logits = super()._internal_maybe_mirror_and_predict(x)
            torch.cuda.synchronize(self.device)
            self.done += 1
            send(progress=min(91, 15 + (76 * self.done)//self.total), stage="Segmenting")
            return logits

        def predict_logits_from_preprocessed_data(self, data):
            send(progress=15, stage="Segmenting")
            logits = super().predict_logits_from_preprocessed_data(data)
            if not torch.isfinite(logits).all().item():
                raise RuntimeError("Model inference produced invalid values.")
            send(progress=93, stage="Restoring image geometry")
            return logits

    predictor = Predictor(device=torch.device("cuda:0"), allow_tqdm=False,
                          perform_everything_on_device=False)
    predictor.manual_initialization(network, plans, config, [weights], dataset, TRAINER, axes)
    send(progress=9, stage="Preprocessing DSA")
    reader = plans.image_reader_writer_class()
    data, props = reader.read_images([str(image)])
    predictor.predict_single_npy_array(data, props, output_file_truncated=str(output)[:-7])
    src, mask = nib.load(image), nib.load(output)
    if mask.shape != src.shape or not np.allclose(mask.affine, src.affine, rtol=0, atol=1e-3):
        raise RuntimeError("The predicted mask does not align with the source DSA geometry.")
    labels = np.unique(np.asanyarray(mask.dataobj))
    if not np.isin(labels, (0, 1)).all():
        raise RuntimeError("The predicted mask contains unsupported labels.")
    if 1 not in labels:
        raise RuntimeError("The segmentation model did not identify an aneurysm ROI in this DSA.")
    send(progress=96, stage="Loading segmentation")


def main():
    try:
        request = json.load(sys.stdin)
        image, output = Path(request["image_path"]), Path(request["mask_path"])
        if not image.name.lower().endswith(".nii.gz") or not output.name.endswith(".nii.gz"):
            raise ValueError("Expected NIfTI .nii.gz files.")
        with contextlib.redirect_stdout(sys.stderr):
            segment(image, output)
        send(ok=True)
    except (ValueError, RuntimeError) as error:
        send(ok=False, error=str(error))
    except Exception as error:
        import traceback
        traceback.print_exc(file=sys.stderr)
        send(ok=False, error=f"Segmentation could not complete ({type(error).__name__}).")
    finally:
        if "output" in locals() and not output.exists():
            sys.stderr.flush()


if __name__ == "__main__":
    main()
