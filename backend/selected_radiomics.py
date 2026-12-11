
from copy import copy
from types import MethodType


def canonical(name):
    return name.replace("-", "_").replace(".", "_").casefold()


def execute_selected(template, image, mask, label, requested, shape2d_names=()):
    if not requested:
        return {}
    plan = {}
    expected = {}
    for name in requested:
        logical = f"original_shape2D_{name}" if name in shape2d_names else name
        image_type, cls, feature = logical.rsplit("_", 2)
        normalized_image = canonical(image_type)
        plan.setdefault(normalized_image, {}).setdefault(cls, []).append(feature)
        expected[canonical(logical)] = name

    shape = {cls: values for cls, values in plan.get("original", {}).items() if cls in ("shape", "shape2D")}
    textures = {im: {cls: values for cls, values in spec.items() if cls not in ("shape", "shape2D")}
                for im, spec in plan.items()}
    textures = {im: spec for im, spec in textures.items() if spec}
    extractor = copy(template)
    extractor.enabledFeatures = shape
    enabled_types = {("lbp3d" if image_type.startswith("lbp_3d_") else image_type.split("_", 1)[0]) for image_type in textures}
    extractor.enabledImagetypes = {
        kind: dict(custom_args) for kind, custom_args in template.enabledImagetypes.items()
        if kind.casefold() in enabled_types
    }
    if "LoG" in extractor.enabledImagetypes:
        args = extractor.enabledImagetypes["LoG"]
        if "sigma" in args:
            args["sigma"] = [sigma for sigma in args["sigma"]
                             if canonical(f"log-sigma-{float(sigma)}-mm-3D") in textures]

    calculate = type(extractor).computeFeatures
    def for_filter(self, image, mask, image_type_name, **kwargs):
        spec = textures.get(canonical(image_type_name))
        if not spec:
            return {}
        self.enabledFeatures = spec
        try:
            return calculate(self, image, mask, image_type_name, **kwargs)
        finally:
            self.enabledFeatures = shape

    extractor.computeFeatures = MethodType(for_filter, extractor)
    all_values = extractor.execute(image, mask, label=label)
    selected = {}
    for generated, value in all_values.items():
        if generated.startswith("diagnostics_"):
            raise ValueError('Selective radiomics extraction unexpectedly enabled diagnostics.')
        token = canonical(generated)
        if token not in expected:
            raise ValueError('Selective radiomics extraction unexpectedly produced unselected features: ' + generated)
        selected[expected[token]] = float(value)
    if set(selected) != set(requested):
        missing = sorted(set(requested) - set(selected))
        raise ValueError('Missing required model features: ' + "、".join(missing[:8]))
    return selected
