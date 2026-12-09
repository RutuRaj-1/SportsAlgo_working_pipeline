"""Feature-space provenance shared by Stage 2b and player reference extraction."""


def swin6_preprocessing(height: int, width: int, aspect_preserve: bool) -> dict:
    return {
        "input_h": height,
        "input_w": width,
        "aspect_preserve": aspect_preserve,
        "imagenet_normalized": True,
        "preprocessing_version": "stage2b_rgb_imagenet_v1",
        "feature_extraction_version": "bpbreid_parts_v1",
    }
