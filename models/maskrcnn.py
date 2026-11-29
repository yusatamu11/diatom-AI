import torch

from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)

from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor


DEFAULT_MIN_SIZE = 800
DEFAULT_MAX_SIZE = 1333


def add_image_resize_args(parser, *, training=False):
    parser.add_argument(
        "--min_size",
        type=int,
        default=DEFAULT_MIN_SIZE if training else None,
        help="Target short side in pixels. Evaluation uses the checkpoint by default.",
    )
    parser.add_argument(
        "--max_size",
        type=int,
        default=DEFAULT_MAX_SIZE if training else None,
        help="Maximum long side in pixels. Evaluation uses the checkpoint by default.",
    )


def resolve_image_resize(args, checkpoint_metadata=None):
    """Resolve explicit CLI settings, then saved settings, then torchvision defaults."""
    saved = (checkpoint_metadata or {}).get("image_resize") or {}
    short_side = args.min_size
    if short_side is None:
        short_side = saved.get("min_size", DEFAULT_MIN_SIZE)
    long_side = args.max_size
    if long_side is None:
        long_side = saved.get("max_size", DEFAULT_MAX_SIZE)
    short_sides = (short_side,) if isinstance(short_side, int) else tuple(short_side)
    if not short_sides or any(
        type(size) is not int or size <= 0 for size in (*short_sides, long_side)
    ):
        raise ValueError("Image resize sizes must be positive integers")
    print(f"Input resize: min_size={short_sides}, max_size={long_side}")
    return {"min_size": short_sides, "max_size": long_side}


def get_model(num_classes: int, *, min_size=DEFAULT_MIN_SIZE, max_size=DEFAULT_MAX_SIZE):
    """Create a Mask R-CNN model."""
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn(
        weights=weights,
        min_size=min_size,
        max_size=max_size,
    )
    
    #Box predictor
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    
    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features, num_classes
        )
    
    #Mask Predictor
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask,
        hidden_layer,
        num_classes
        )
    
    return model
