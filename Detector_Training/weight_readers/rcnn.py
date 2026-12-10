"""Transfer COCO_V1 Faster R-CNN weights to a narrower ResNet-FPN detector."""
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn


def load(model, config):
    # Let torchvision migrate its legacy FPN and RPN key names before selecting channels.
    weights = FasterRCNN_ResNet50_FPN_Weights[config["weights"]]
    source = fasterrcnn_resnet50_fpn(weights=weights).state_dict()
    state = model.network.state_dict()
    for key, target in state.items():
        if key.startswith("roi_heads.box_predictor."):
            continue
        value = source[key]
        if key.startswith(("backbone.fpn.", "rpn.head.", "roi_heads.box_head.")):
            # fc6 flattens [channel, 7, 7], so a leading channel slice keeps whole RoI maps.
            value = value[tuple(slice(0, size) for size in target.shape)]
        if value.shape != target.shape:
            raise ValueError(f"Incompatible COCO tensor {key}: {value.shape}, expected {target.shape}")
        state[key] = value
    model.network.load_state_dict(state, strict=True)
