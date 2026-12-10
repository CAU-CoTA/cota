"""Internal entry point, also embedded in checkpoints."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--settings", required=True)
    inference = sub.add_parser("predict")
    inference.add_argument("--checkpoint", required=True)
    inference.add_argument("--image", required=True)
    inference.add_argument("--output", required=True)
    inference.add_argument("--device", default="cpu")
    export = sub.add_parser("export")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--package-name", default="heatmap_generator")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--checkpoint", required=True)
    evaluation.add_argument("--dataset-path", required=True)
    evaluation.add_argument("--annotations", required=True)
    evaluation.add_argument("--output", required=True)
    evaluation.add_argument("--device", default="cpu")
    evaluation.add_argument("--batch-size", type=int, default=16)
    evaluation.add_argument("--num-workers", type=int, default=0)
    evaluation.add_argument("--resources-json", help="Resource locations for checkpoint-defined validation augmentation")
    args = parser.parse_args()
    if args.command == "train":
        settings = json.loads(Path(args.settings).read_text(encoding="utf-8"))
        from training.trainer import train
        train(settings)
    elif args.command == "predict":
        from .inference import predict
        predict(args.checkpoint, args.image, args.output, args.device)
    elif args.command == "export":
        from .exporting import export_model
        export_model(args.checkpoint, args.output, args.package_name)
    else:
        from evaluation.checkpoint import evaluate
        evaluate(args.checkpoint, args.dataset_path, args.annotations, args.output,
                 args.device, args.batch_size, args.num_workers,
                 json.loads(Path(args.resources_json).read_text(encoding="utf-8")) if args.resources_json else {})


if __name__ == "__main__":
    main()
