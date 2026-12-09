import argparse

from Pipeline import DINGO_pipeline, DingoModelType
from scenario.setUpLoggerScenario import setUpLoggerScenario


def Main(args):
    scenario, logger, _, _ = setUpLoggerScenario()
    samples_by_model = {}
    for model_type in DingoModelType:
        pipeline = DINGO_pipeline(
            logger, scenario, generateData=False, model_type=model_type
        )
        result = pipeline.infer(
            num_samples=args.num_samples_to_plot,
            model_name=args.checkpoint_name,
            importance_sample=True,
        )
        samples_by_model[model_type] = result.samples
        logger.info("Retained %d weighted draws for %s.", result.num_samples, model_type.value)
    return samples_by_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample all three Dingo architectures.")
    parser.add_argument("--num-samples-to-plot", type=int, default=20_000)
    parser.add_argument(
        "--checkpoint-name", default="model_latest.pt",
        help="Checkpoint filename to load from each model's training directory.",
    )
    Main(parser.parse_args())
