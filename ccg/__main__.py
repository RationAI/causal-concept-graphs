import hydra
import mlflow
from omegaconf import DictConfig, OmegaConf


@hydra.main(config_path="../configs", config_name="base", version_base=None)
def main(config: DictConfig) -> None:
    mlflow.set_experiment(config.metadata.experiment_name)
    with mlflow.start_run(
        run_name=config.metadata.run_name,
        description=config.metadata.description,
    ):
        mlflow.log_text(OmegaConf.to_yaml(config, resolve=True), "configs/config.yaml")
        # your code


if __name__ == "__main__":
    main()
