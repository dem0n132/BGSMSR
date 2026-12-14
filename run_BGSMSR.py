# -*- coding: utf-8 -*-
"""BGSMSR 运行入口。

用法：
    python run_BGSMSR.py                 # 默认 Beauty
    python run_BGSMSR.py Games
    python run_BGSMSR.py Toys

配置文件按顺序叠加：data.yaml → BGSMSR_<Dataset>.yaml，后写者优先。
"""

import importlib
import os
import sys
from logging import getLogger

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.transform import construct_transform
from recbole.utils import (
    init_logger,
    get_trainer,
    init_seed,
    set_color,
    get_flops,
)

MODEL_NAME = "BGSMSR"


def get_model(model_name):
    module_path = ".".join(["recbole_model", model_name])
    model_module = importlib.import_module(module_path, __name__)
    return getattr(model_module, model_name)


def run_recbole(model, dataset, config_file_list, saved=True):
    model_class = get_model(model)
    config = Config(model=model_class, dataset=dataset, config_file_list=config_file_list)
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    logger = getLogger()
    logger.info(sys.argv)
    logger.info(config)

    dataset = create_dataset(config)
    logger.info(dataset)

    train_data, valid_data, test_data = data_preparation(config, dataset)

    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
    model = model_class(config, train_data._dataset).to(config["device"])
    logger.info(model)

    transform = construct_transform(config)
    try:
        flops = get_flops(model, dataset, config["device"], logger, transform)
        logger.info(set_color("FLOPs", "blue") + f": {flops}")
    except Exception as exc:  # thop 缺失或自定义算子无统计规则时不中断训练
        logger.info(set_color("FLOPs", "blue") + f": skipped ({type(exc).__name__})")

    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)

    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, saved=saved, show_progress=config["show_progress"]
    )
    test_result = trainer.evaluate(
        test_data, load_best_model=saved, show_progress=config["show_progress"]
    )

    logger.info(set_color("best valid ", "yellow") + f": {best_valid_result}")
    logger.info(set_color("test result", "yellow") + f": {test_result}")

    return {
        "best_valid_score": best_valid_score,
        "valid_score_bigger": config["valid_metric_bigger"],
        "best_valid_result": best_valid_result,
        "test_result": test_result,
    }


if __name__ == "__main__":
    dataset = sys.argv[1] if len(sys.argv) > 1 else "Beauty"
    print(f"model={MODEL_NAME} dataset={dataset}")

    result = run_recbole(
        model=MODEL_NAME,
        dataset=dataset,
        config_file_list=[
            "./config/data.yaml",
            f"./config/BGSMSR_{dataset}.yaml",
        ],
    )

    print("\n=== FINAL ===")
    print("valid :", result["best_valid_result"])
    print("test  :", result["test_result"])
