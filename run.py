"""GeoEval 全流程运行入口（评估环节使用统一评估语言）。

示例：
    export AIHUBMIX_API_KEY="your_api_key"
    python run.py --model deepseek-v4-pro --dataset GeoIMO
    python run.py --model deepseek-v4-pro --dataset GeoNF --ids 1 2 3
    python run.py --model deepseek-v4-pro --dataset GeoIMO --resume
    python run.py --model deepseek-v4-pro --dataset GeoIMO --dry-run
"""

import argparse
import sys
from pathlib import Path

from geoeval.config import CODE_DIR, DATASETS, LLMSettings, Settings
from geoeval.llm import LLMClient
from geoeval.pipeline import Pipeline

DATASET_RESULT_NAMES = {"GeoIMO": "GeoIMO150", "GeoNF": "GeoNF431"}


class _Tee:
    """把终端输出同步写入 run.log。"""

    def __init__(self, stream, log_path):
        self.stream = stream
        self.log = open(log_path, "a", encoding="utf-8")

    def write(self, data):
        self.stream.write(data)
        self.log.write(data)

    def flush(self):
        self.stream.flush()
        self.log.flush()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="GeoEval：自然语言 -> 几何示意图（统一评估语言评估 + 反馈优化）")
    p.add_argument("--model", "-models", required=True, help="模型名（同时作为结果目录名）")
    p.add_argument("--api-model", help="平台实际模型 ID，默认与 --model 相同")
    p.add_argument("--dataset", choices=sorted(DATASETS), default="GeoIMO")
    p.add_argument("--dataset-file", type=Path, help="自定义统一评估语言文件（覆盖 --dataset 的默认文件）")
    p.add_argument("--results-root", type=Path, default=CODE_DIR / "results")
    p.add_argument("--ids", type=int, nargs="+", help="只运行这些 ID；通过率分母仍为全体题目")
    p.add_argument("--resume", action="store_true", help="在已有结果目录上续跑，跳过已完成的题目")
    p.add_argument("--max-attempts", type=int, default=5, help="最多评估次数 T（含第 1 次），默认 5")
    p.add_argument("--autofl-batch-size", type=int, default=1)
    p.add_argument("--feedback-formal-language", choices=["unified", "adaptive"], default="unified",
                   help="反馈修复时提供给模型的形式语言，默认与评估一致（unified）")
    p.add_argument("--ri-tolerance", type=float, default=0.05)
    p.add_argument("--length-sensitivity", type=float, default=1.0)
    p.add_argument("--angle-sensitivity", type=float, default=1.0)
    p.add_argument("--angle-normalization-degree", type=float, default=5.0)
    p.add_argument("--no-json-validator", action="store_true", help="关闭 JSON 验证器（消融实验）")
    p.add_argument("--dry-run", action="store_true", help="只打印实验设置，不发起模型请求")
    args = p.parse_args(argv)
    if args.max_attempts < 1 or args.autofl_batch_size < 1:
        p.error("--max-attempts 和 --autofl-batch-size 必须为正整数")
    return args


def build_settings(args):
    dataset_file = (args.dataset_file or DATASETS[args.dataset]).resolve()
    dataset_name = Path(dataset_file).stem.replace("_unified_formal_language", "") if args.dataset_file \
        else DATASET_RESULT_NAMES[args.dataset]
    return Settings(
        llm=LLMSettings.from_env(args.model, args.api_model),
        dataset_file=dataset_file,
        dataset_name=dataset_name,
        results_root=args.results_root.resolve(),
        max_attempts=args.max_attempts,
        autofl_batch_size=args.autofl_batch_size,
        ri_tolerance=args.ri_tolerance,
        length_sensitivity_factor=args.length_sensitivity,
        angle_sensitivity_factor=args.angle_sensitivity,
        angle_error_normalization_degree=args.angle_normalization_degree,
        feedback_formal_language=args.feedback_formal_language,
        json_validator=not args.no_json_validator,
    )


def main(argv=None):
    args = parse_args(argv)
    settings = build_settings(args)

    if args.dry_run:
        import json
        print(json.dumps(settings.to_record(), ensure_ascii=False, indent=2))
        print(f"结果目录: {settings.run_dir}")
        print(f"API Key: {'已设置' if settings.llm.api_key else '未设置（请 export AIHUBMIX_API_KEY）'}")
        return 0
    if not settings.llm.api_key:
        print("缺少 API Key：请先 export AIHUBMIX_API_KEY=...", file=sys.stderr)
        return 2

    settings.run_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = _Tee(sys.stdout, settings.run_dir / "run.log")
    llm = LLMClient(settings.llm, settings.json_validator, settings.json_repair_attempts,
                    settings.json_validator_max_chars)
    Pipeline(settings, llm).run(ids=args.ids, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
