"""实验配置。

所有参数集中在 Settings 中，由 run.py 根据命令行和环境变量构造，
再显式传给各个模块，不依赖导入时读取的全局变量。
"""

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = CODE_DIR / "data"

FORMAL_LANGUAGE_MODULES = ("Shapes", "Relation", "LengthConstrains", "AngleConstrains")

# 数据集名称 -> 统一评估语言文件。该文件同时提供题目文本 real_language
# 和统一定义的评估形式语言 formal_language。
DATASETS = {
    "GeoIMO": DATA_DIR / "GeoIMO150_unified_formal_language.json",
    "GeoNF": DATA_DIR / "GeoNF431_unified_formal_language.json",
}

DEFAULT_BASE_URL = "https://aihubmix.com/v1"


def _default_request_budget(model):
    """沿用主实验各模型组的超时/重试预算：(timeout 秒, 重试次数, 重试间隔秒)。"""
    if model.startswith("qwen"):
        return 360, 8, 8.0
    if model.startswith("doubao"):
        return 360, 5, 5.0
    return 180, 3, 3.0


@dataclass
class LLMSettings:
    model: str                      # 实验中的模型名，也用作结果目录名
    api_model: str                  # 平台实际请求的模型 ID
    base_url: str
    api_key: str = field(repr=False)
    timeout: int = 180
    retries: int = 3
    retry_interval: float = 3.0
    temperature: float = 0.3
    top_p: float = 0.9

    @classmethod
    def from_env(cls, model, api_model=None):
        timeout, retries, interval = _default_request_budget(model)
        return cls(
            model=model,
            api_model=api_model or model,
            base_url=os.getenv("GEOEVAL_BASE_URL", DEFAULT_BASE_URL),
            api_key=os.getenv("AIHUBMIX_API_KEY", "").strip(),
            timeout=int(os.getenv("GEOEVAL_TIMEOUT", timeout)),
            retries=int(os.getenv("GEOEVAL_RETRIES", retries)),
            retry_interval=float(os.getenv("GEOEVAL_RETRY_INTERVAL", interval)),
        )


@dataclass
class Settings:
    llm: LLMSettings
    dataset_file: Path
    dataset_name: str
    results_root: Path

    # 反馈优化：最多评估 MAX_ATTEMPTS 次（即最多修复 MAX_ATTEMPTS-1 次），通过即停止。
    max_attempts: int = 5

    # 自动形式化阶段每批共同处理的题目数；1 表示逐题形式化。
    autofl_batch_size: int = 1

    # 评估参数（论文 Implementation Details）。
    # RI：关系满足度 >= 1 - ri_tolerance 记 1，否则记 0。
    # LCI/ACI：score = clip(1 - λ * e)，λ 越大惩罚越重。
    # angle_error_normalization_degree 即 Δ_A：角度误差除以该值得到归一化误差。
    #   取 5.0 时，误差 0.25° 对应 ACI=0.95，误差 5° 对应 ACI=0。
    ri_tolerance: float = 0.05
    length_sensitivity_factor: float = 1.0
    angle_sensitivity_factor: float = 1.0
    angle_error_normalization_degree: float = 5.0
    # 通过阈值 η_L、η_A：每条 LCI、ACI 都必须 >= 该值。
    lci_threshold: float = 0.95
    aci_threshold: float = 0.95

    # 反馈修复时给 LLM 的形式语言："unified"（与评估一致）或 "adaptive"（模型自己生成的）。
    feedback_formal_language: str = "unified"

    # JSON 验证器：模型输出不是合法 JSON 或结构不合规时，让同一模型修复。
    json_validator: bool = True
    json_repair_attempts: int = 1
    json_validator_max_chars: int = 120000

    # 评估响应结构不合规（条数与统一评估语言不一致等）时，重新请求评估的次数上限。
    metric_request_attempts: int = 2

    # 单张图的渲染超时（秒）。
    render_timeout: int = 60

    @property
    def run_dir(self):
        return self.results_root / f"{self.llm.model}-{self.dataset_name}"

    @property
    def file_dir(self):
        return self.run_dir / "file"

    @property
    def diagram_dir(self):
        return self.run_dir / "diagrams"

    def evaluation_parameters(self):
        return {
            "RI_TOLERANCE": self.ri_tolerance,
            "LENGTH_SENSITIVITY_FACTOR": self.length_sensitivity_factor,
            "ANGLE_SENSITIVITY_FACTOR": self.angle_sensitivity_factor,
            "ANGLE_ERROR_NORMALIZATION_DEGREE": self.angle_error_normalization_degree,
            "LCI_THRESHOLD": self.lci_threshold,
            "ACI_THRESHOLD": self.aci_threshold,
        }

    def to_record(self):
        """写入 experiment_config.json 的可公开配置（不含 API Key）。"""
        record = asdict(self)
        record["llm"].pop("api_key", None)
        record["dataset_file"] = str(self.dataset_file)
        record["results_root"] = str(self.results_root)
        return record
