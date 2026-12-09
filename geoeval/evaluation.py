"""第 3 步：使用统一评估语言的敏感度评估。

与原主实验的区别：评估时传给评估 prompt 的 formal_language 不再是模型自己
生成的自适应形式语言，而是数据集中每道题固定的统一评估语言（所有模型共用同一份）。
评分仍由 LLM 根据坐标计算，代码端对返回结果做严格校验与二次判定。
"""

import json
import math
from pathlib import Path

from geoeval.config import FORMAL_LANGUAGE_MODULES
from geoeval.prompts import build_metric_prompt, metric_json_requirements

SCORE_MODULES = {"RI": "Relation", "LCI": "LengthConstrains", "ACI": "AngleConstrains"}


class MetricResponseError(ValueError):
    """评估响应结构不合规（条数不符、取值越界、缺少 error 等）。"""


def load_unified_dataset(path):
    """读取统一评估语言文件，返回按 ID 排序的记录列表。

    每条记录至少包含 ID、real_language、formal_language（四个模块均为列表）。
    其余元数据（annotation_status、unresolved_requirements 等）原样保留，但不参与评分。
    """
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    seen = set()
    for row in rows:
        item_id = int(row["ID"])
        if item_id in seen:
            raise ValueError(f"统一评估语言中存在重复 ID: {item_id}")
        seen.add(item_id)
        if not str(row.get("real_language", "")).strip():
            raise ValueError(f"ID {item_id}: 缺少 real_language")
        fl = row.get("formal_language")
        if not isinstance(fl, dict) or any(not isinstance(fl.get(m), list) for m in FORMAL_LANGUAGE_MODULES):
            raise ValueError(f"ID {item_id}: formal_language 必须包含四个列表模块")
    return sorted(rows, key=lambda r: int(r["ID"]))


def validate_scores(response, formal_language, params):
    """严格校验评估响应。空列表只在对应模块确实没有约束时才被接受。"""
    if not isinstance(response, dict):
        raise MetricResponseError("评估响应必须是 JSON 对象")
    for score, module in SCORE_MODULES.items():
        values = response.get(score)
        expected = len(formal_language[module])
        if not isinstance(values, list) or len(values) != expected:
            raise MetricResponseError(f"{score}: 应有 {expected} 个分数，实际为 {values!r}")
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise MetricResponseError(f"{score}: 非数值分数 {value!r}")
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise MetricResponseError(f"{score}: 分数超出 [0,1]: {value}")
    if not isinstance(response.get("error"), list):
        raise MetricResponseError("error 必须是列表")
    if not judge(response, params)["is_valid"] and not response["error"]:
        raise MetricResponseError("存在未满足的约束，但 error 为空")
    return response


def judge(response, params):
    """通过判定：所有 RI=1，且所有 LCI >= η_L、所有 ACI >= η_A。

    RI 先在代码端按容差二值化一次（防止模型返回小数）。
    返回各指标的平均值，用于记录与统计；空模块的平均值记为 1.0（该模块没有约束）。
    """
    threshold = 1.0 - params["RI_TOLERANCE"]
    ri = [1.0 if float(v) >= threshold else 0.0 for v in response.get("RI", [])]
    lci = [float(v) for v in response.get("LCI", [])]
    aci = [float(v) for v in response.get("ACI", [])]
    is_valid = (
        all(v == 1.0 for v in ri)
        and all(v >= params["LCI_THRESHOLD"] for v in lci)
        and all(v >= params["ACI_THRESHOLD"] for v in aci)
    )
    return {
        "is_valid": is_valid,
        "RI": _mean(ri),
        "LCI": _mean(lci),
        "ACI": _mean(aci),
        "RI_binarized": ri,
    }


def evaluate(llm, real_language, unified_formal_language, points_coords, params, request_attempts=2):
    """E(fl_unified, X_t) -> (判定结果, 原始响应)。

    响应结构不合规时先交给 JSON 验证器修复；仍不合规则重新请求评估，
    最多 request_attempts 次，全部失败时抛出 MetricResponseError。
    """
    prompt = build_metric_prompt(real_language, unified_formal_language, points_coords, params)
    last_error = None
    for _ in range(max(1, request_attempts)):
        response = llm.chat_json(prompt)
        try:
            validate_scores(response, unified_formal_language, params)
        except MetricResponseError as exc:
            last_error = exc
            try:
                response = llm.repair_json(response, str(exc), metric_json_requirements(unified_formal_language))
                validate_scores(response, unified_formal_language, params)
            except Exception as repair_exc:  # 修复失败：重新请求一次评估
                last_error = repair_exc
                continue
        return judge(response, params), response
    raise MetricResponseError(f"评估响应在 {request_attempts} 次请求后仍不合规: {last_error}")


def _mean(values):
    return sum(values) / len(values) if values else 1.0
