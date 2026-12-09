"""第 2 步（初始代码生成）和第 4 步（反馈修复）的 LLM 调用。

输出 C_t = {geo_code: matplotlib 代码, points_coords: {点名: [x, y]}}。
"""

import math

from geoeval.prompts import CODE_JSON_REQUIREMENTS, build_geo_code_prompt, build_update_geo_code_prompt


def generate_code(llm, real_language, adaptive_formal_language):
    """C_1 = M(nl, fl_adaptive)。"""
    prompt = build_geo_code_prompt(real_language, adaptive_formal_language)
    return _request_code(llm, prompt)


def repair_code(llm, real_language, formal_language, geo_code, error_constraints):
    """C_{t+1} = U(nl, fl, C_t, Γ_t)。"""
    prompt = build_update_geo_code_prompt(real_language, formal_language, geo_code, error_constraints)
    return _request_code(llm, prompt)


def validate_code(response):
    """检查代码响应结构，返回规范化后的 {geo_code: str, points_coords: dict}。"""
    if not isinstance(response, dict):
        raise ValueError("代码响应必须是 JSON 对象")
    code = response.get("geo_code")
    if isinstance(code, list) and all(isinstance(line, str) for line in code):
        code = "\n".join(code)
    if not isinstance(code, str) or not code.strip():
        raise ValueError("缺少 geo_code")
    compile(code, "<generated-geo-code>", "exec")

    points = response.get("points_coords")
    if not isinstance(points, dict) or not points:
        raise ValueError("缺少 points_coords")
    normalized = {}
    for name, coords in points.items():
        if not isinstance(coords, (list, tuple)) or len(coords) != 2:
            raise ValueError(f"点 {name} 的坐标格式不正确: {coords!r}")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in coords):
            raise ValueError(f"点 {name} 的坐标不是有限数值: {coords!r}")
        normalized[str(name)] = [float(coords[0]), float(coords[1])]
    return {"geo_code": code, "points_coords": normalized}


def _request_code(llm, prompt):
    response = llm.chat_json(prompt)
    try:
        return validate_code(response)
    except (ValueError, TypeError, SyntaxError) as exc:
        repaired = llm.repair_json(response, f"绘图代码响应校验失败: {exc}", CODE_JSON_REQUIREMENTS, prompt)
        return validate_code(repaired)
