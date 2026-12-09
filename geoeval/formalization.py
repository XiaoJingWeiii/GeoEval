"""第 1 步：自适应约束形式化。

自然语言 -> 自适应形式语言 fl = (Shapes, Relation, LengthConstrains, AngleConstrains)，
同时把模型新增的定义并入形式语言库 B_i（B_{i+1} = B_i ∪ {b_new}）。
自适应形式语言只用于第 2 步生成绘图代码；评估改用统一评估语言（见 evaluation.py）。
"""

import copy

from geoeval.config import FORMAL_LANGUAGE_MODULES
from geoeval.prompts import autoformalization_json_requirements, build_autoformalization_prompt


def empty_library():
    return {module: [] for module in FORMAL_LANGUAGE_MODULES}


def formalize_batch(llm, batch_items, library):
    """对一个 batch 做形式化，返回 {str(ID): {"formal_language", "added_formal_language"}}。"""
    prompt = build_autoformalization_prompt(batch_items, library)
    result = llm.chat_json(prompt)
    try:
        return _normalize_batch(result, batch_items)
    except (ValueError, TypeError, AttributeError) as exc:
        # JSON 验证器的结构修复：合法 JSON 但结构不符合 items/formal_language 要求。
        repaired = llm.repair_json(
            result,
            f"自动形式化 JSON 结构校验失败: {exc}",
            autoformalization_json_requirements([item["ID"] for item in batch_items]),
        )
        return _normalize_batch(repaired, batch_items)


def update_library(library, added_formal_language):
    """把新增定义按 module 合并进库，按 formal 字段去重。返回新增条数。"""
    added = 0
    for item in added_formal_language or []:
        if not isinstance(item, dict):
            continue
        module = str(item.get("module", "")).strip()
        formal = item.get("formal")
        if module not in library or not formal:
            continue
        if formal in {definition.get("formal") for definition in library[module]}:
            continue
        library[module].append({
            "real": item.get("real", ""),
            "formal": formal,
            "param_detail": item.get("param_detail", ""),
        })
        added += 1
    return added


def library_snapshot(library):
    return {
        "base_formal_language": copy.deepcopy(library),
        "new_total_definitions": {
            **{module: len(library[module]) for module in FORMAL_LANGUAGE_MODULES},
            "total": sum(len(library[module]) for module in FORMAL_LANGUAGE_MODULES),
        },
    }


def _normalize_batch(result, batch_items):
    if isinstance(result, dict):
        items = result.get("items") or result.get("results") or result.get("formalization_results")
    elif isinstance(result, list):
        items = result
    else:
        items = None
    if not isinstance(items, list):
        raise ValueError("批量自动形式化返回结果缺少 items 列表。")

    by_id = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"items 中存在非对象元素: {item!r}")
        item_id = item.get("ID", item.get("id"))
        if item_id is None:
            raise ValueError(f"返回了缺少 ID 的 item: {item}")
        by_id[str(item_id)] = _normalize_item(item)

    missing = [item["ID"] for item in batch_items if str(item["ID"]) not in by_id]
    if missing:
        raise ValueError(f"返回结果缺少这些 ID: {missing}")
    return by_id


def _normalize_item(item):
    formal_language = item.get("formal_language")
    if not isinstance(formal_language, dict):
        raise ValueError(f"缺少 formal_language: {item}")
    normalized = {}
    for module in FORMAL_LANGUAGE_MODULES:
        value = formal_language.get(module, [])
        normalized[module] = value if isinstance(value, list) else [value]

    added = item.get("added_formal_language") or []
    if not isinstance(added, list):
        raise ValueError(f"added_formal_language 必须是列表: {added}")
    return {"formal_language": normalized, "added_formal_language": added}
