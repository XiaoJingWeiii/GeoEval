"""通过率与指标统计。分母为数据集总题数，未完成的题目计为未通过。"""

from geoeval.config import FORMAL_LANGUAGE_MODULES

METRICS = ("RI", "LCI", "ACI")
_CHINESE = {1: "一", 2: "二", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七", 8: "八", 9: "九", 10: "十"}


def first_passed_attempt(history_item, max_attempts):
    for attempt in range(1, max_attempts + 1):
        if history_item.get("history", {}).get(f"attempt_{attempt}", {}).get("is_valid") is True:
            return attempt
    return None


def build_pass_rate(update_code, max_attempts, total_count):
    validated = len(update_code)
    total = max(int(total_count), validated)
    passed_at = [first_passed_attempt(item, max_attempts) for item in update_code]
    passed = sum(p is not None for p in passed_at)

    attempts = {}
    for t in range(1, max_attempts + 1):
        exact = sum(p == t for p in passed_at)
        cumulative = sum(p is not None and p <= t for p in passed_at)
        attempts[f"attempt_{t}"] = {
            "label": f"{_CHINESE.get(t, t)}次通过",
            "passed_count": exact,
            "pass_rate_percent": _percent(exact, total),
            "cumulative_passed_count": cumulative,
            "cumulative_pass_rate_percent": _percent(cumulative, total),
        }
    multi = sum(p is not None and p > 1 for p in passed_at)
    attempts["attempt_>1"] = {"label": "多次通过", "passed_count": multi, "pass_rate_percent": _percent(multi, total)}

    return {
        "total_count": total,
        "validated_count": validated,
        "passed_count": passed,
        "failed_after_max_attempts_count": validated - passed,
        "unvalidated_count": total - validated,
        "overall_pass_rate_percent": _percent(passed, total),
        "max_attempts": max_attempts,
        "attempts": attempts,
    }


def build_statistics(update_code, autofl_results, metric_rows, max_attempts, total_count):
    added = {module: 0 for module in FORMAL_LANGUAGE_MODULES}
    for item in autofl_results:
        for definition in item.get("added_formal_language", []):
            if isinstance(definition, dict) and definition.get("module") in added:
                added[definition["module"]] += 1

    averages = {}
    for metric in METRICS:
        values = [row[metric] for row in metric_rows if isinstance(row.get(metric), (int, float))]
        averages[metric] = round(sum(values) / len(values), 6) if values else None

    return {
        "evaluation_language": "unified",
        "pass_rate": build_pass_rate(update_code, max_attempts, total_count),
        "metrics": {"count": len(metric_rows), "average": averages},
        "added_formal_language": {**added, "total": sum(added.values())},
    }


def format_pass_rate(stats):
    lines = [
        "=" * 80,
        f"[通过率汇总] 总题数={stats['total_count']} 进入评估={stats['validated_count']} "
        f"通过={stats['passed_count']} 总通过率={stats['overall_pass_rate_percent']:.2f}%",
    ]
    for info in stats["attempts"].values():
        line = f"{info['label']}: {info['passed_count']}/{stats['total_count']} = {info['pass_rate_percent']:.2f}%"
        if "cumulative_passed_count" in info:
            line += (f" ｜累计 {info['cumulative_passed_count']}/{stats['total_count']}"
                     f" = {info['cumulative_pass_rate_percent']:.2f}%")
        lines.append(line)
    lines.append("=" * 80)
    return "\n".join(lines)


def _percent(count, total):
    return round(count / total * 100, 2) if total else 0.0
