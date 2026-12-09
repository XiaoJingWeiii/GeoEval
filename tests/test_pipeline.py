"""离线测试：用假 LLM 跑通全流程，不发起任何网络请求。

运行：python -m unittest discover -s tests -v   （在 code/ 目录下）
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geoeval import evaluation, formalization  # noqa: E402
from geoeval.config import LLMSettings, Settings  # noqa: E402
from geoeval.pipeline import Pipeline  # noqa: E402
from geoeval.render import render_to_png  # noqa: E402

UNIFIED = [
    {"ID": 1, "real_language": "三角形ABC，P在三角形内部，∠PBA=∠PCA。",
     "formal_language": {"Shapes": ["Triangle(A,B,C)"], "Relation": ["Inside(P,A,B,C)"],
                         "LengthConstrains": [], "AngleConstrains": ["AngleEqual(Angle(P,B,A),Angle(P,C,A))"]}},
    {"ID": 2, "real_language": "线段AB，M为AB中点。",
     "formal_language": {"Shapes": ["Segment(A,B)"], "Relation": ["OnSegment(M,A,B)"],
                         "LengthConstrains": ["LengthEqual(Length(A,M),Length(M,B))"], "AngleConstrains": []}},
]
# 模型自己的自适应形式语言：故意漏掉角度条件，以验证评估不使用它。
ADAPTIVE_MARK = "AdaptiveOnly"
CODE = {"geo_code": ["import matplotlib.pyplot as plt", "fig, ax = plt.subplots()", "ax.plot([0, 1], [0, 0])"],
        "points_coords": {"A": [0.0, 0.0], "B": [1.0, 0.0]}}


class FakeLLM:
    def __init__(self, metric_responses):
        self.metric_responses = list(metric_responses)
        self.prompts = []

    def chat_json(self, prompt):
        self.prompts.append(prompt)
        if "几何形式语言转换助手" in prompt:
            ids = [int(x) for x in __import__("re").findall(r'"ID": (\d+)', prompt.split("本批次待处理题目列表")[1])]
            return {"items": [{"ID": i, "formal_language": {"Shapes": [f"{ADAPTIVE_MARK}(A,B)"], "Relation": [],
                                                           "LengthConstrains": [], "AngleConstrains": []},
                               "added_formal_language": [{"real": "仅自适应", "formal": f"{ADAPTIVE_MARK}(点,点)",
                                                          "module": "Shapes", "param_detail": "测试"}]}
                              for i in ids]}
        if "几何示意图代码生成助手" in prompt or "修复专家" in prompt:
            return json.loads(json.dumps(CODE))
        if "几何结构评价助手" in prompt:
            return self.metric_responses.pop(0)
        raise AssertionError("未知 prompt")

    def repair_json(self, candidate, error_message, expected_requirements=None, source_prompt=None):
        self.prompts.append("REPAIR:" + error_message)
        if isinstance(candidate, dict) and "RI" in candidate:
            return {"RI": [1], "LCI": [], "ACI": [1.0], "error": []}
        return candidate


def make_settings(tmp, dataset_file, max_attempts=3):
    return Settings(llm=LLMSettings("fake-model", "fake-model", "http://invalid", "k"),
                    dataset_file=Path(dataset_file), dataset_name="Toy", results_root=Path(tmp),
                    max_attempts=max_attempts)


def stub_renderer(code, path, timeout):
    return True, {}


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name) / "toy.json"
        self.data.write_text(json.dumps(UNIFIED, ensure_ascii=False), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_evaluation_uses_unified_language_and_feedback_loop(self):
        metrics = [
            {"RI": [1], "LCI": [], "ACI": [0.2], "error": ["AngleEqual 不成立"]},   # ID1 第1轮未通过
            {"RI": [1], "LCI": [], "ACI": [1.0], "error": []},                       # ID1 第2轮通过
            {"RI": [1], "LCI": [1.0], "ACI": [], "error": []},                       # ID2 第1轮通过
        ]
        llm = FakeLLM(metrics)
        s = make_settings(self.tmp.name, self.data)
        stats = Pipeline(s, llm, stub_renderer).run()

        metric_prompts = [p for p in llm.prompts if "几何结构评价助手" in p]
        self.assertEqual(len(metric_prompts), 3)
        for p in metric_prompts:
            self.assertNotIn(ADAPTIVE_MARK, p)                     # 评估不用自适应形式语言
        self.assertIn("AngleEqual(Angle(P,B,A),Angle(P,C,A))", metric_prompts[0])   # 而用统一评估语言
        code_prompt = next(p for p in llm.prompts if "几何示意图代码生成助手" in p)
        self.assertIn(ADAPTIVE_MARK, code_prompt)                   # 代码生成用自适应形式语言
        repair_prompt = next(p for p in llm.prompts if "修复专家" in p)
        self.assertIn("AngleEqual 不成立", repair_prompt)            # 反馈带上违反的约束
        self.assertIn("Angle(P,C,A)", repair_prompt)                # 默认反馈用统一评估语言

        self.assertEqual(stats["passed_count"], 2)
        self.assertEqual(stats["attempts"]["attempt_1"]["passed_count"], 1)
        self.assertEqual(stats["attempts"]["attempt_2"]["passed_count"], 1)
        files = s.file_dir
        for name in ("autofl.json", "base_fl.json", "code.json", "update_code.json", "metrics.json",
                     "pass_rate.json", "statistic.json", "evaluation_formal_language.json", "experiment_config.json"):
            self.assertTrue((files / name).exists(), name)
        base = json.loads((files / "base_fl.json").read_text(encoding="utf-8"))
        self.assertEqual(base["new_total_definitions"]["Shapes"], 1)  # 相同定义只入库一次
        self.assertNotIn("api_key", (files / "experiment_config.json").read_text(encoding="utf-8"))

    def test_malformed_metric_is_repaired_and_empty_scores_rejected(self):
        fl = UNIFIED[0]["formal_language"]
        params = make_settings(self.tmp.name, self.data).evaluation_parameters()
        with self.assertRaises(evaluation.MetricResponseError):
            evaluation.validate_scores({"RI": [], "LCI": [], "ACI": [], "error": []}, fl, params)
        llm = FakeLLM([{"RI": [], "LCI": [], "ACI": [], "error": []}])
        verdict, raw = evaluation.evaluate(llm, "t", fl, {}, params)
        self.assertTrue(verdict["is_valid"])
        self.assertTrue(any(p.startswith("REPAIR:") for p in llm.prompts))

    def test_judge_thresholds(self):
        params = make_settings(self.tmp.name, self.data).evaluation_parameters()
        self.assertTrue(evaluation.judge({"RI": [0.96], "LCI": [0.95], "ACI": []}, params)["is_valid"])
        self.assertFalse(evaluation.judge({"RI": [0.94], "LCI": [1.0], "ACI": []}, params)["is_valid"])
        self.assertFalse(evaluation.judge({"RI": [1], "LCI": [0.949], "ACI": []}, params)["is_valid"])

    def test_resume_skips_completed_items(self):
        s = make_settings(self.tmp.name, self.data)
        Pipeline(s, FakeLLM([{"RI": [1], "LCI": [], "ACI": [1.0], "error": []}]), stub_renderer).run(ids=[1])
        with self.assertRaises(FileExistsError):
            Pipeline(s, FakeLLM([]), stub_renderer).run()
        llm = FakeLLM([{"RI": [1], "LCI": [1.0], "ACI": [], "error": []}])
        stats = Pipeline(s, llm, stub_renderer).run(resume=True)
        self.assertEqual(stats["passed_count"], 2)
        self.assertEqual(sum("几何结构评价助手" in p for p in llm.prompts), 1)   # 只评估了 ID2

    def test_library_dedup(self):
        lib = formalization.empty_library()
        item = {"real": "r", "formal": "F(x)", "module": "Relation", "param_detail": ""}
        self.assertEqual(formalization.update_library(lib, [item, item, {"module": "Bad", "formal": "G"}]), 1)

    def test_render_real_png(self):
        out = Path(self.tmp.name) / "d" / "1.png"
        ok, status = render_to_png("\n".join(CODE["geo_code"]), out, timeout=60)
        self.assertTrue(ok, status)
        self.assertGreater(out.stat().st_size, 0)
        ok, _ = render_to_png("raise ValueError('boom')", Path(self.tmp.name) / "2.png", timeout=60)
        self.assertFalse(ok)


class DatasetTest(unittest.TestCase):
    def test_bundled_unified_datasets_load(self):
        from geoeval.config import DATASETS
        sizes = {name: len(evaluation.load_unified_dataset(path)) for name, path in DATASETS.items()}
        self.assertEqual(sizes, {"GeoIMO": 150, "GeoNF": 431})

    def test_datasets_use_canonical_forms(self):
        """两个数据集写法统一：无已废弃写法；具名对象都已 Define；同一点不再用两条 OnLine 表示交点。"""
        import re
        from collections import Counter
        from geoeval.config import DATASETS
        deprecated = re.compile(r"^(Point|CircleObject|OnBisector)\(|Mul\(1,|Div\(-?\d+,1\)|"
                                r"^AngleEqual\(Angle\([^)]*\),90\)$")
        token = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_(])")
        for path in DATASETS.values():
            for row in evaluation.load_unified_dataset(path):
                fl = row["formal_language"]
                self.assertNotIn("entity_definitions", row)
                defined = {re.match(r"Define\(([^,]+),", e).group(1) for e in fl["Shapes"] if e.startswith("Define(")}
                online = Counter(re.match(r"OnLine\(([^,]+),", e).group(1)
                                 for e in fl["Relation"] if e.startswith("OnLine("))
                self.assertFalse([p for p, n in online.items() if n > 1], row["ID"])
                for exprs in fl.values():
                    self.assertEqual(len(exprs), len(set(exprs)), row["ID"])
                    for e in exprs:
                        self.assertFalse(deprecated.search(e), e)
                        self.assertNotIn(" ", e)
                        for t in token.findall(e):   # 非点名、非数值的对象必须已 Define
                            if not re.fullmatch(r"[A-Z][A-Za-z0-9_']*", t):
                                self.assertIn(t, defined, f"ID {row['ID']}: {e}")

    def test_conversion_rules_cover_every_function(self):
        """data/conversion_rules.json 必须覆盖数据中出现的每个函数，且顶层谓词所在模块一致。"""
        import re
        from geoeval.config import DATA_DIR, DATASETS, FORMAL_LANGUAGE_MODULES
        rules = json.loads((DATA_DIR / "conversion_rules.json").read_text(encoding="utf-8"))
        name = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\(")

        covered, rule_module = set(), {}       # 规则中出现的全部函数；顶层谓词 -> 模块
        for section in FORMAL_LANGUAGE_MODULES:
            for entry in rules[section]:
                value = entry["评估语言"]
                groups = value.items() if isinstance(value, dict) else \
                    [(section, value if isinstance(value, list) else [value])]
                for module, exprs in groups:
                    for expr in exprs:
                        covered |= set(name.findall(expr))
                        rule_module.setdefault(name.match(expr).group(1), module)

        for path in DATASETS.values():
            for row in evaluation.load_unified_dataset(path):
                for module, exprs in row["formal_language"].items():
                    for expr in exprs:
                        self.assertTrue(set(name.findall(expr)) <= covered, expr)
                        self.assertEqual(rule_module.get(name.match(expr).group(1)), module, expr)


if __name__ == "__main__":
    unittest.main()
