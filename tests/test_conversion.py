"""自然语言 -> 统一评估语言转换的离线测试（假 LLM，不联网）。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geoeval.config import DATA_DIR, DATASETS  # noqa: E402
from geoeval.evaluation import load_unified_dataset  # noqa: E402

sys.path.insert(0, str(DATA_DIR))
import convert  # noqa: E402  data/convert.py，独立于主实验代码
from convert import Rules, convert_problem, validate  # noqa: E402

GOOD = {"formal_language": {
    "Shapes": ["Triangle(A,B,C)", "Define(circle_O,CenterCircle(O,Length(O,A)))"],
    "Relation": ["OnCircle(B,circle_O)", "EqualPoint(D,Midpoint(B,C))"],
    "LengthConstrains": ["LengthEqual(Length(A,B),Length(A,C))"],
    "AngleConstrains": ["AngleEqual(Angle(B,A,C), 48)"]},
    "unresolved_requirements": []}
BAD = {"formal_language": {
    "Shapes": ["Triangle(A,B,C)", "CircleObject(circle_O)"],
    "Relation": ["OnCircle(B,circle_O)", "Perpendicular(Line(A,B),Line(A,C))", "Midpoint(B,C)"],
    "LengthConstrains": ["LengthEqual(Length(A,B),Length(A,C)"],
    "AngleConstrains": []}}


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def chat_json(self, prompt):
        self.prompts.append(prompt)
        return json.loads(json.dumps(self.responses.pop(0)))


class ConversionTest(unittest.TestCase):
    def setUp(self):
        self.rules = Rules()

    def test_rules_accept_bundled_datasets(self):
        """规则校验器对现有两个数据集不报任何错误，说明规则与数据一致。"""
        for path in DATASETS.values():
            for row in load_unified_dataset(path):
                _, errors = validate(row["formal_language"], self.rules)
                self.assertEqual(errors, [], f"{path.name} ID {row['ID']}")

    def test_validate_reports_rule_violations(self):
        cleaned, errors = validate(BAD["formal_language"], self.rules)
        text = "\n".join(errors)
        self.assertIn("CircleObject", text)                 # 规则中没有的函数
        self.assertIn("未用 Define 声明的对象 ['circle_O']", text)
        self.assertIn("应放在 AngleConstrains", text)          # 模块放错
        self.assertIn("只能作为参数", text)                   # 表达式不能单独成为约束
        self.assertIn("括号不配对", text)
        _, ok = validate(GOOD["formal_language"], self.rules)
        self.assertEqual(ok, [])
        cleaned, _ = validate(GOOD["formal_language"], self.rules)
        self.assertEqual(cleaned["AngleConstrains"], ["AngleEqual(Angle(B,A,C),48)"])   # 去掉空格

    def test_fix_round_sends_errors_back(self):
        llm = FakeLLM([BAD, GOOD])
        result, errors, rounds = convert_problem(llm, self.rules, "三角形ABC中AB=AC，∠BAC=48°", max_fix_rounds=2)
        self.assertEqual((errors, rounds), ([], 2))
        self.assertIn("Define(名称,定义)", llm.prompts[0])        # 规则写进了 prompt
        self.assertIn("括号不配对", llm.prompts[1])               # 修正 prompt 带上校验错误
        self.assertEqual(result["formal_language"]["Relation"], GOOD["formal_language"]["Relation"])

    def test_gives_up_after_max_rounds(self):
        _, errors, rounds = convert_problem(FakeLLM([BAD, BAD]), self.rules, "t", max_fix_rounds=1)
        self.assertTrue(errors)
        self.assertEqual(rounds, 2)

    def test_cli_end_to_end_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "in.json", Path(tmp) / "Toy_unified_formal_language.json"
            src.write_text(json.dumps([{"ID": 1, "real_language": "题1", "type": "demo"},
                                       {"ID": 2, "real_language": "题2"}], ensure_ascii=False), encoding="utf-8")
            fake = FakeLLM([GOOD, BAD, BAD, BAD])
            args = ["--model", "m", "--input", str(src), "--output", str(out)]
            self.assertEqual(convert.main(args + ["--workers", "1"], llm=fake), 1)   # ID 2 失败
            rows = load_unified_dataset(out)                                       # 输出可直接被评估流程读取
            self.assertEqual([r["ID"] for r in rows], [1])
            self.assertEqual(rows[0]["type"], "demo")                              # 其余字段原样保留
            self.assertTrue(out.with_name(out.stem + ".errors.json").exists())

            self.assertEqual(convert.main(args, llm=fake), 2)                      # 不加 --resume 不覆盖
            fake.responses = [GOOD]
            self.assertEqual(convert.main(args + ["--resume"], llm=fake), 0)
            self.assertEqual([r["ID"] for r in load_unified_dataset(out)], [1, 2])
            self.assertFalse(out.with_name(out.stem + ".errors.json").exists())


if __name__ == "__main__":
    unittest.main()
