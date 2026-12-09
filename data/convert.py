"""自然语言 -> 统一评估语言的批量转换脚本（独立脚本，只依赖 Python 标准库）。

依据同目录下的 conversion_rules.json：
  1. 把整份规则和题目写进 prompt，让 LLM 输出四个模块的评估语言；
  2. 按规则做确定性校验（函数词表、所属模块、Define 声明、括号）；
  3. 不通过时把错误清单发回 LLM 修正，最多 --max-fix-rounds 轮。

输入：JSON 列表，每条至少包含 ID 和 real_language，其余字段原样保留。
输出：与本目录 *_unified_formal_language.json 相同格式的数据集。

示例（在 data/ 目录下）：
    export AIHUBMIX_API_KEY="your_api_key"
    python convert.py --model deepseek-v4-pro --input my_problems.json --output MySet_unified_formal_language.json
    python convert.py --model deepseek-v4-pro --input my_problems.json --output MySet_unified_formal_language.json --resume
可用 GEOEVAL_BASE_URL 指定其他 OpenAI 兼容接口（默认 https://aihubmix.com/v1）。
"""

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib import error, request

HERE = Path(__file__).resolve().parent
RULES_FILE = HERE / "conversion_rules.json"
MODULES = ("Shapes", "Relation", "LengthConstrains", "AngleConstrains")
NAME = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\(")
TOKEN = re.compile(r"(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_']*)(?![A-Za-z0-9_'(])")
POINT = re.compile(r"[A-Z][A-Za-z0-9_']*$")


# ============================================================================ 规则与校验
class Rules:
    """读出规则文本、函数词表，以及每个约束谓词所属的模块。"""

    def __init__(self, path=RULES_FILE):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text(encoding="utf-8"))
        self.text = json.dumps(self.data, ensure_ascii=False, indent=1)
        self.functions, self.module_of = set(), {}
        for section in MODULES:
            for entry in self.data[section]:
                value = entry["评估语言"]
                groups = value.items() if isinstance(value, dict) else \
                    [(section, value if isinstance(value, list) else [value])]
                for module, exprs in groups:
                    for expr in exprs:
                        self.functions.update(NAME.findall(expr))
                        self.module_of.setdefault(NAME.match(expr).group(1), module)


def validate(formal_language, rules):
    """返回 (去空格、去重后的 formal_language, 错误列表)。错误为空表示合规。"""
    if not isinstance(formal_language, dict):
        return None, ["formal_language 必须是 JSON 对象"]
    errors = []
    extra = set(formal_language) - set(MODULES)
    if extra:
        errors.append(f"formal_language 只能包含四个模块，多出: {sorted(extra)}")

    cleaned = {}
    for module in MODULES:
        exprs = formal_language.get(module, [])
        if not isinstance(exprs, list) or not all(isinstance(e, str) for e in exprs):
            errors.append(f"{module} 必须是字符串列表")
            exprs = [str(e) for e in exprs] if isinstance(exprs, list) else []
        out = []
        for expr in (re.sub(r"\s+", "", e) for e in exprs):
            if expr and expr not in out:
                out.append(expr)
        cleaned[module] = out

    defined = {m.group(1) for e in cleaned["Shapes"] for m in [re.match(r"Define\(([^,()]+),", e)] if m}
    for module, exprs in cleaned.items():
        for expr in exprs:
            if not _balanced(expr):
                errors.append(f"{module}: {expr} 括号不配对")
                continue
            head = NAME.match(expr)
            if not head or not expr.endswith(")"):
                errors.append(f"{module}: {expr} 不是函数式表达式")
                continue
            unknown = sorted(set(NAME.findall(expr)) - rules.functions)
            if unknown:
                errors.append(f"{module}: {expr} 使用了规则中没有的函数 {unknown}")
            expected = rules.module_of.get(head.group(1))
            if expected is None:
                errors.append(f"{module}: {expr} 的最外层函数 {head.group(1)} 只能作为参数，不能单独成为一条约束")
            elif expected != module:
                errors.append(f"{module}: {expr} 应放在 {expected} 模块")
            undefined = sorted({t for t in TOKEN.findall(expr) if not POINT.match(t)} - defined)
            if undefined:
                errors.append(f"{module}: {expr} 引用了未用 Define 声明的对象 {undefined}")
    return cleaned, errors


def _balanced(expr):
    depth = 0
    for ch in expr:
        depth += ch == "("
        depth -= ch == ")"
        if depth < 0:
            return False
    return depth == 0


# ============================================================================ prompt
OUTPUT_FORMAT = """{
  "formal_language": {
    "Shapes": [],
    "Relation": [],
    "LengthConstrains": [],
    "AngleConstrains": []
  },
  "unresolved_requirements": []
}"""


def build_conversion_prompt(rules, real_language):
    return f"""
你是几何评估语言标注助手。请严格按照【转化规则】把【题目】转换为统一评估语言。

【转化规则】
{rules.text}

【题目】
{real_language}

【要求】
1. 严格遵守规则中的“说明”：只转化已知条件和作图步骤；每种条件只用规则给出的唯一写法；不写冗余约束。
2. 只能使用规则示例中出现过的函数名；每条约束放在规则示例所在的模块中。
3. 点名使用题目中的大写名称，带撇的点写成 A_prime；圆、直线和题目未命名的辅助点先在 Shapes 中用 Define(名称,定义) 声明。
4. 题目中无法用这些函数表达的已知条件（如含任意 n、集合、量词），不要写进 formal_language，
   而是用一句中文写进 unresolved_requirements。
5. 只返回一个合法 JSON 对象，不要 Markdown，不要解释：
{OUTPUT_FORMAT}
"""


def build_fix_prompt(rules, real_language, previous, errors):
    return f"""
你上一次的评估语言转换没有通过规则校验。请只修正下列问题，其余正确的约束保持不变。

【转化规则】
{rules.text}

【题目】
{real_language}

【上一次输出】
{json.dumps(previous, ensure_ascii=False, indent=1)}

【校验错误】
{json.dumps(errors, ensure_ascii=False, indent=1)}

只返回修正后的完整 JSON 对象，格式：
{OUTPUT_FORMAT}
"""


# ============================================================================ LLM 客户端（OpenAI 兼容接口）
class LLMClient:
    RETRYABLE = {408, 409, 429, 500, 502, 503, 504}

    def __init__(self, model, api_key, base_url, timeout=180, retries=3, retry_interval=3.0):
        self.model, self.api_key, self.base_url = model, api_key, base_url.rstrip("/")
        self.timeout, self.retries, self.retry_interval = timeout, retries, retry_interval

    def chat_json(self, prompt):
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                   "temperature": 0, "response_format": {"type": "json_object"}}
        while True:
            try:
                content = self._post(payload)["choices"][0]["message"]["content"]
                return parse_json(content)
            except _HTTPError as exc:      # 部分模型不支持 response_format / temperature，去掉后重试
                body = exc.body.lower()
                if "response_format" in payload and ("response_format" in body or "json_object" in body):
                    payload.pop("response_format")
                elif "temperature" in payload and ("temperature" in body or "not support" in body
                                                   or "unsupported parameter" in body):
                    payload.pop("temperature")
                else:
                    raise

    def _post(self, payload):
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        for attempt in range(1, self.retries + 1):
            req = request.Request(f"{self.base_url}/chat/completions", data=data, headers=headers, method="POST")
            try:
                with request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="ignore")
                if exc.code in self.RETRYABLE and attempt < self.retries:
                    time.sleep(self.retry_interval * attempt)
                    continue
                raise _HTTPError(exc.code, body) from exc
            except OSError:
                if attempt < self.retries:
                    time.sleep(self.retry_interval * attempt)
                    continue
                raise


class _HTTPError(RuntimeError):
    def __init__(self, code, body):
        super().__init__(f"HTTP {code}: {body[:300]}")
        self.body = body


def parse_json(content):
    """解析模型输出：去掉 ```json 包裹；整体解析失败时取第一个 {...} 片段。"""
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))


# ============================================================================ 转换
def convert_problem(llm, rules, real_language, max_fix_rounds=2):
    """返回 (结果, 错误列表, 轮数)。错误列表为空表示转换结果合规。"""
    try:
        response = llm.chat_json(build_conversion_prompt(rules, real_language))
    except json.JSONDecodeError as exc:
        response = {"formal_language": None, "_parse_error": str(exc)}
    rounds = 1
    while True:
        if not isinstance(response, dict):
            response = {"formal_language": None}
        formal_language, errors = validate(response.get("formal_language"), rules)
        unresolved = response.get("unresolved_requirements") or []
        if not isinstance(unresolved, list):
            errors.append("unresolved_requirements 必须是列表")
            unresolved = [unresolved]
        result = {"formal_language": formal_language, "unresolved_requirements": [str(x) for x in unresolved]}
        if not errors or rounds > max_fix_rounds:
            return result, errors, rounds
        try:
            response = llm.chat_json(build_fix_prompt(rules, real_language, response, errors))
        except json.JSONDecodeError as exc:
            response = {"formal_language": None, "_parse_error": str(exc)}
        rounds += 1


def read_input(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("输入文件必须是 JSON 列表")
    seen = set()
    for row in rows:
        if "ID" not in row or not str(row.get("real_language", "")).strip():
            raise ValueError(f"每条数据必须包含 ID 和非空 real_language: {str(row)[:200]}")
        if str(row["ID"]) in seen:
            raise ValueError(f"重复 ID: {row['ID']}")
        seen.add(str(row["ID"]))
    return rows


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="依据 conversion_rules.json 把自然语言几何题转换为统一评估语言")
    p.add_argument("--model", required=True, help="用于转换的模型 ID")
    p.add_argument("--input", type=Path, required=True, help="输入 JSON（ID + real_language）")
    p.add_argument("--output", type=Path, required=True, help="输出的统一评估语言数据集")
    p.add_argument("--rules", type=Path, default=RULES_FILE, help="转化规则，默认同目录 conversion_rules.json")
    p.add_argument("--ids", nargs="+", help="只转换这些 ID")
    p.add_argument("--resume", action="store_true", help="保留已成功的题，只处理未完成或失败的题")
    p.add_argument("--max-fix-rounds", type=int, default=2, help="校验不通过时让模型修正的最多轮数")
    p.add_argument("--workers", type=int, default=4, help="并发请求数")
    p.add_argument("--dry-run", action="store_true", help="只检查输入和规则，不请求模型")
    return p.parse_args(argv)


def main(argv=None, llm=None):
    args = parse_args(argv)
    all_rows = read_input(args.input)
    order = {str(r["ID"]): i for i, r in enumerate(all_rows)}
    rows = [r for r in all_rows if not args.ids or str(r["ID"]) in set(args.ids)]
    rules = Rules(args.rules)
    errors_path = args.output.with_name(args.output.stem + ".errors.json")

    done = {}
    if args.output.exists():
        if not args.resume:
            print(f"输出文件已存在: {args.output}。续跑请加 --resume，或换一个输出路径。", file=sys.stderr)
            return 2
        done = {str(r["ID"]): r for r in json.loads(args.output.read_text(encoding="utf-8"))}
    pending = [r for r in rows if str(r["ID"]) not in done]
    print(f"[转换] 规则={args.rules}（{len(rules.functions)} 个函数） 输入={len(rows)} 题 "
          f"已完成={len(rows) - len(pending)} 待转换={len(pending)}", flush=True)
    if args.dry_run:
        return 0

    if llm is None:
        api_key = os.getenv("AIHUBMIX_API_KEY", "").strip()
        if not api_key:
            print("缺少 API Key：请先 export AIHUBMIX_API_KEY=...", file=sys.stderr)
            return 2
        llm = LLMClient(args.model, api_key, os.getenv("GEOEVAL_BASE_URL", "https://aihubmix.com/v1"))

    failures, lock = {}, threading.Lock()

    def save():
        key = lambda r: order.get(str(r["ID"]), 0)  # noqa: E731
        write_json(args.output, sorted(done.values(), key=key))
        if failures:
            write_json(errors_path, sorted(failures.values(), key=key))
        elif errors_path.exists():
            errors_path.unlink()

    def work(row):
        try:
            return (row, *convert_problem(llm, rules, row["real_language"], args.max_fix_rounds))
        except Exception as exc:
            return row, None, [f"{type(exc).__name__}: {exc}"], 0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for future in as_completed([pool.submit(work, row) for row in pending]):
            row, result, errors, rounds = future.result()
            key = str(row["ID"])
            info = {"model": args.model, "rules_file": args.rules.name, "rounds": rounds,
                    "converted_at": datetime.now(timezone.utc).isoformat()}
            with lock:
                if result is not None and not errors:
                    record = {k: v for k, v in row.items() if k not in ("formal_language", "conversion")}
                    record.update(formal_language=result["formal_language"],
                                  unresolved_requirements=result["unresolved_requirements"], conversion=info)
                    done[key] = record
                    failures.pop(key, None)
                    print(f"[完成] ID={key} 轮数={rounds}", flush=True)
                else:
                    failures[key] = {"ID": row["ID"], "real_language": row["real_language"],
                                     "errors": errors, "last_result": result, "conversion": info}
                    print(f"[失败] ID={key} 错误={errors[:3]}", flush=True)
                save()
    save()
    print(f"[汇总] 成功 {len(done)} 题，失败 {len(failures)} 题。输出: {args.output}"
          + (f"；失败详情: {errors_path}（加 --resume 重试）" if failures else ""), flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
