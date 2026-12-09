"""GeoEval 全流程（评估环节使用统一评估语言）。

  自然语言 nl
    -> ① 自适应形式化            fl_adaptive（并扩充形式语言库 B_i）
    -> ② 生成绘图代码            C_1 = {geo_code, points_coords} = M(nl, fl_adaptive)
    -> ③ 统一评估语言评估        (RI, LCI, ACI, Γ_t) = E(fl_unified, X_t)
    -> ④ 未通过则反馈修复        C_{t+1} = U(nl, fl_feedback, C_t, Γ_t)，回到 ③，最多评估 max_attempts 次
    -> ⑤ 执行最终代码，保存 PNG
"""

import copy
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from geoeval import evaluation, formalization, generation
from geoeval.render import render_to_png
from geoeval.statistics import build_pass_rate, build_statistics, format_pass_rate


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_json(path, default):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class Pipeline:
    def __init__(self, settings, llm, renderer=render_to_png):
        self.s = settings
        self.llm = llm
        self.renderer = renderer
        self.dataset = evaluation.load_unified_dataset(settings.dataset_file)
        self.unified = {int(row["ID"]): row for row in self.dataset}
        self.params = settings.evaluation_parameters()
        self.files = settings.file_dir

        # 运行状态（断点续跑时从磁盘恢复）
        self.library = formalization.empty_library()
        self.autofl = {}         # ID -> autofl.json 条目
        self.histories = {}      # ID -> update_code.json 条目
        self.final_code = {}     # ID -> code.json 条目
        self.metric_rows = {}    # ID -> metrics 行
        self.errors = []

    # ------------------------------------------------------------------ 入口
    def run(self, ids=None, resume=False):
        selected = self._select(ids)
        self._prepare(resume)
        pending = [row for row in selected if int(row["ID"]) not in self.histories]
        print(f"[实验] 模型={self.s.llm.model} 数据集={self.s.dataset_name} 总题数={len(self.dataset)} "
              f"本次待处理={len(pending)} 评估语言=统一评估语言 反馈语言={self.s.feedback_formal_language} "
              f"batch={self.s.autofl_batch_size} 最多评估={self.s.max_attempts} "
              f"JSON验证器={'开启' if self.s.json_validator else '关闭'}", flush=True)

        batch_size = max(1, int(self.s.autofl_batch_size))
        total_batches = math.ceil(len(pending) / batch_size) if pending else 0
        for b in range(total_batches):
            batch = pending[b * batch_size:(b + 1) * batch_size]
            if not self._formalize(batch, b + 1, total_batches):
                continue
            for row in batch:
                self._process_item(row)
                self._checkpoint()

        self._checkpoint(final=True)
        stats = build_pass_rate(list(self.histories.values()), self.s.max_attempts, len(self.dataset))
        print(format_pass_rate(stats), flush=True)
        return stats

    # ------------------------------------------------------------------ ① 形式化
    def _formalize(self, batch, batch_no, total_batches):
        todo = [row for row in batch if int(row["ID"]) not in self.autofl]
        if not todo:
            return True
        ids = [int(row["ID"]) for row in todo]
        print(f"\n[① 自适应形式化] batch={batch_no}/{total_batches} IDs={ids}", flush=True)
        try:
            results = formalization.formalize_batch(
                self.llm, [{"ID": row["ID"], "real_language": row["real_language"]} for row in todo], self.library)
        except Exception as exc:
            for item_id in ids:
                self._log_error(item_id, "自适应形式化", exc)
            return False

        for row in todo:
            item_id = int(row["ID"])
            result = results[str(row["ID"])]
            added = formalization.update_library(self.library, result["added_formal_language"])
            self.autofl[item_id] = {
                "ID": item_id,
                "real_language": row["real_language"],
                "formal_language": result["formal_language"],
                "added_formal_language": result["added_formal_language"],
            }
            print(f"[① 完成] ID={item_id} 库新增定义={added}", flush=True)
        return True

    # ------------------------------------------------------------------ ②③④⑤ 单题
    def _process_item(self, row):
        item_id = int(row["ID"])
        if item_id not in self.autofl:
            return
        nl = row["real_language"]
        adaptive_fl = self.autofl[item_id]["formal_language"]
        unified_fl = copy.deepcopy(self.unified[item_id]["formal_language"])
        feedback_fl = unified_fl if self.s.feedback_formal_language == "unified" else adaptive_fl
        start = time.perf_counter()
        print(f"\n{'=' * 80}\n[开始] ID={item_id}\nreal_language: {nl}", flush=True)

        # ② 用自适应形式语言生成初始绘图代码
        try:
            code = generation.generate_code(self.llm, nl, adaptive_fl)
        except Exception as exc:
            self._log_error(item_id, "几何代码生成", exc)
            return
        print(f"[② 代码生成完成] ID={item_id} 点数={len(code['points_coords'])}", flush=True)

        # ③④ 统一评估语言评估 + 反馈修复
        history = {}
        passed = False
        for attempt in range(1, self.s.max_attempts + 1):
            if attempt > 1:
                errors = history[f"attempt_{attempt - 1}"]["error_constraints"]
                try:
                    code = generation.repair_code(self.llm, nl, feedback_fl, code["geo_code"], errors)
                except Exception as exc:
                    self._log_error(item_id, f"反馈修复(第{attempt}轮)", exc)
                    break
            try:
                verdict, raw = evaluation.evaluate(
                    self.llm, nl, unified_fl, code["points_coords"], self.params, self.s.metric_request_attempts)
            except Exception as exc:
                self._log_error(item_id, f"统一评估(第{attempt}轮)", exc)
                break
            history[f"attempt_{attempt}"] = {
                "metrics": {k: verdict[k] for k in ("RI", "LCI", "ACI")},
                "is_valid": verdict["is_valid"],
                "geo_code": code["geo_code"],
                "points_coords": code["points_coords"],
                "raw_metrics": raw,
                "error_constraints": raw.get("error", []),
            }
            print(f"[③ 评估] ID={item_id} 轮次={attempt}/{self.s.max_attempts} RI={verdict['RI']:.4f} "
                  f"LCI={verdict['LCI']:.4f} ACI={verdict['ACI']:.4f} "
                  f"{'通过' if verdict['is_valid'] else '未通过'}", flush=True)
            if verdict["is_valid"]:
                passed = True
                break
            if attempt < self.s.max_attempts:
                print(f"[④ 反馈] ID={item_id} 违反约束 {len(raw.get('error', []))} 条，进入第 {attempt + 1} 轮修复",
                      flush=True)

        if not history:   # 第 1 轮评估就失败：该题不计入已评估
            return

        last_key = f"attempt_{len(history)}"
        last = history[last_key]
        elapsed = round(time.perf_counter() - start, 3)
        self.histories[item_id] = {"ID": item_id, "real_language": nl, "history": history}
        self.final_code[item_id] = {
            "ID": item_id,
            "real_language": nl,
            "adaptive_formal_language": adaptive_fl,
            "evaluation_formal_language": unified_fl,
            "geo_code": last["geo_code"],
            "points_coords": last["points_coords"],
            "passed": passed,
            "final_attempt": len(history),
        }
        self.metric_rows[item_id] = {"id": item_id, **last["metrics"], "passed": passed,
                                     "attempts": len(history), "time": elapsed}

        # ⑤ 执行最终代码并保存 PNG
        ok, status = self.renderer(last["geo_code"], self.s.diagram_dir / f"{item_id}.png", self.s.render_timeout)
        if not ok:
            self._log_error(item_id, "绘图执行", RuntimeError(json.dumps(status, ensure_ascii=False)))
        print(f"[⑤ 完成] ID={item_id} {'通过' if passed else '未通过'} 轮次={len(history)} "
              f"出图={'成功' if ok else '失败'} 耗时={elapsed}s", flush=True)

    # ------------------------------------------------------------------ 状态与输出
    def _select(self, ids):
        if not ids:
            return self.dataset
        unknown = sorted(set(ids) - set(self.unified))
        if unknown:
            raise ValueError(f"数据集中不存在这些 ID: {unknown}")
        return [self.unified[i] for i in sorted(set(ids))]

    def _experiment_record(self):
        return {
            "model": self.s.llm.model,
            "api_model": self.s.llm.api_model,
            "dataset": self.s.dataset_name,
            "dataset_file_sha256": _sha256(self.s.dataset_file),
            "evaluation_formal_language": "unified (dataset formal_language)",
            "generation_formal_language": "adaptive (model autoformalization)",
            "feedback_formal_language": self.s.feedback_formal_language,
            "evaluation_parameters": self.params,
            "max_attempts": self.s.max_attempts,
            "autofl_batch_size": self.s.autofl_batch_size,
            "json_validator": self.s.json_validator,
        }

    def _prepare(self, resume):
        f = self.files
        record = self._experiment_record()
        config_path = f / "experiment_config.json"
        if config_path.exists():
            if not resume:
                raise FileExistsError(f"结果目录已存在: {self.s.run_dir}。续跑请加 --resume，或换 --results-root。")
            saved = _read_json(config_path, {})
            if saved.get("experiment") != record:
                raise ValueError("续跑配置与已有结果不一致，请换一个 --results-root。")
            self.autofl = {int(x["ID"]): x for x in _read_json(f / "autofl.json", [])}
            self.histories = {int(x["ID"]): x for x in _read_json(f / "update_code.json", [])}
            self.final_code = {int(x["ID"]): x for x in _read_json(f / "code.json", [])}
            self.metric_rows = {int(x["id"]): x for x in _read_json(f / "metrics.json", [])}
            self.errors = _read_json(f / "error_log.json", [])
            self.library = _read_json(f / "base_fl.json", {}).get("base_formal_language") \
                or formalization.empty_library()
            print(f"[续跑] 已完成 {len(self.histories)} 题，形式语言库 "
                  f"{sum(len(v) for v in self.library.values())} 条定义", flush=True)
        _write_json(config_path, {"experiment": record, "settings": self.s.to_record(), "updated_at": _now()})
        _write_json(f / "evaluation_formal_language.json", self.dataset)

    def _checkpoint(self, final=False):
        f = self.files
        ordered = lambda d: [d[k] for k in sorted(d)]  # noqa: E731
        _write_json(f / "autofl.json", ordered(self.autofl))
        _write_json(f / "base_fl.json", formalization.library_snapshot(self.library))
        _write_json(f / "code.json", ordered(self.final_code))
        _write_json(f / "update_code.json", ordered(self.histories))
        _write_json(f / "metrics.json", ordered(self.metric_rows))
        _write_json(f / "error_log.json", self.errors)
        pass_rate = build_pass_rate(ordered(self.histories), self.s.max_attempts, len(self.dataset))
        _write_json(f / "pass_rate.json", pass_rate)
        _write_json(f / "statistic.json", build_statistics(
            ordered(self.histories), ordered(self.autofl), ordered(self.metric_rows),
            self.s.max_attempts, len(self.dataset)))
        if final:
            self._export_excel(ordered(self.metric_rows))

    def _export_excel(self, rows):
        try:
            import pandas as pd
        except ImportError:
            print("[提示] 未安装 pandas，跳过 metrics.xlsx（metrics.json 已保存）", flush=True)
            return
        columns = ["id", "RI", "LCI", "ACI", "passed", "attempts", "time"]
        pd.DataFrame(rows, columns=columns).to_excel(self.files / "metrics.xlsx", index=False)

    def _log_error(self, item_id, stage, exc):
        print(f"[失败] ID={item_id} 阶段={stage} 错误={type(exc).__name__}: {exc}", flush=True)
        self.errors.append({"ID": item_id, "stage": stage, "error_type": type(exc).__name__,
                            "error": str(exc), "time": _now()})
