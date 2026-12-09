"""第 5 步：执行最终绘图代码并保存 PNG。

生成的代码在独立子进程中执行（带超时），避免卡死或污染主进程；
工作目录为临时目录，代码中残留的相对路径写入不会落到项目目录。
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def render_to_png(geo_code, output_path, timeout=60):
    """返回 (是否成功, 状态信息)。失败时不生成替代图片。"""
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "geoeval-matplotlib"))
    with tempfile.TemporaryDirectory(prefix="geoeval-render-") as workdir:
        code_file = Path(workdir) / "geo_code.json"
        code_file.write_text(json.dumps({"geo_code": geo_code}, ensure_ascii=False), encoding="utf-8")
        try:
            result = subprocess.run(
                [sys.executable, "-I", str(Path(__file__).resolve()), str(code_file), str(output_path)],
                cwd=workdir, capture_output=True, text=True, timeout=timeout, env=env,
            )
        except subprocess.TimeoutExpired:
            return False, {"error": f"渲染超过 {timeout} 秒"}
    ok = result.returncode == 0 and output_path.exists()
    return ok, {"returncode": result.returncode, "stderr": result.stderr[-3000:]}


def _child_main(code_file, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    code = json.loads(Path(code_file).read_text(encoding="utf-8"))["geo_code"]
    if isinstance(code, list):
        code = "\n".join(code)
    plt.show = lambda *args, **kwargs: None
    exec(compile(code, "<geo_code>", "exec"), {"plt": plt, "np": np, "__builtins__": __builtins__})
    figures = plt.get_fignums()
    if not figures:
        raise RuntimeError("绘图代码没有生成任何 figure")
    plt.figure(figures[-1]).savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close("all")


if __name__ == "__main__":
    _child_main(sys.argv[1], sys.argv[2])
