"""全流程使用的 prompt 模板。

文本与原主实验 model/prompts.py 保持一致；唯一区别是评估参数改为显式传入，
不再从全局配置读取。
"""

import json


# ---------------------------------------------------------------------------
# 第 1 步：自适应约束形式化
# ---------------------------------------------------------------------------
def build_autoformalization_prompt(items_data, base_formal_language):
    """items_data 为 [{"ID", "real_language"}, ...]，可以是 1 条或一个 batch。"""
    normalized_items = [
        {"ID": item["ID"], "real_language": item["real_language"]} for item in items_data
    ]
    items_json = json.dumps(normalized_items, ensure_ascii=False, indent=2)
    base_formal_language_json = json.dumps(base_formal_language, ensure_ascii=False, indent=2)

    prompt = """
    你是一个几何形式语言转换助手。请把输入的几何题目文本转换为形式语言。

    本次输入共有 {items_count} 条题目。无论输入是 1 条还是多条,都必须使用相同的
    JSON 输出结构：顶层只返回 `"items"` 列表,每条输入对应一个输出 item。

    【输入数据】
    1. 当前基础形式语言库 BASE_FORMAL_LANGUAGE：
    {base_formal_language}

    2. 本批次待处理题目列表 items：
    {items_data}

    BASE_FORMAL_LANGUAGE 严格包含以下四个核心模块(module):
    - Shapes: 几何中的主要形状或基本元素(如点、线段、圆等)。
    - Relation: 几何元素之间的位置与拓扑关系(如点在线段上、点在圆内、两线段交于点等)。
    - LengthConstrains: 长度约束(如线段长度值、线段长度比例、线段长度关系式等)。
    - AngleConstrains: 角度与方向约束(如角度值、角平分线、平行、垂直、角度比例、三角函数值等)。

    请遵循以下规则完成转换与基础库扩展:

    1. 【共享与去重】
    - 当输入多条题目时,请把 items 当作一个整体分析。
    - 如果某个新增定义会在多条题目中使用,只在第一次需要它的 item 中加入
      `added_formal_language`,后续 item 直接复用,不要重复新增。
    - 当输入只有 1 条题目时,也按同一规则处理。

    2. 【最小化扩展原则】
    - 优先且尽可能完全使用 BASE_FORMAL_LANGUAGE 中已有的定义进行表述。
    - 只有当某句自然语言的几何含义“完全无法”被现有库或本批次前面新增定义表述时,
      才允许在当前题目的 `added_formal_language` 中新增定义。
    - 新增定义的粒度必须保持最小原子化,避免复合概念重复造轮子。

    3. 【格式一致性规范】
    - 所有形式语言表达式必须严格遵循函数式定义格式,即 `"形式化名称":(参数1, 参数2, ...)`。
    - 表达式中的参数必须是具体几何元素(如点A、线段CD)或标准数值。

    4. 【复杂形状约束释放原则】
    - 当在 `Shapes` 中定义复合或特殊几何形状时,必须将其内在数学属性显式释放到对应约束模块中。
    - 长度约束下沉：例如等边三角形必须在 `LengthConstrains` 中补充边长相等或比例关系。
    - 角度约束下沉：例如等边三角形必须在 `AngleConstrains` 中补充角度值或角度比例关系。

    5. 【隐语义拆解与去重校验原则】
    - 自然语言中的复合语义必须拆成位置关系、长度约束、角度约束等原子语义。
    - 对每一个显式或隐含子语义,必须先检查 BASE_FORMAL_LANGUAGE 和本批次已新增定义。
    - 能复用已有定义时,绝对不要新增定义。

    6. 【输出格式限制】
    - 必须严格输出为标准 JSON 对象,不要包含任何 markdown 包裹标记。
    - items 输出数量必须与输入 items 数量一致。
    - 每个输出 item 必须保留输入的 ID。
    - 不要输出额外解释文本。

    请严格按照以下 JSON 格式输出：
    {
      "items": [
        {
          "ID": 1,
          "formal_language": {
            "Shapes": ["Segment(AB)", "Circle(O)"],
            "Relation": ["PointOnSegment(C, AB)"],
            "LengthConstrains": ["SegmentLengthRatio(AC, BC, Ratio(1, 1))"],
            "AngleConstrains": []
          },
          "added_formal_language": [
            {
              "real": "点在线段上",
              "formal": "PointOnSegment(点, 线段)",
              "module": "Relation",
              "param_detail": "参数'点'表示具体的点名；'线段'表示具体的线段名字"
            }
          ]
        }
      ]
    }

    现在,请开始转换。
    """
    return (
        prompt.replace("{items_count}", str(len(normalized_items)))
        .replace("{items_data}", items_json)
        .replace("{base_formal_language}", base_formal_language_json)
    )


def autoformalization_json_requirements(ids):
    """自动形式化输出结构不合规时，交给 JSON 验证器的结构要求。"""
    return f"""
顶层必须是一个 JSON 对象，且必须包含 "items" 列表。
"items" 必须包含且只包含这些输入 ID 对应的 item: {ids}。
每个 item 必须是 JSON 对象，格式如下：
{{
  "ID": 输入题目的 ID,
  "formal_language": {{
    "Shapes": [],
    "Relation": [],
    "LengthConstrains": [],
    "AngleConstrains": []
  }},
  "added_formal_language": []
}}
"formal_language" 的四个模块必须都存在，且值必须是列表。
"added_formal_language" 必须是列表；没有新增定义时返回空列表 []。
"""


# ---------------------------------------------------------------------------
# 第 2 步：几何绘图代码生成（使用自适应形式语言）
# ---------------------------------------------------------------------------
def build_geo_code_prompt(real_language, formal_language):
    prompt = """
    你是一个几何示意图代码生成助手,
    请根据输入的几何题目{real_language},几何解析{formal_language},

    请严格遵守以下生成要求:
    1. 【绘图代码规范 (geo_code)】:
    - 必须使用 matplotlib 库进行绘制。
    - 画布背景设置为纯白色, 不显示坐标轴(ax.axis('off')), 线条用实线, 文本和点均使用黑色。
    - 文本中出现的点或者圆心都要在图中标识,不得遗漏。
    - 文本只能出现点的名字,不要出现额外的说明(比如∠CPB等文本),符号只能出现垂直符号,不要出现其他的符号。
    - 所有角度表达式中的角边都必须画出来。对于任意 `Angle(X,Y,Z)` 或自然语言中的 `∠XYZ`,
      必须画出从顶点 Y 出发的两条线段/射线 `YX` 和 `YZ`。如果出现角度和、角度相等、角度比例等表达式,
      必须画出其中每一个角对应的全部角边。比如 `∠PBA+∠PCA=∠PBC+∠PCB` 必须画出 `BP`、`BA`、`CP`、`CA`、`BC`。
    - 所有长度表达式中的线段也必须画出来。对于 `Length(X,Y)`、`Segment(X,Y)`、`XY` 等长度约束,
      必须画出线段 `XY`；例如出现 `AP ≥ AI` 时,必须画出 `AP` 和 `AI`。
    - 图表布局要合理平铺,预留适当边距,确保图表不紧凑、文字不遮挡线条、点标签清晰可见。
    - 必须保持几何比例真实,禁止拉伸坐标轴比例。绘图代码中必须使用 `ax.set_aspect('equal', adjustable='box')`;
      严禁使用 `ax.set_aspect('auto')`。否则角度、垂直、平行等关系在图像中会产生视觉失真。
    - 绘图代码必须是轻量、确定、可快速执行的示意图代码。禁止在运行时进行复杂数值优化或搜索:
      不得导入或使用 `scipy.optimize`、`minimize`、`root`、`fsolve`、`sympy.solve`、随机搜索、网格搜索、
      大规模采样、长时间迭代或递归求解。允许使用简单的 `numpy` 代数计算和少量循环来绘制线段、圆、标签。
    - 所有关键点坐标应在代码中以显式数值或简单解析公式给出,不要把几何求解过程留到绘图代码运行时完成。
      如果精确构造过于复杂,请直接给出满足示意图需求的近似坐标,并保证 `points_coords` 与代码坐标一致。
    - 必须包含完整的初始化和绘图逻辑,但不得调用 `plt.savefig`、`fig.savefig`
      或其他文件保存函数；项目会统一保存最终图片。

    2. 【点坐标规范 (points_coords)】:
    - 提取示意图中所有关键点的最终坐标。
    - 必须使用浮点数表示,横纵坐标值严格保留两位小数。
    - 此处的坐标必须与 Python 代码中实际用于绘图的坐标完全一致。

    3. 【输出格式限制】:
    - 必须严格输出为标准的 JSON 字符串,不要包含任何 markdown 的包裹标记(如 ```json)。
    - 确保 JSON 属性名和字符串均使用双引号。

    输出格式必须严格遵循以下JSON格式:
    "geo_code":[],
    "points_coords": {{
      "A": [
        0.0,
        0.0
      ],...
    }}

    请开始生成。
    """
    return prompt.format(real_language=real_language, formal_language=formal_language)


# ---------------------------------------------------------------------------
# 第 3 步：敏感度评估（使用统一评估语言）
# ---------------------------------------------------------------------------
def build_metric_prompt(real_language, formal_language, points_coords, params):
    """formal_language 为统一评估语言；params 为 Settings.evaluation_parameters()。"""

    def dump(value):
        return json.dumps(value, ensure_ascii=False, indent=2)

    prompt = """
    你是一个几何结构评价助手。你的任务是判断给定坐标生成的几何示意图,
    是否满足形式语言中的关系、长度约束和角度约束。

    【输入数据】
    几何问题:
    {real_language}

    几何形式语言:
    {formal_language}

    Shapes:
    {shapes}

    Relation:
    {relations}

    LengthConstrains:
    {length_constrains}

    AngleConstrains:
    {angle_constrains}

    点坐标:
    {points_coords}

    【评价思想】
    1. RI 是主体关系正确性指标,只对应 formal_language["Relation"]。
       RI 是硬门槛：关系成立记 1,不成立记 0；示意图要正确,RI 必须全为 1。
    2. LCI 是长度结构一致性指标,只对应 formal_language["LengthConstrains"]。
       LCI 是连续分数,范围 [0, 1],越接近 1 表示长度结构越正确。
    3. ACI 是角度结构一致性指标,只对应 formal_language["AngleConstrains"]。
       ACI 是连续分数,范围 [0, 1],越接近 1 表示角度结构越正确。
    4. RI 先判断主体是否正确；只有 RI 全为 1 时,LCI 和 ACI 的高低才表示结构精细程度。

    【敏感因子】
    - RI_TOLERANCE = {ri_tolerance}
    - LENGTH_SENSITIVITY_FACTOR = {length_sensitivity_factor}
    - ANGLE_SENSITIVITY_FACTOR = {angle_sensitivity_factor}
    - ANGLE_ERROR_NORMALIZATION_DEGREE = {angle_error_normalization_degree}
    RI_TOLERANCE 表示关系判断容差。若某条关系的满足分数 >= 1 - RI_TOLERANCE,
    则该关系最终记为 1；否则记为 0。
    RI_TOLERANCE 越大,关系判断越宽松；RI_TOLERANCE 越小,关系判断越严格。
    LENGTH_SENSITIVITY_FACTOR 和 ANGLE_SENSITIVITY_FACTOR 越大,对对应误差越敏感,得分下降越快。
    ANGLE_ERROR_NORMALIZATION_DEGREE 表示角度误差归一化尺度。
    如果更重视长度标准,提高 LENGTH_SENSITIVITY_FACTOR；
    如果更重视角度标准,提高 ANGLE_SENSITIVITY_FACTOR。

    【RI 计算规则：硬门槛、0/1】
    - 逐一检查 Relation 中每一条关系。
    - 可以先为每条关系计算一个 relation_score,范围为 [0, 1]。
    - 在写入 RI 数组之前,必须进行二值化：
      如果 relation_score >= 1 - RI_TOLERANCE,则该条关系 RI 记为 1；
      如果 relation_score < 1 - RI_TOLERANCE,则该条关系 RI 记为 0。
    - 例如 RI_TOLERANCE = 0.05 时,relation_score = 0.95 应记为 1,relation_score = 0.94 应记为 0。
    - RI 数组里的每个元素最终只能是 1 或 0,不要保留小数。
    - 如果 Relation 为空,RI 返回空列表 []。
    - RI 返回列表长度必须与 Relation 数量一致。

    【LCI 计算规则：长度连续分数】
    - 只评价 LengthConstrains 中的长度约束。
    - 每条长度约束返回一个 [0, 1] 分数。
    - 完全满足返回 1.0；偏差越大,越接近 0。
    - 对长度相等、比例、连比、加减等式,先根据坐标计算实际长度,再计算相对误差。
    - 推荐相对误差:
      * 等长/比例: relative_error = abs(actual_ratio - target_ratio) / max(abs(target_ratio), 1e-6)
      * 长度等式: relative_error = abs(left_actual - right_actual) / max(abs(left_actual), abs(right_actual), 1e-6)
    - 得分公式:
      score = max(0.0, min(1.0, 1.0 - LENGTH_SENSITIVITY_FACTOR * relative_error))
    - 如果 LengthConstrains 为空,LCI 返回空列表 []。
    - LCI 返回列表长度必须与 LengthConstrains 数量一致。

    【ACI 计算规则：角度连续分数】
    - 只评价 AngleConstrains 中的角度约束。
    - 每条角度约束返回一个 [0, 1] 分数。
    - 完全满足返回 1.0；偏差越大,越接近 0。
    - 对角度值、垂直、平行、角度比例、角度加减等式,先根据坐标计算实际角度,再计算角度误差。
    - 推荐角度归一化误差:
      * 角度值/垂直/平行: normalized_error = abs(actual_degree - target_degree) / ANGLE_ERROR_NORMALIZATION_DEGREE
      * 角度比例或角度等式: normalized_error = abs(left_actual_degree - right_actual_degree) / ANGLE_ERROR_NORMALIZATION_DEGREE
    - 得分公式:
      score = max(0.0, min(1.0, 1.0 - ANGLE_SENSITIVITY_FACTOR * normalized_error))
    - 如果 AngleConstrains 为空,ACI 返回空列表 []。
    - ACI 返回列表长度必须与 AngleConstrains 数量一致。

    【error 记录】
    - 如果某条 Relation 的 RI 为 0,必须把该 relation 原文和原因加入 error。
    - 如果某条 LengthConstrains 的 LCI < {lci_threshold},必须把该约束原文、实际值/目标值和原因加入 error。
    - 如果某条 AngleConstrains 的 ACI < {aci_threshold},必须把该约束原文、实际值/目标值和原因加入 error。

    【输出格式要求】
    请只返回合法 JSON,不要包含 markdown 或额外解释文字：
    {
      "RI": [],
      "LCI": [],
      "ACI": [],
      "error": []
    }
    """
    replacements = {
        "{real_language}": str(real_language),
        "{formal_language}": dump(formal_language),
        "{shapes}": dump(formal_language["Shapes"]),
        "{relations}": dump(formal_language["Relation"]),
        "{length_constrains}": dump(formal_language["LengthConstrains"]),
        "{angle_constrains}": dump(formal_language["AngleConstrains"]),
        "{points_coords}": dump(points_coords),
        "{ri_tolerance}": str(params["RI_TOLERANCE"]),
        "{length_sensitivity_factor}": str(params["LENGTH_SENSITIVITY_FACTOR"]),
        "{angle_sensitivity_factor}": str(params["ANGLE_SENSITIVITY_FACTOR"]),
        "{angle_error_normalization_degree}": str(params["ANGLE_ERROR_NORMALIZATION_DEGREE"]),
        "{lci_threshold}": str(params["LCI_THRESHOLD"]),
        "{aci_threshold}": str(params["ACI_THRESHOLD"]),
    }
    for key, value in replacements.items():
        prompt = prompt.replace(key, value)
    return prompt


def metric_json_requirements(formal_language):
    """评估输出结构不合规时，交给 JSON 验证器的结构要求。"""
    return f"""
顶层必须是 JSON 对象，且只包含 "RI"、"LCI"、"ACI"、"error" 四个字段。
"RI" 必须是长度为 {len(formal_language["Relation"])} 的列表，元素只能是 0 或 1。
"LCI" 必须是长度为 {len(formal_language["LengthConstrains"])} 的列表，元素是 [0, 1] 内的数。
"ACI" 必须是长度为 {len(formal_language["AngleConstrains"])} 的列表，元素是 [0, 1] 内的数。
"error" 必须是列表；存在未满足的约束时不能为空。
"""


# ---------------------------------------------------------------------------
# 第 4 步：反馈修复
# ---------------------------------------------------------------------------
def build_update_geo_code_prompt(real_language, formal_language, geo_code, error_constraints):
    prompt = """
    你是一个精通几何数学和计算机图形学的【几何示意图代码审查与修复专家】。
    你的任务是根据给定的几何约束,修正绘图代码中错误的坐标或参数。

    【输入上下文】
    - 几何题目自然语言：{real_language}
    - 形式语言约束：{formal_language}
    - 原始绘图代码：{geo_code}
    - 违背的具体约束：{error_constraints}

    请严格遵守以下修复与生成要求：

    1. 【专家诊断与修正逻辑】：
   - 深入对比 `formal_language` 与 `error_constraints`,找出原始代码在数学解析几何或参数设置上的根本错误。
   - 必须通过精确的几何代数或坐标几何重新计算受影响的关键点。不能只做表面修改,必须确保代码中的几何关系(如垂直、平行、共线、切合等)在数学上完全成立。
   - 修正后的代码必须补全所有约束中隐含的线段。对于任意 `Angle(X,Y,Z)` 或自然语言中的 `∠XYZ`,
     必须画出角边 `YX` 和 `YZ`；对于角度和、角度相等、角度比例等表达式,必须画出每一个角对应的全部角边。
     例如 `∠PBA+∠PCA=∠PBC+∠PCB` 必须画出 `BP`、`BA`、`CP`、`CA`、`BC`。
   - 对于 `Length(X,Y)`、`Segment(X,Y)`、`XY` 等长度约束,必须画出线段 `XY`；例如 `AP ≥ AI` 必须画出 `AP` 和 `AI`。
   - 修正后的绘图代码必须保持几何比例真实,禁止拉伸坐标轴比例。必须使用 `ax.set_aspect('equal', adjustable='box')`;
     严禁使用 `ax.set_aspect('auto')`。否则角度、垂直、平行等关系在图像中会产生视觉失真。
   - 修正后的绘图代码必须轻量、确定、可快速执行。禁止在运行时进行复杂数值优化或搜索:
     不得导入或使用 `scipy.optimize`、`minimize`、`root`、`fsolve`、`sympy.solve`、随机搜索、网格搜索、
     大规模采样、长时间迭代或递归求解。允许使用简单的 `numpy` 代数计算和少量循环来绘制线段、圆、标签。
   - 必须把关键点坐标直接修正为显式数值或简单解析公式,不要通过优化器在代码执行阶段反复求解坐标。
   - 修正后的代码不得调用 `plt.savefig`、`fig.savefig` 或其他文件保存函数；
     项目会统一保存最终图片。

    请严格按照以下 JSON 格式模板进行输出：
    "geo_code":[],
    "points_coords": {{
      "A": [
        0.0,
        0.0
      ],...
    }}

    请开始修订。
    """
    return prompt.format(
        real_language=real_language,
        formal_language=formal_language,
        geo_code=geo_code,
        error_constraints=error_constraints,
    )


CODE_JSON_REQUIREMENTS = """
顶层必须是 JSON 对象，包含 "geo_code" 和 "points_coords" 两个字段。
"geo_code" 是非空字符串或字符串列表（按行拼接），必须是可编译的 Python 代码。
"points_coords" 是非空对象，键为点名，值为 [x, y] 两个有限数值。
"""


# ---------------------------------------------------------------------------
# JSON 验证器
# ---------------------------------------------------------------------------
def build_json_repair_prompt(raw_content, error_message, expected_requirements=None, source_prompt=None):
    expected_requirements = expected_requirements or "只需要修复为合法 JSON 对象。"
    source_block = ""
    if source_prompt:
        source_block = f"""

【原始任务提示，可用于理解目标结构】
{source_prompt}
"""
    return f"""
你是一个严格的 JSON 验证器和修复器。
你的任务是把“模型原始输出”修复为一个可被 json.loads 解析的合法 JSON 对象。

【错误信息】
{error_message}

【目标结构要求】
{expected_requirements}

【修复规则】
1. 只返回一个合法 JSON 对象，不要输出 Markdown，不要解释。
2. 不要添加自然语言说明。
3. 尽量保留原始输出中的有效字段和值。
4. 如果原始输出包含多余文本、代码块标记或注释，请删除。
5. 如果字符串、数组或对象没有闭合，请补齐。
6. 如果字段类型不符合目标结构，请修复为目标结构要求的类型。
{source_block}

【模型原始输出】
{raw_content}
"""
