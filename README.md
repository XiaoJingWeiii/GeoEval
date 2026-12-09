## paper

<div align="center">

## *GeoEval: Towards Reliable Text-to-Geometric Diagram Generation via Geometric Evaluation and Feedback Optimization*

<p align="center">
  <!-- 📄 Paper: to be added once the GeoEval arXiv link is available (the previous link 2512.08180 points to GeoLoom) -->
  <a href="#-citation">📚 Citation</a>
</p>

</div>

## 🎉 Announcement

**🏆 This paper has been accepted at AAAI 2027!** 🎉

We're excited to share our dataset and code with the community!


## 👥 Authors

<div align="center">

**Xiaojing Wei** • **Ting Zhang** • **XiuChen Guo** • **Hua Huang**<sup>✉</sup>

</div>


## 📖 Overview

**GeoEval** is a closed-loop framework for reliable text-to-geometric diagram generation. Instead of judging a generated diagram by visual similarity, GeoEval checks whether it satisfies the geometric constraints stated in the text, and turns every violated constraint into feedback that guides a large language model to repair its drawing program.

Given a natural-language geometry problem, GeoEval:

1. **Formalizes** the text into structured constraints `fl = (E, R, L, A)`: elements, relations, length constraints and angle constraints.
2. **Generates** an executable drawing program together with the coordinates of all points.
3. **Evaluates** the coordinates with three indices: the Relation Index (RI), the Length Consistency Index (LCI) and the Angle Consistency Index (ACI).
4. **Repairs** the program using the violated constraints as feedback, until the diagram passes or 5 rounds are reached.

Our main contributions are summarized as follows:

- **Closed-loop Framework.** We propose GeoEval, a unified framework that tightly couples geometric evaluation with feedback-guided optimization for reliable text-to-geometric diagram generation. To facilitate rigorous evaluation, we further construct GeoIMO, the first benchmark featuring IMO-level geometry problems together with high-quality human-annotated examples.
- **Sensitivity-aware Evaluation.** We introduce a sensitivity-aware evaluation strategy that formalizes natural language descriptions into structured geometric constraints and quantitatively measures geometric correctness from geometric relations, length constraints, and angle constraints through configurable sensitivity factors.
- **Feedback-guided Optimization.** We develop an evaluation-driven optimization strategy that transforms violated geometric constraints into structured and actionable feedback, enabling large language models to iteratively repair generated drawing programs and progressively improve geometric correctness.

> **About this release.** In this code, the evaluation step scores every model against the same fixed **unified evaluation language** shipped in `data/`, so results are comparable across models. The model's own adaptive formalization is still used to guide drawing-code generation.

<div align="center">
  <img src="assets/framework-geoeval.png" alt="GeoEval framework" width="90%">
  <br>
  <em>🔺 Framework Overview of GeoEval</em>
</div>


## Evaluation Language Conversion

The `data/` folder contains two datasets annotated in the unified evaluation language, the conversion rules, and a script that converts new datasets into the unified evaluation language.

| File | Description |
|---|---|
| `GeoIMO150_unified_formal_language.json` | GeoIMO: 150 IMO-level geometry problems (2006–2024) with their unified evaluation language |
| `GeoNF431_unified_formal_language.json` | GeoNF: 431 Chinese geometry problems (with English translations in `real_language_en`) and their unified evaluation language |
| `conversion_rules.json` | Conversion rules: natural language ↔ evaluation language pairs for each of the four modules, plus writing and de-duplication conventions |
| `convert.py` | Conversion script: calls an LLM with `conversion_rules.json` to convert the natural-language problems of a new dataset into the unified evaluation language |




**Example** (GeoIMO #1)

```json
{
  "real_language": "Let ABC be a triangle with incentre I. A point P in the interior of the triangle satisfies ∠PBA+∠PCA=∠PBC+∠PCB. ...",
  "formal_language": {
    "Shapes": ["Triangle(A,B,C)"],
    "Relation": ["EqualPoint(I,Incenter(A,B,C))", "Inside(P,A,B,C)"],
    "LengthConstrains": [],
    "AngleConstrains": ["AngleEqual(Add(Angle(P,B,A),Angle(P,C,A)),Add(Angle(P,B,C),Angle(P,C,B)))"]
  }
}
```

**Converting a new dataset into the evaluation language**

The input is a JSON list of problems; each entry must contain at least `ID` and `real_language`.

```bash
cd data
python convert.py --model deepseek-v4-pro --input my_problems.json --output MySet_unified_formal_language.json
```



## Usage

**Installation** (Python 3.10+)

```bash
cd code
pip install -r requirements.txt
```

**Running experiments**

```bash
python run.py --model deepseek-v4-pro --dataset GeoIMO 
```

**Output**: `results/<model>-<dataset>/`

| File | Description |
|---|---|
| `diagrams/<ID>.png` | Final diagram |
| `file/update_code.json` | Metrics, code, coordinates and violated constraints of every round |
| `file/code.json` | Final code and coordinates of each problem |
| `file/metrics.xlsx`, `file/metrics.json` | Final RI / LCI / ACI, pass status, number of rounds and time of each problem |
| `file/pass_rate.json`, `file/statistic.json` | Pass rate at round t, cumulative pass rate, and metric averages |
| `file/autofl.json`, `file/base_fl.json` | Adaptive formal language and the expanded formal-language library |
| `file/error_log.json`, `run.log` | Error records and terminal log |


## 📚 Citation

If you find our work helpful, please consider citing:

```bibtex
@inproceedings{wei2027geoeval,
    title     = {GeoEval: Towards Reliable Text-to-Geometric Diagram Generation via Geometric Evaluation and Feedback Optimization},
    author    = {Wei, Xiaojing and Zhang, Ting and Guo, XiuChen and Huang, Hua},
    booktitle = {The Forty-First AAAI Conference on Artificial Intelligence (AAAI)},
    year      = {2027}
}
```
