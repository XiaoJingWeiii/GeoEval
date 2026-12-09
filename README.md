## paper

<div align="center">

## *GeoEval: Towards Reliable Text-to-Geometric Diagram Generation via Geometric Evaluation and Feedback Optimization*

<!-- <p align="center">
  <img src="https://img.shields.io/badge/ICML-2026-red?style=for-the-badge&logo=arxiv&logoColor=white" alt="ICML 2026">
  <img src="https://img.shields.io/badge/Status-Accepted-brightgreen?style=for-the-badge" alt="Status">
</p> -->

<p align="center">
  <a href="https://arxiv.org/abs/2512.08180">📄 Paper</a> •
  <a href="#-citation">📚 Citation</a>
</p>

</div>

## 🎉 Announcement

**🏆 This paper has been accepted at AAAI 2027!** 🎉

We're excited to share our dataset and code with the community!


## 👥 Authors

<div align="center">
**Xiaojing Wei** • **Ting Zhang** •  **XiuChen Guo** • **Hua Huang**<sup>✉</sup>
</div>


## 📖 Overview

**GeoNF** is a high-quality paired dataset for geometric text-to-diagram generation. It aligns natural language geometry problem descriptions with formal representations based on the **GeoLingua** formal language. The dataset is a core component of the **GeoLoom** framework, aimed at advancing research in automatic geometric diagram generation.


**GeoLoom** is a novel text-to-diagram generation framework for geometric domains. It addresses the challenge of producing spatially accurate diagrams from natural language descriptions by combining two core modules:

- **Autoformalization**: Translates natural language geometry problems into **GeoLingua**, a formal language specifically designed for diagram generation.
- **Coordinate Solver**: Maps formal constraints (e.g., lengths, angles, parallel/perpendicular relations) to precise coordinates using an efficient Monte Carlo optimization method.

- By leveraging formal representations, GeoLoom achieves superior structural fidelity compared to state-of-the-art baselines, offering a principled, interpretable, and scalable approach to automatic geometric diagram generation. 

<div align="center">
  <img src="framework-geoeval.pdf" alt="GeoEval-framework" width="90%">
  <br>
  <em>🔺 Framework Overview of GeoLoom &nbsp;</em>
</div>


## 评估语言转换
TODO：这里介绍一下dataset文件夹中各个文件。

## 📚 Citation

If you find our work helpful, please consider citing:

```bibtex
@inproceedings{wei2026GeoLoom,
    title     = {GeoEval: Towards Reliable Text-to-Geometric Diagram Generation via Geometric Evaluation and Feedback Optimization},
    author    = {Wei, Xiaojing and Zhang, Ting and Guo, XiuChen and Huang, Hua},
    booktitle = {The Forty-First AAAI Conference on Artificial Intelligence (AAAI)},
    year      = {2027}
}
```
</div>
