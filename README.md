# 细胞变大时，哪些蛋白会被稀释？

Quantitative Cell Biology 2026 课程项目

在二倍体小鼠肝细胞中，大细胞的体积是小细胞的 2.16 倍。**组蛋白浓度降至原来的 46.5%，胞质核糖体蛋白降至 83.5%，线粒体蛋白则略有上升。** 我们用四组肝细胞的公开数据分析这三个差异，再用有限的转录机器和核糖体建立竞争模型。

[中文模型说明](MODEL.md)　[英文 PPT 与逐页讲稿](presentation/Cell_size_and_protein_concentration.pptx)　[PDF 预览](presentation/Cell_size_and_protein_concentration.pdf)　[计算结果](results/summary.json)

## 主要发现

- 当 DNA 和体积一起增加时，4,683 种蛋白的相对浓度变化更一致。在 DNA 浓度相近的两组之间，log₂ 浓度比的标准差为 0.292。体积相近、DNA 含量相差一倍时，标准差为 0.465。
- 在模型中固定核糖体占据率，RPE-1 的蛋白对 mRNA 响应斜率从 0.582 升至 0.904，酵母从 0.585 升至 0.922。这说明占据率的变化贡献了大部分缓冲。两种实测斜率都参与了参数标定。
- 四倍体的体积响应比二倍体分散约 19%，模型只给出约 3%。逐蛋白估计四倍体响应时，模型和沿用二倍体斜率的简单方法误差相近，RMSE 分别为 0.3392 和 0.3381。

汇报的前 12 页讲主要结果，后 3 页供提问时查看噪声估计、雷帕霉素比较和选参依据。每页的英文讲解和论文出处在 PowerPoint 备注中。

## 复算

在仓库根目录使用 Python 3.12。所需输入表和主模型参数均在仓库内。建议在虚拟环境中运行。

```bash
python -m pip install -r requirements.txt
python analyse.py
python -m unittest test_analysis
python test_limits.py
```

[analyse.py](analyse.py) 读取 [fit_joint.json](fit_joint.json) 与 CSV 数据，重算主要统计量、48 次肝细胞模拟、固定占据率对照和分重复的转录分析。药物响应在 2,225 个蛋白的面板上单独优化。默认写入 [results/summary.json](results/summary.json)。用 `python analyse.py --output my_run.json` 可保留原结果。幻灯片和 PDF 为固定版本，脚本不会改写它们。

[test_analysis.py](test_analysis.py) 检查统计定义、数据分组和演示文稿中的关键数值。[test_limits.py](test_limits.py) 检查守恒模型的极限、数值计算与已保存参数的一致性。测试通过只说明这些检查成立。

[计算细节与扩展分析](docs/computation.md) 说明参数顺序、误差权重、其他模型版本和重新搜索参数的方法。

## 数据来源

| 研究 | 仓库中使用的测量 |
|---|---|
| [Lanz et al., 2024](https://doi.org/10.1038/s41594-024-01353-z) | [小鼠肝细胞](liver/hepatocyte_exponents.csv)的四个浓度对比、[酵母 mRNA 与蛋白斜率](data/l24_yeast_protein_vs_mrna.csv)以及重复测量 |
| [You et al., 2026](https://doi.org/10.1016/j.celrep.2026.117488) | [RPE-1](data/) 的 mRNA 与蛋白斜率、半衰期和[转录爆发记录](data/l26_burst_kinetics.csv) |
| [Zatulovskiy et al., 2022](https://doi.org/10.3389/fcell.2022.980721) | [雷帕霉素处理后的浓度变化](data/l22_rapamycin.csv)及[标定面板](data/rpe1_rapamycin_size.csv) |

本项目使用已发表的汇总表。小鼠、RPE-1、酵母和转录成像来自不同实验。浓度、分子总数和归一化的组分比例在解释时需要分开。
