# 如何核对模型和汇报数字

[模型说明](../MODEL.md)介绍生物学问题。这里记录哪些数可以从输入直接算，哪些依赖模拟或参数搜索。下列命令在仓库根目录运行。

## 从一页幻灯片找到对应的数值

[analyse.py](../analyse.py) 生成的 [summary.json](../results/summary.json) 只保留分析需要的数值。对数以 2 为底，标准差使用样本标准差。数据组内的均值和模拟间的均值含义不同。本次复算使用 Python 3.12、NumPy 2.5.4、SciPy 1.18.1、pandas 3.0.6。

| 页码 | JSON 字段 | 计算 |
|---|---|---|
| 2–4 | `liver.classes`、`volume_fl`、`observed` | 从肝细胞表的原始对比列重建。大、小 2n 的几何均值比用 `fold_2n` |
| 5–6 | [gdm.py](../gdm.py) 中的 `_theta`、`steady` | 示意曲线使用阈值 0.5 和 1.5，指数 2。第 6 页是比例关系 |
| 7 | `liver.fit`、`liver.recheck` | 分别比较拟合时的模拟统计量和换种子后 48 次模拟的平均统计量 |
| 8–9 | `liver.amplification`、`liver.cross_axis` | 离散比按观测、模型排列。模型离散比在 24 次抽样的对数尺度上取平均。逐蛋白结果用类别换算 |
| 10 | `damping` | 每个系统有实测、双池模型、固定占据率三组结果。使用相同的 12 批模拟基因 |
| 11 | `burst.genes` | 各重复的 `eta_by_rep` 中记录了两个时长斜率及其和 `on_times_off` |
| 13 | `liver.noise_sd`、`noise_variance_ratio` | 噪声与观测 SD 的平方比 |
| 14 | `rapamycin` | `fig6c_rapa48` 为标定面板，`remaining_rapa48` 为其补集，`rapa48` 为全表 |
| 15 | `burst.bounds`、`model_eta`、`damping` | 五个重复确定区间，拟合值从命名参数读取 |

## 参数文件

使用 `theta, par = fit.load_json("fit_joint.json")` 读取。代码先处理历史格式，再由 [fit.unpack](../fit.py) 还原物理量。读取启动指数请用 `par.eta`，直接按下标读容易混入其他类别的参数。

| layout 8 向量下标，从 0 起 | 含义 | 变换 |
|---|---|---|
| 0–1 | 两个池的需求尺度 χ、ψ | 指数 |
| 2–3 | 启动子与翻译阈值在对数尺度的标准差 | 指数 |
| 4–7 | 两个资源池分别对体积、倍性的弹性 | 原值 |
| 8–11 | 其他、线粒体、胞质核糖体、线粒体核糖体四类的启动子对数阈值中心 | 原值 |
| 12 | 两种阈值的相关系数 | tanh |
| 13 | 核糖体自竞争强度 κ | 指数 |
| 14 | 转录启动弹性 η | 原值 |
| 15–17 | 三种特定类别的启动子阈值分布宽度乘子 | 指数 |
| 18–19 | 组蛋白对 DNA 浓度的响应离散和共同放大时的偏移 | 原值 |
| 20–21 | mRNA、蛋白降解弹性的标准差 | 原值 |
| 22 | 两种降解弹性的相关系数 | tanh |

肝细胞损失是 35 项误差除以容差后的平方和。全局均值和标准差容差为 0.02，相关系数为 0.04，组均值为 0.05，组标准差为 0.03，分位数为 0.05。共同的 [fit.residuals](../fit.py) 负责优化与报告两处的权重。主解肝损失 4.4883 没有包含阻尼项及约束罚项。不要用它做卡方检验。

拟合时固定基因抽样种子 20261203 和误差种子 111。复核从种子 1000 开始。阻尼约束把 RPE-1 模拟斜率与 RPE-1 和酵母实测斜率的平均值比较，容差取两个实测斜率之差的绝对值。RPE-1 还提供降解先验。主解的蛋白降解弹性标准差取自参数扫描中的 0.14。该选择考虑了降解贡献的排序，不能再把排序当成独立检验。

## 单独运行各部分

```bash
python scorecard.py fit_joint.json
python rpe1_test.py fit_joint.json
python burst_test.py fit_joint.json
python rapamycin_test.py fit_joint.json 4
python ode_test.py fit_joint.json
python step_contributions.py fit_joint.json
```

部分命令会更新同名 JSON。可在独立目录的仓库副本里试验不同参数。默认读取仓库里的 `liver/hepatocyte_exponents.csv` 和 `data/`，用环境变量 `GD_DATA` 指定另一张肝细胞表，用 `GD_RPE1_OUT` 指定配套表目录。重新从论文 Excel 表提取数据还需要 openpyxl 和原始工作簿，常规复算无需此步。

- [scorecard.py](../scorecard.py) 同时保留两种逐基因阈值估计方法。最大似然和后验众数的 RMSE 分别约为 1.470 和 0.642。幻灯片使用误差较小的类别换算方法。多种方法都查看过同一批观测。
- [rpe1_test.py](../rpe1_test.py) 的 `predicted(..., occupancy_check=True)` 固定翻译占据率时，从 mRNA 体积斜率中减去蛋白降解的对数变化率。基因抽样、降解和转录保持不变。组蛋白没有对应的模型 mRNA 读数，在配对回归中排除。
- [burst_test.py](../burst_test.py) 分别按每个基因和重复对核体积取 12 个分位区间，再对箱内平均对数时长与平均对数体积做回归。ON 和 OFF 来自相同实验。合并回归的近似误差忽略相关性，汇报展示逐重复估计。启动弹性来自爆发积分强度斜率除以 ON 时长斜率后减 1。
- [rapamycin_test.py](../rapamycin_test.py) 按蛋白 entry 归属拆分面板。生长率为 1 时，生长指数和药物剂量不改变参照态，优化期间可复用两组未处理状态。48 小时数据只能约束两个资源池的生长弹性和基因响应离散分别与对数生长率变化的乘积。24 小时分析还要重新估计剂量。
- [ode_test.py](../ode_test.py) 将固定条件下的数值积分与稳态公式比较。联合解的最大对数偏差约为 1.28 × 10⁻⁶。这个检查只涉及数学实现，不能据此推断真实时间轨迹。

## 进一步检查拟合

[fit_local.json](../fit_local.json) 关闭阻尼项，仍受爆发范围和周转约束。[fit_joint_dilution.json](../fit_joint_dilution.json) 开启生长稀释，还将两种阻尼斜率分开标定，肝损失为 4.8425。两者的拟合条件有多处不同，不能把所有变化归因于单个机制。

```bash
python refit_dilution.py --check fit_joint_dilution.json
python damping_analysis.py fit_joint.json
python cross_axis_scan.py fit_joint.json
```

[refit_final.py](../refit_final.py) 用多个起点和有界 Powell 搜索重新优化，并写入 `refit_on_final_tail.json`。这一操作会更新保存的搜索记录，建议在副本中运行。设置 `REFIT_RESUME=1` 可沿用已有进度。历史扫描保存在 [damping_scan.json](../damping_scan.json)、[kl_walk.json](../kl_walk.json) 和 [pin_costs.json](../pin_costs.json)。重新搜索可能落到另一个局部极小值。汇报复算使用保存的联合解，不会自动采用新候选。
