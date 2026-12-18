一个细胞内动力学模型，转录机器池与核糖体池都是有限的，都被全基因组竞争消耗。它用 23 个参数拟合小鼠肝 2×2（体积与倍性）的 35 个聚合统计量，联合目标还包含由 RPE-1 与酵母实测值共同定义的阻尼斜率，并在此基础上分析转录爆发、雷帕霉素响应和 ODE 轨迹。

方程、推导、全部结果与未闭合的问题见 [MODEL.md](MODEL.md)。

## 结果

| 检验 | 数据 | 模型 | 结论 |
|---|---|---|---|
| 小鼠肝 2×2（35 个聚合量） | 无 | 损失 4.4883，最大 z 0.97（48 次实现重算 1.10） | 拟合 |
| 体积与倍性交互项 | 0.3373 | 0.3363 | 样本外预测 |
| 倍性对体积响应的放大 | 4n/2n 离散比 1.192 | 1.030 | 样本外预测，方向对幅度六分之一 |
| 逐基因跨轴外推 | 零模型 rmse 0.3381 / 相关 0.6403 | rmse 0.3392 / 相关 0.6702 | 样本外预测，rmse 输 0.3% |
| mRNA 到蛋白阻尼（RPE-1 G1） | 斜率 0.596 / 相关 0.941 / 离散比 0.634 | 0.582 / 0.810 / 0.719 | 模型斜率进联合目标，目标中心为两数据集实测斜率均值；相关与离散比在带外 |
| mRNA 到蛋白阻尼（酵母） | 0.571 / 0.643 / 0.889 | 0.585 / 0.830 / 0.705 | 实测斜率参与构造平均目标，模型斜率未单独入目标；相关与离散比在带外 |
| ON 与 OFF 时长乘积的体积指数 | RAB7A +0.060，RHOA −0.267 | 按基因估计 | 留一重复 RMSE 0.048，固定零基线 0.179，见 [MODEL 第 5 节](MODEL.md) |
| 雷帕霉素 48 h（发表面板 2,225 蛋白） | 均值 −0.0257 / sd 0.2222 / 相关 +0.5279 / 斜率 +0.5094 | −0.0257 / 0.2584 / +0.5651 / +0.4641 | 三个可辨识组合的标定，均值命中 |
| 雷帕霉素 48 h（全表 4,038 蛋白） | −0.0308 / 0.2391 / +0.4621 / +0.4437 | −0.0257 / 0.2584 / +0.5651 / +0.4641 | 同一模型输出，不重拟合 |
| ODE 积分对闭式解 | 无 | 联合解最大偏差 1.77e-06，肝解 6.88e-06 | 实现检验 |
| 一致性单元测试 | 无 | 43 个全部通过 | 无 |

有五组问题没闭合，全部有单元测试钉住，见 MODEL.md 第 0 节与第 7.5 节，分别是 RPE-1 与酵母同口径的四个体积斜率均值、蛋白体积响应离散的绝对尺度、峰度、核糖体那一类 $\delta$ 均值、步骤贡献的幅度。这里既包括已证明的参数或结构限制，也包括当前解尚未拟合的缺口；两个蛋白均值未闭合，不表示已经证明所有参数都无法改善。另有两处缺口不是这一类。一处是协议盲区，模型 4n 体积响应均值 $-0.0952$ 对实测 $-0.00001$，它没有被任何目标约束，见 MODEL.md 第 8.3 节。一处是标定钉住的，倍性对体积响应的放大 1.030 对实测 1.192，把两个体积对比的离散加进目标函数重拟合只把它抬到 1.035 而肝损失涨到 5.1106，见 MODEL.md 第 3.4 节。

`fit_joint_dilution.json` 是开生长稀释后的可行替代解。RPE-1 与酵母阻尼斜率分别进目标、分别验收，12 次抽样给出 0.6090 与 0.5514，对实测 0.5960 与 0.5711；降解区间、爆发带、占据率、步骤顺序、协方差和保存字段一致性全部通过。它没有替换正式解：肝损失是 4.8425，高于正式解的 4.4883，倍性放大和跨轴 rmse 也略差；改善与退化的完整对照见 MODEL.md 第 1.8 节。

## 目录

```
MODEL.md                    完整方程、数据、结果、局限与文件清单

gdm.py / dynamics.py         双池模型、稳态与 ODE 积分
fit.py / fit_joint.py        肝目标、联合目标与阻尼权衡
refit_final.py              最终噪声模型上的重拟合与断点续跑
refit_means.py              三个对比高度的对照重拟合
refit_spread.py / amp_scan.py  体积响应离散的对照重拟合与放大扫描
refit_dilution.py           开稀释重拟合与独立交付检查
turnover_prior.py           降解先验、kd_sd 区间与实测协方差的统一数据来源

scorecard.py                肝拟合、交互项、跨轴外推与放大
rpe1_test.py                RPE-1 与酵母样本外检验
burst_test.py               爆发动力学检验
rapamycin_test.py / rapa_check.py  雷帕霉素检验与发表面板核对
ode_test.py                 ODE 对闭式稳态的实现检验
step_contributions.py       六个步骤的贡献与方差分析
kl_walk.py / install_turn.py  当前模型游走记录的份额复算与安装
test_limits.py              一致性单元测试

fit_joint.json              正式交付解
fit_joint_dilution.json     开稀释的可行替代解，不替换正式解
dilution_delivery_check.json  开稀释候选的七项独立验收报告
fit_local.json              肝单独拟合基准
fit_joint_means.json        对比高度对照解
fit_joint_spread.json       体积响应离散对照解
damping_scan.json           阻尼权衡曲线与完整参数向量
kl_walk.json                当前模型的 kl_sd 游走与完整参数向量
refit_on_final_tail.json    重拟合、续跑与参数剖面记录
pin_costs.json              钉住单个参数的重优化记录
starved_branch.json         关闭护栏的对照记录
step_contributions_joint.json  步骤分解全精度输出
dilution.json               稀释通道开与关的全精度输出

data/                       RPE-1、酵母、爆发与雷帕霉素输入表
liver/                      小鼠肝 2×2 指数表

amp_scan.log                已存向量与单参数扰动上的放大
rapa_check.log              发表面板与染色质类离散核对
test_run.log                单元测试记录
refit_smoke.log             空记录冒烟与快速重拟合
refit_reproduce.log         完整记录断点续跑
refit_selection.log         可行肝基准选择
install_reproduce.log       安装后的损失复核
public_walk_check.log       游走、步骤输出与公开候选复核
```

其余对照脚本与检验产物见 [MODEL.md](MODEL.md) 第 11 节。已有全精度 JSON 的四舍五入日志不重复发布；没有 JSON 对应物的科学输出和验证链日志继续保留。阻尼扫描每行的参数与损失都在 `damping_scan.json` 里，逐轮原始目录不随仓库分发。

## 复现

需要 Python 3.12、numpy、scipy、pandas。

```bash
PY=python
export PYTHONIOENCODING=utf-8

# 联合解的全部检验，每一条都在几秒到几分钟内跑完
$PY scorecard.py fit_joint.json
$PY rpe1_test.py fit_joint.json
$PY burst_test.py fit_joint.json
$PY rapamycin_test.py fit_joint.json 4
$PY rapa_check.py
$PY ode_test.py fit_joint.json
$PY damping_analysis.py fit_joint.json
$PY dilution.py fit_joint.json
$PY step_contributions.py fit_joint.json
$PY group_vs_genome.py
$PY cross_axis_scan.py fit_joint.json
$PY test_limits.py

# 肝单独拟合（基准）
$PY refine.py 3 3000
$PY scorecard.py fit_local.json
$PY rpe1_test.py fit_local.json
$PY burst_test.py fit_local.json
$PY rapamycin_test.py fit_local.json 4
$PY ode_test.py fit_local.json
$PY damping_analysis.py fit_local.json
$PY step_contributions.py fit_local.json

# 线粒体核糖体类乘子下界的代价，约 10 分钟
$PY mitorib_bound.py fit_joint.json

# 两道护栏的代价，约 15 分钟
$PY starved_branch.py fit_joint.json

# kl_sd 游走的步骤份额，以及把其中一行提升为交付解
$PY kl_walk.py
$PY install_turn.py <id>

# 第 8.3 节的对照重拟合，约 11 分钟
$PY refit_means.py fit_joint.json 4.0 3000 4

# 第 3.4 节的对照重拟合，约 8 分钟，以及倍性放大在全部存过向量上的扫描，约 20 秒
$PY refit_spread.py fit_joint.json 4.0 3000 4
$PY scorecard.py fit_joint_spread.json
$PY amp_scan.py

# 开稀释并施加交付约束的联合重拟合；第一条从正式解重新搜索，第二条复核已发布候选
$PY refit_dilution.py fit_joint.json 3000 4
$PY refit_dilution.py --check fit_joint_dilution.json

# 已发布开稀释候选的完整科学检验
$PY scorecard.py fit_joint_dilution.json
$PY rpe1_test.py fit_joint_dilution.json
$PY burst_test.py fit_joint_dilution.json
$PY rapamycin_test.py fit_joint_dilution.json 4
$PY damping_analysis.py fit_joint_dilution.json
$PY step_contributions.py fit_joint_dilution.json

# 三个解与整条权衡曲线在最终噪声模型上的重新优化，约 3 小时
$PY refit_final.py
$PY install_refit.py

# 阻尼权衡曲线（重计算，单权重 4 起点乘 8 轮约 1 到 2 小时）
$PY fit_joint.py fit_local.json 0.5,1,2,4,8,16 4000 bounded 4
```

数据路径默认指向仓库自带的 `liver/hepatocyte_exponents.csv` 与 `data/`，不需要额外配置。要换别的位置用环境变量 `GD_DATA` 和 `GD_RPE1_OUT` 指过去。

`fit_joint.py` 的参数依次是肝基准 json、权重列表、`maxfev`、是否加边界、起点数、播种 json、钉住的 η、每起点最多几轮 Powell 重启。省略后三个就是 η 自由的扫描。

## 数据来源

| 数据 | 来源 |
|---|---|
| 小鼠肝 2×2 蛋白指数 | `genome_dilution/data/processed/hepatocyte_exponents.csv` |
| RPE-1 mRNA 与蛋白体积斜率 | Cell Reports 2026（mmc7 与 mmc8） |
| RPE-1 半衰期 | Cell Reports 2026 |
| 酵母 mRNA 与蛋白体积斜率 | Lanz 2024 |
| RAB7A 与 RHOA 爆发动力学 | Cell Reports 2026（mmc7 与 mmc8） |
| 雷帕霉素 48 h 与 24 h 响应 | Zatulovskiy 等人 2022，Table 1，发表面板取自它的 Table 3 与 Table 4 的并集 |

肝数据是标定集。正式 `fit_joint` 只用 RPE-1 模型阻尼斜率，对两个数据集实测斜率的均值目标；开稀释重拟合才把 RPE-1 与酵母分别进目标、分别验收。雷帕霉素面板用三个可辨识组合单独标定，其余全部作为样本外预测。
