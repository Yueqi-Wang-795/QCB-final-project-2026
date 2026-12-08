一个细胞内动力学模型，转录机器池与核糖体池都是有限的，都被全基因组竞争消耗。它用 21 个参数拟合小鼠肝 2×2（体积与倍性）的 35 个聚合统计量，并在此基础上预测 RPE-1、酵母、爆发动力学、雷帕霉素响应和 ODE 轨迹。

方程、推导、全部结果与做不到的事见 [MODEL.md](MODEL.md)。

## 结果

| 检验 | 数据 | 模型 | 结论 |
|---|---|---|---|
| 小鼠肝 2×2（35 个聚合量） | 无 | 损失 5.5429，最大 z 1.27 | 拟合 |
| 体积与倍性交互项 | 0.3373 | 0.3380 | 样本外预测 |
| 逐基因跨轴外推 | 零模型 rmse 0.3381 / 相关 0.6403 | rmse 0.3419 / 相关 0.6705 | 样本外预测，rmse 输 1.1% |
| mRNA 到蛋白阻尼（RPE-1 G1） | 斜率 0.596 / 相关 0.941 / 离散比 0.634 | 0.586 / 0.891 / 0.658 | 样本外预测 |
| mRNA 到蛋白阻尼（酵母） | 0.571 / 0.643 / 0.889 | 0.590 / 0.891 / 0.663 | 样本外预测 |
| RAB7A 爆发 $\eta$ | 0.875 ± 0.089（三个重复 0.916 / 0.864 / 0.843） | 0.997 | 样本外预测，1.4σ |
| 雷帕霉素 48 h | 均值 −0.0308 / sd 0.2391 / 相关 +0.4621 / 斜率 +0.4437 | −0.0308 / 0.2621 / +0.4898 / +0.4106 | 样本外预测 |
| ODE 积分对闭式解 | 无 | 最大偏差 3.92e-06 | 实现检验 |
| 一致性单元测试 | 无 | 39 个全部通过 | 无 |

有四件事做不到，全部有单元测试钉住，见 MODEL.md 第 0 节与第 7.5 节，分别是 RPE-1 的 mRNA 体积斜率均值、蛋白体积响应离散的绝对尺度、峰度、核糖体那一类 $\delta$ 均值。另有一处协议盲区，模型 4n 体积响应均值 $-0.0976$ 对实测 $-0.00001$，它没有被任何目标约束，见 MODEL.md 第 8.3 节。

## 目录

```
MODEL.md                    完整文档，方程、数据、结果、做不到的事
README.md                   本文件

gdm.py                      模型核心，池求解、稳态、局部指数、噪声注入
dynamics.py                 ODE 积分器、已发表轨迹、爆发标度
targets.py                  肝 2×2 目标量与非循环噪声模型
fit.py                      目标函数、参数打包与解包、35 个拟合目标、参数边界
refine.py                   结构化种子加 Powell 局部精修（肝单独拟合）
fit_joint.py                肝与阻尼的联合拟合与权衡扫描，η 可钉
scorecard.py                肝拟合与预测总表、倍性放大、跨轴外推三种标定
cross_axis_scan.py          跨轴标定的收缩强度扫描
refit_means.py              把三个对比的高度加进目标函数的重拟合
refit_final.py              在最终噪声模型上重新优化三个解与整条权衡曲线
install_refit.py            把 refit_final.py 的结果写回三个参数文件
group_vs_genome.py          分类别与 P/V 零模型的对比
damping_analysis.py         阻尼通道分解与肝天花板
rpe1_test.py                RPE-1 与酵母样本外检验
burst_test.py               爆发动力学样本外检验
rapamycin_test.py           雷帕霉素样本外检验
ode_test.py                 ODE 数值积分检验
turnover_prior.py           降解弹性先验，来自 RPE-1 半衰期
dilution.py                 生长稀释通道，用实测 RPE-1 半衰期算 varrho_m 与 varrho_p
step_contributions.py       把 P/V 指数拆成六个步骤的贡献，与方差分析对照
mitorib_bound.py            线粒体核糖体类乘子下界的代价
starved_branch.py           关掉两道护栏后从交付解与饿死点重新优化
test_limits.py              一致性单元测试，共 39 个
extract_rpe1.py             从论文附表抽 RPE-1 数据
extract_rapamycin.py        从论文附表抽雷帕霉素数据

fit_joint.json              交付的联合解，η 自由，肝损失 5.5429，总损失 5.5481
fit_local.json              肝单独拟合，肝损失 4.8591（基准）
fit_joint_means.json        加上三个对比高度的重拟合，肝损失 11.2061，仅作对照
damping_scan.json           阻尼权衡曲线 13 行，每行带 theta，可直接重载复算
burst_band.json             五个爆发重复给出的 η 带 [0.7114, 1.1193]
refit_on_final_tail.json    refit_final.py 的完整记录，含肝目标函数对 η 的剖面
pin_costs.json              钉住单个参数的重新优化记录
starved_branch.json         两道护栏关掉后的两条分支
step_contributions.json     六个步骤的分类别均值、离散、方差份额
dilution.json               生长稀释通道开与关的全部预测

data/                       RPE-1、酵母、爆发、雷帕霉素的全部输入表
liver/hepatocyte_exponents.csv   小鼠肝 2×2 指数表（10 MB）

res*/                       阻尼扫描的原始输出，每目录一个 json 加一个 log
*_joint.log 与 *_joint.json  联合解跑出来的全部检验输出
*_local.log 与 *_local.json  肝单独解的对照输出
test_run.log                39 个单元测试的通过记录
```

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

# 第 8.3 节的对照重拟合，约 11 分钟
$PY refit_means.py fit_joint.json 4.0 3000 4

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
| 雷帕霉素 48 h 与 24 h 响应 | Zatulovskiy 等人 2022，Table 1 |

肝数据是唯一的标定集，其余全部作为样本外预测，不进任何目标函数。
