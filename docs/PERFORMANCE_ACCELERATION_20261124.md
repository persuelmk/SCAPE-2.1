# SCAPE2 加速测试报告

软件目录：`/mnt/raid66/Personal_data/xiaruolan/workspace/07.APA/04_scape/scape2`

本次基于该目录已有的 SCAPE2 改写版本优化，保留其中原有的未提交修改。没有替换成旧版 SCAPE，也没有改变 APA 模型、筛选阈值、EM 收敛条件或定量定义。

## 实测性能

同一小鼠睾丸 chr1 的 42 个 region，summary 审计模式；使用同一服务器、Python 环境和输入文件。以下为 run_record.json 中的完整流程运行时间，包含首次运行开销；每种配置测量一次，并非多次重复的统计估计。

| 配置 | 核心数 | 时间 | 相对原版单核 |
|---|---:|---:|---:|
| 修改前 SCAPE2 | 1 | 157.92 秒 | 1.00× |
| 优化后 CPU | 1 | 87.32 秒 | 1.81× |
| 优化后 CPU | 4 | 35.37 秒 | 4.46× |
| 优化后 CPU/CUDA 混合 | 1 + RTX 3090 | 90.19 秒 | 1.75× |

四核的收益同时包含算法实现优化和并行核心增加。GPU 在这套实际数据上没有快于优化后的单核 CPU，因此 CPU 仍是默认和推荐方式。GPU 测试时显卡还承载其他进程，不能视为独占显卡条件的性能上限。结果不代表所有样本、数据规模或设备的性能。

## 主要改动

1. M-step 按连续内存顺序遍历 likelihood 数据，同时保留每个候选位置原有的分子累加顺序和 float64 Neumaier 求和。
2. summary E-step 仅计算需要的数组，利用 log-joint 缓存刷新当前分量，减少重复计算和临时数组；full 审计逻辑保留。
3. likelihood 平滑按内存布局调整遍历顺序，移除将数值赋回自身的 Python 全矩阵遍历。
4. 增加可选 CUDA 路径：GPU 使用 float64 筛选，接近最优的候选再由严格 CPU 内核复核；小任务留在 CPU，非有限值或显存不足回退 CPU。
5. 增加 `--device cpu|cuda` 和启动脚本。CPU 路径不要求安装 PyTorch；CUDA 当前要求 `--cores 1`。

## 科学结果验证

优化后的单核 CPU、四核 CPU 和混合 CUDA，均与修改前版本比较。9 张科学输出表逐字节一致，gzip 表解压后比较，run_summary.json 也一致：

- pas_candidates.tsv / pas_candidates_all.tsv
- r1_seed_audit.tsv
- molecule_assignments.tsv.gz / read_pas_assignments.tsv.gz
- region_qc.tsv
- cell_pas_counts.tsv.gz
- pas_quantification.tsv / pasite.csv.gz

共同得到：42 个 region、22 个 OK region、75 个 PAS、35,561 个分子和 63,385 条 reads。测试共 28 项，包括严格求和、GPU 近似筛选后的精确决策、并列候选以及 CPU 回退。

验证环境为服务器现有 `/mnt/data2/xiaruolan/anoconda/bin/python`（Python 3.13.9）；这不表示扩大项目 pyproject 中声明的 Python 支持范围。没有修改共享 Python 环境，缺失的测试依赖单独放在 performance_20261124/test_deps。

## 使用

在软件目录运行，沿用已有输入和其余参数，仅替换启动方式：

```bash
scripts/run_accelerated.sh quantify \
  --regions /absolute/path/regions.tsv \
  --bam-r1 /absolute/path/R1.bam \
  --bam-r2 /absolute/path/R2.bam \
  --out /absolute/path/new_output \
  --cores 4 --audit-level summary --device cpu
```

按服务器空闲 CPU 和内存选择核心数，不是核心数越大越好。输出使用新目录。

可选 CUDA：将末尾参数替换为 `--cores 1 --audit-level summary --device cuda`。CUDA 输出目录另有 gpu_metrics.json，记录 GPU 调用、上传和 CPU 回退等情况。当前测试集推荐 CPU 四核。

启动脚本默认使用上述服务器 Python，并允许用 SCAPE2_PYTHON 指定其他环境；BLAS/OMP 线程在未设置时默认为 1，以避免进程和线程过度叠加。

## 记录和备份

`performance_20261124/baseline_src/scape2/` 保存修改前完整源代码快照；`candidate_src/scape2/` 保存验证版本。部署前逐个核对被替换文件仍与基线相同。

同目录保存 panel_args.json、各配置的 run_record.json、外部计时 .time、日志以及 *.parity_exact.json。基线运行目录为 baseline_42_plain；最终配置分别为 candidate_cpu_p8_42、candidate_cpu4_p8_42、candidate_cuda_p8_42。

回退时仅将 baseline_src 中对应原文件复制回 src；本次新增 _mstep_cuda.py 和 scripts/run_accelerated.sh 可单独移除。不要使用整仓库 reset，以免丢失此前已有的修改。
