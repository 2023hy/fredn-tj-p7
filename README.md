# 基于 FreDN 的 TJ 母线七天负荷预测

深度学习课程设计。用过去七天的 15 分钟负荷预测未来七天，依次比较周重复与纯负荷 FreDN、日均温偏移校正、以及保留日均负荷的逐小时气温形状校正。仓库提供实验代码；TJ 课题数据、站点坐标、气象缓存、模型权重和逐点预测文件需另行准备。

| 模块 | 入口 |
| --- | --- |
| ETTh1 单时效复现 | [FreDN-ETTh1-Sweep.ipynb](notebooks/FreDN-ETTh1-Sweep.ipynb) |
| TJ 七天预测与周重复基线 | [FreDN-TJ-P7.ipynb](outputs/FreDN-TJ-P7.ipynb) |
| 2024 样本外基线与预报归档 | [oof.py](work/tj-opt/oof.py)、[fetch.py](work/tj-opt/fetch.py) |
| 远期误差分解与日均温消融 | [实验 Notebook](outputs/TJ-FreDN-气温消融/FreDN-TJ-误差分解与气温消融.ipynb) |
| 逐小时气温与日内曲线校正 | [实验 Notebook](outputs/TJ-逐小时气温与曲线校正/FreDN-TJ-逐小时气温与日内曲线校正.ipynb) |

## 环境

在仓库根目录创建 Python 环境。下列命令以 macOS 或 Linux 为例。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

ETTh1 使用公开数据。启动 `jupyter lab` 后打开 ETTh1 Notebook，用 Python 3 内核运行各单元格。Notebook 可从固定版本的 FreDN 作者仓库下载并校验 CSV，也接受 `FREDN_DATA_ROOT` 指定的本地数据目录。

## TJ 复现顺序

1. 将 `TJ_DATA_ROOT` 指向可访问的原始数据目录，目录内含 `load-TJ/` 和 `grid_weather-TJ/`。从仓库根目录设置下列环境变量并启动 Jupyter，运行 TJ 基线 Notebook，生成 `work/tj/result/`。
2. 生成 2024 年的样本外预测。按 `ljz, qls, tjz, xjz, xmjz` 顺序，将五站用于天气查询的纬度和经度分别以逗号分隔传给 `TJ_IFS_LATITUDES` 与 `TJ_IFS_LONGITUDES`。以相同的数据环境运行归档预报与日均温实验脚本。天气抓取访问 Open-Meteo 单次起报 API。
3. 在同一个环境中运行日均温消融或逐小时形状校正 Notebook，也可直接运行相应 Python 脚本。若使用已归档的原始气象响应，需要保留匹配的清单与缓存；逐小时入口会校验原始响应、日期和通道顺序。

```bash
export TJ_DATA_ROOT="/path/to/TJ-data"
export TJ_RUN_DIR="$PWD/work/tj/result"
jupyter lab

# 完成基线 Notebook 后，在设好 TJ_DATA_ROOT 和天气坐标的终端运行
python work/tj-opt/oof.py
python work/tj-opt/fetch.py
python work/tj-opt/compare.py
python "outputs/TJ-FreDN-气温消融/experiment.py"
python "outputs/TJ-逐小时气温与曲线校正/run_hourly.py"
```

代码使用 2024 年数据训练和选择校正强度，在 2025 年对照评估。D+1 为起报当天。独立时段验证尚未开展。

## 来源

- FreDN 论文：[An 等，AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/download/39042/43004)。
- 模型与 RevIN 源自 [An-z-d/FreDN](https://github.com/An-z-d/FreDN)，使用提交 `cc0b87c818a5ad96b2664957fc2cb1c1e518589d`。随附 [上游 MIT 许可证](LICENSE-FreDN.txt)。
- 气象来源：[Open-Meteo Single Runs API](https://open-meteo.com/en/docs/single-runs-api) 的 ECMWF IFS 2 m 气温预报。
