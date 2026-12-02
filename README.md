# 电力负荷预测工具

> 基于 Streamlit 的一站式电力负荷时间序列分析与预测可视化工具。集成 **ARIMA / SVM / LightGBM / LSTM** 四类模型，覆盖数据上传、列配置、时序诊断、预处理、共线性处理、模型训练评估与多模型对比的完整实验链路。

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![License](https://img.shields.io/badge/License-MIT-green)

> 本项目面向**探索、验证与小规模实验**，不是自动化生产预测平台。数据清洗策略、评估口径与部署环境仍需结合具体业务验证。

---

## 目录

- [界面预览](#界面预览)
- [快速开始](#快速开始)
- [使用流程](#使用流程)
- [核心能力](#核心能力)
- [项目结构](#项目结构)
- [实现细节与注意事项](#实现细节与注意事项)
- [数据集要求](#数据集要求)
- [常见问题 FAQ](#常见问题-faq)
- [扩展新模型](#扩展新模型)
- [后续优化方向](#后续优化方向)
- [许可证](#许可证)

---

## 界面预览

左侧固定「当前状态」面板会实时显示文件名、样本规模、预处理状态与可建模结果数量；顶部导航提示当前所处阶段：

`上传数据 → 数据诊断 → 预处理 → 共线性处理 → 建模预测 → 多模型对比`

<table>
<tr>
<td width="50%">
<b>① 上传数据</b><br/>
<img src="assets/1upload_data.png" alt="上传数据" width="100%"/>
</td>
<td width="50%">
<b>② 列配置与数据概览</b><br/>
<img src="assets/2upload_column_names.png" alt="列配置" width="100%"/>
</td>
</tr>
<tr>
<td width="50%">
<b>③ 诊断 - 完整性</b><br/>
<img src="assets/3.1integrity_diagnosis.png" alt="完整性诊断" width="100%"/>
</td>
<td width="50%">
<b>③ 诊断 - 异常值</b><br/>
<img src="assets/3.2outlier_diagnosis.png" alt="异常值诊断" width="100%"/>
</td>
</tr>
<tr>
<td width="50%">
<b>③ 诊断 - 一致性</b><br/>
<img src="assets/3.3consistency_diagnosis.png" alt="一致性诊断" width="100%"/>
</td>
<td width="50%">
<b>③ 诊断 - STL / 平稳性</b><br/>
<img src="assets/3.4STL.png" alt="STL 分解" width="100%"/>
</td>
</tr>
<tr>
<td colspan="2">
<b>③ 诊断 - 相关性 / VIF</b><br/>
<img src="assets/3.5correlation_test.png" alt="相关性热力图与 VIF" width="100%"/>
</td>
</tr>
<tr>
<td width="50%">
<b>④ 预处理 - 全局开关与缩放</b><br/>
<img src="assets/4.1data_processing.png" alt="预处理配置" width="100%"/>
</td>
<td width="50%">
<b>④ 预处理 - 逐列缺失策略</b><br/>
<img src="assets/4.2data_processing.png" alt="逐列缺失填充" width="100%"/>
</td>
</tr>
<tr>
<td width="50%">
<b>④ 预处理 - 执行结果</b><br/>
<img src="assets/4.3data_processing.png" alt="预处理结果" width="100%"/>
</td>
<td width="50%">
<b>⑤ 共线性处理</b><br/>
<img src="assets/5handling_collinearity.png" alt="共线性处理" width="100%"/>
</td>
</tr>
<tr>
<td width="50%">
<b>⑥ 模型配置与训练</b><br/>
<img src="assets/6.1model_prediction.png" alt="模型配置" width="100%"/>
</td>
<td width="50%">
<b>⑥ 预测曲线与残差</b><br/>
<img src="assets/6.2model_prediction.png" alt="预测结果" width="100%"/>
</td>
</tr>
<tr>
<td colspan="2">
<b>⑦ 多模型对比</b><br/>
<img src="assets/7multi_model_prediction.png" alt="多模型对比" width="100%"/>
</td>
</tr>
</table>

---

## 快速开始

建议使用 **Python 3.11**（当前开发环境为 3.11.9）。Windows PowerShell 下在项目根目录执行：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

若 PowerShell 禁止执行激活脚本，可直接调用虚拟环境解释器：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\streamlit.exe run app.py
```

启动后终端会输出本机访问地址（默认 `http://localhost:8501`）。

> `.venv/` 与运行时生成的 `outputs/` 已列入 `.gitignore`，不应提交虚拟环境、用户数据或运行产物。

---

## 使用流程

### 1. 上传数据

支持 `.csv` / `.xlsx` / `.xls`。CSV 会依次尝试 `UTF-8-SIG → GBK → UTF-8 → GB2312` 编码。上传成功后展示行列规模与数据预览，并自动尝试解析、排序时间列。

### 2. 列配置

指定**时间列**与**负荷列（预测目标）**，多选气象、节假日、工作时段等特征列。可勾选自动生成 `hour` / `weekday` / `month` 时间特征。页面下方「数据概览」会显示时间范围、自动识别的采样频次以及负荷序列走势。

### 3. 时序频次与数据诊断

点击「数据诊断」后，按五个标签页查看结果：

| 标签页 | 内容 |
| --- | --- |
| 完整性 | 样本点数、重复时间戳、缺失时刻、起始时间；逐列缺失数量与占比、前 20 个缺失时刻 |
| 异常值 | 3σ 异常点数量与负荷序列异常标记图 |
| 一致性 | 时间轴连续性、重复与空缺校验 |
| STL / 平稳性 | STL 分解（原始 / 趋势 / 季节 / 残差）与 ADF 平稳性检验 |
| 相关性 / VIF | Spearman 或 Pearson 相关系数、超过阈值的特征对、相关性热力图与 VIF 表 |

「高相关判定阈值」可调（默认 0.80）。**诊断不是强制步骤**，未诊断时可跳过共线性处理直接建模。

### 4. 数据预处理

- **全局预处理开关**：对所有列生效的操作（如特征标准化、负荷一阶差分、时区处理、异常处理）。
- **数值缩放**：Z-score（均值 0 / 方差 1）、Min-Max 或不缩放；可勾选是否将负荷列 `Load` 一并归一化。
- **按列缺失填充策略**：逐列选择插值、前向/后向填充、相似日同期、众数/中位数/均值、按时间戳重算或删除缺失行。
- 点击「执行预处理」后可预览结果、下载预处理 CSV 与运行日志。

运行日志会逐列记录补全数量、识别到的规则以及`已有值与重算结果不一致`的位置，便于回溯。

### 5. 共线性处理

自动检测高相关特征组（如 `Avg_Temperature` / `Max_Temperature` / `Min_Temperature`），并按组选择：

- **剔除冗余特征**
- **局部 PCA** 降维
- **不处理**

处理后提供「处理后 VIF」表复核，处理不阻塞后续建模。

### 6. 模型配置与训练

- 选择模型（ARIMA / SVM / LightGBM / LSTM）及对应超参数（如 SVM 的核函数、惩罚系数 `C`、`gamma`）。
- 设置训练集比例；切分方式支持**按比例切分**、**按整日界切分（不切断当天）**、**按指定时间点切分**，均按时间顺序、不随机打乱。
- 每个训练结果带编号与时间戳（如 `#02 SVM 14:18:10`），保存到本次会话并写入 `outputs/train_logs/`。
- 结果区展示指标卡（MAE / RMSE / MAPE / R²）、预测曲线与残差标签页、训练日志，并可下载该模型预测明细与当日训练日志。

### 7. 多模型对比

选择多个已训练结果，在同一张图叠加真实负荷与各模型预测曲线；下方结果表汇总各模型的指标、切分方式与归一化方式，并附 MAE / RMSE 误差对比柱状图。支持下载对比指标 CSV、清空全部模型结果。

---

## 核心能力

| 环节 | 能力 |
| --- | --- |
| 数据接入 | CSV（多编码回退）/ XLSX / XLS；时间列自动推测并排序 |
| 特征工程 | 手动勾选特征；自动生成 `hour`、`weekday`、`month`；可按时间戳重建季节、分钟、年内日、周末、节假日、工作日、工作时段等规则 |
| 质量诊断 | 时间连续性、重复时间戳、列缺失、负荷 3σ 异常、负荷负值、STL 分解、ADF 平稳性、相关性、VIF |
| 数据清洗 | 全局操作 + 逐列缺失策略 + 时间轴补全 + 特殊事件标记 + 负荷差分 |
| 共线性治理 | 高相关组识别、剔除冗余、局部 PCA、处理后 VIF 复核 |
| 建模评估 | ARIMA / SVM / LightGBM / LSTM；按时间切分；训练段拟合缩放器；MAE / MSE / RMSE / MAPE / R² |
| 结果管理 | 会话内多结果编号存储、图表对比、预测明细 / 指标 / 日志导出 |

---

## 项目结构

```text
load_pred_tool/
├── app.py                          # Streamlit 页面流程与交互编排
├── requirements.txt                # 依赖清单（含版本）
├── README.md                       # 说明文档
├── assets/                         # 界面截图（README 引用）
├── outputs/                        # 运行时任务日志与训练日志
└── src/
    ├── config/
    │   └── ui_config.py            # 时间格式、预处理选项、模型参数、切分配置
    ├── core/
    │   ├── metrics.py              # 回归指标
    │   └── utils.py                # 公共日志工具
    ├── data_processing/
    │   ├── data_check.py           # 完整性、异常、平稳性等诊断
    │   ├── corr_diagnose.py        # 相关性与 VIF 分析
    │   ├── preprocessor.py         # 缺失值、异常值、共线性处理
    │   └── time_feature_rebuild.py # 时间衍生特征识别与重建
    ├── models/
    │   ├── base_model.py           # 模型基类接口
    │   ├── arima_model.py
    │   ├── svm_model.py
    │   ├── lgb_model.py
    │   ├── lstm_model.py
    │   └── __init__.py             # 模型注册表 MODEL_MAP
    ├── services/
    │   ├── data_service.py         # 文件读取、时间解析、时间特征、频次工具
    │   └── training_service.py     # 切分、缩放、训练、预测、训练日志
    ├── ui/
    │   └── components.py           # 通用 UI 组件
    └── visualization/
        └── plots.py                # 预测、残差、训练损失等图表
```

`app.py` 负责组织页面与调用各层模块；训练、数据读取、通用 UI 与绘图已下沉到独立模块，但页面主体仍保留在入口文件中。

---

## 实现细节与注意事项

> 以下内容是使用前最需要知道的“坑位”，建议先读一遍再跑实验。

### 数据读取与时间特征

- 时间列可从常见列名推测，也可手动选择。上传预览阶段支持带秒/不带秒、斜杠分隔、纯日期、紧凑数字等多种格式。
- **时间格式限制**：预览与预处理使用的解析逻辑并不一致。预处理固定按 `%Y-%m-%d %H:%M:%S` 解析；其他在预览阶段能解析的格式可能在预处理时被丢弃，运行前请确认格式。
- 自动生成的时间特征只有 `hour`、`weekday`、`month`。需要季节性、分钟、年内日、周末、节假日、工作日、工作时段等规则时，使用逐列「根据时间戳重新计算填充」，并选择是否覆盖已有值。
- 节假日规则依赖用户填写的日期清单，不是内置的完整法定节假日历。

### 诊断与预处理

- 诊断中的负荷异常使用 **3σ**；预处理中的 IQR 异常操作基于**滚动窗口**，并把负荷小于零的值一并视为异常。二者是独立的检查/处理方法，诊断不会自动清洗数据。
- 预处理大致按以下顺序执行：解析、排序时间 → 按所选频次补全时间轴或去重 → 逐列缺失策略 → 全局缺失/异常处理、时区处理、负荷差分 → 写入任务日志。
- 界面上的「KNN 时序填充（气象）」**仅为 UI 命名**，底层并非 KNN，实际是居中滚动均值填充，序列首尾易产生缺失，请谨慎选用。
- 「局部 PCA」用于高相关特征组降维，**不建议与 ARIMA 一起使用**；当前 PCA 在预处理后的整段数据上拟合，而非仅训练段。

### 训练与评估

- 切分始终按时间顺序，不随机打乱；比例切分、整日界切分与指定时间切分均要求保留足够的训练与测试样本。
- 标准化/归一化只在最终训练段拟合，测试段沿用同一参数，避免测试统计量泄漏。负荷目标可单独选择是否缩放，指标在反变换回原始量纲后计算。
- **ARIMA** 仅使用负荷序列，不使用所选外生特征；评估优先采用滚动一步预测，逐步把真实测试负荷追加到状态中，滚动失败时退回多步外推。界面中的「未来外推步数」仅对 ARIMA 生效。
- **SVM / LightGBM** 使用特征列回归；**LSTM** 使用历史窗口，可配置网络结构、优化器、损失、学习率调度、验证集早停与多步分块输出。
- SVM、LightGBM 与单步 LSTM 的测试预测使用测试段真实特征，属于**基于已知测试特征的评估**，不等同于完全没有未来输入的递归多步预测。
- 指标含 MAE、MSE、RMSE、MAPE、R²；MAPE 计算排除真实值为 0 的样本，真实值全为 0 时返回 `NaN`。
- ARIMA 的未来外推结果已在服务层计算，但当前页面的展示与下载主要针对测试集，未来外推的单独展示/导出仍待完善。

### 数据留存

1. 预处理与模型结果主要保存在 Streamlit 会话状态中，**重置会话会清空**这些状态。
2. 日志与训练日志写入本地 `outputs/` 目录。

---

## 数据集要求

- **支持格式**：`.csv` / `.xlsx` / `.xls`
- **必填字段**：时间列、电力负荷目标列；气象等特征列为可选
- **时间格式**：`%Y-%m-%d %H:%M:%S`，例如 `2024-01-01 00:00:00`
- 预览阶段可兼容多种格式，但预处理阶段严格依赖上述格式。
- 本仓库**不附带原始数据集**，请自行准备负荷时序数据。

截图中示例数据为 15 分钟采样、`2018-01-01 ~ 2018-10-31`、共 29184 行 × 11 列，可作为数据格式参考。

---

## 常见问题 FAQ

**1. PowerShell 无法执行 `.ps1` 激活脚本，报错「因为在此系统上禁止运行脚本」**

以管理员身份打开 PowerShell，执行一次：

```powershell
Set-ExecutionPolicy RemoteSigned
```

输入 `Y` 确认后即可正常激活虚拟环境。

**2. 读取中文 CSV 乱码**

程序会自动尝试 `UTF-8-SIG / GBK / UTF-8 / GB2312`；仍乱码时，请把源文件另存为 UTF-8-SIG 编码。

**3. 端口被占用**

```powershell
streamlit run app.py --server.port 8502
```

**4. `outputs` 文件夹不存在**

首次运行会自动生成；如报错可手动新建空文件夹。

**5. 模型结果在切换页面后消失？**

结果存于 Streamlit 会话状态，刷新或重置会话即清空。需要长期保留请及时下载预测明细与指标 CSV。

---

## 扩展新模型

常规监督回归模型可按以下步骤接入：

1. 在 `src/models/` 新建实现并继承 `BaseModel`。
2. 实现 `fit(X_train, y_train)` 与 `predict(X_test)`；预测返回与输入测试样本对应的一维结果，构造函数接收参数字典。
3. 在 `src/models/__init__.py` 导入类并加入 `MODEL_MAP`。
4. 在 `src/config/ui_config.py` 的 `MODEL_PARAM_SPEC` 中增加界面名称与参数定义。
5. 在 `src/services/training_service.py` 的 `MODEL_KEY` 中补充界面名称到注册表键名的映射。
6. 若模型需要特殊输入窗口、滚动评估、未来特征或专属图表，须在训练服务与页面中显式实现——注册模型不会自动获得这些行为。
7. 用小型时间序列验证训练/预测形状、切分、缩放与反变换，并与现有模型的指标流程保持一致。

ARIMA 与 LSTM 在训练服务中有专门分支；一般回归模型通常可复用非 ARIMA 训练路径，但需确认数据形状与缩放方式适配。

---

## 后续优化方向

1. 完善 ARIMA 未来外推结果的可视化与下载，并明确预测所依赖的训练截止点。
2. 将体积较大的 `app.py` 页面主体继续拆分为上传/诊断/预处理/训练/对比等 UI 组件。
3. 把诊断与预处理中的宽泛异常处理替换为明确错误信息与日志；对高缺失、短序列、频次不规则、全空特征增加输入校验。
4. 引入模型持久化、结果版本记录、可复现实验配置与数据/模型规模限制，再考虑服务化部署。

---

## 许可证

MIT License，仅供学术研究学习使用，请勿直接用于生产业务。
