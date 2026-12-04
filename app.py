# -*- coding: utf-8 -*-
"""电力负荷预测工具 —— Streamlit 主程序

数据流：上传 → 列配置 → 诊断 → 预处理 → 共线性处理 → 建模 → 对比 → 导出

"""

from __future__ import annotations

import os
import time
from datetime import datetime

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from src.config.ui_config import (
    COL_FILL_OPTIONS,
    FREQ_LABELS,
    GLOBAL_PRE_OPTIONS,
    MODEL_PARAM_SPEC as UI_MODEL_PARAM_SPEC,
    SPLIT_MODE_LABELS,
)
from src.data_processing.corr_diagnose import calc_vif, diagnose_correlation
from src.data_processing.data_check import basic_check
from src.data_processing.preprocessor import handle_collinear, run_preprocess
from src.data_processing.time_feature_rebuild import RULE_LABELS, detect_time_feature_rule
from src.services.data_service import (
    add_time_features as service_add_time_features,
    guess_load_col as service_guess_load_col,
    guess_time_col as service_guess_time_col,
    infer_freq as service_infer_freq,
    normalize_time as service_normalize_time,
    read_table as service_read_table,
    to_bytes_csv as service_to_bytes_csv,
)
from src.services.training_service import (
    save_train_log as service_save_train_log,
    train_and_predict as service_train_and_predict,
)
from src.ui.components import render_metrics, show_error
from src.visualization.plots import (
    build_load_overview as service_build_load_overview,
    build_loss_fig as service_build_loss_fig,
    build_pred_fig as service_build_pred_fig,
    build_residual_fig as service_build_residual_fig,
)

st.set_page_config(page_title="电力负荷预测工具", layout="wide")

# 时间特征列名由 detect_time_feature_rule 自动识别（支持大小写、下划线、_True/_False 等写法）；
# 识别不到时可手动指定规则。


def init_state() -> None:
    defaults = {
        "df_raw": None,
        "file_sig": None,
        "file_name": None,
        "df_processed": None,
        "df_final": None,
        "feature_cols": [],
        "diag": None,
        "diag_ctx": None,
        "post_collinear_vif": None,
        "task_dir": None,
        "model_results": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def result_key(model_name: str, results: dict) -> str:
    index = len(results) + 1
    return f"#{index:02d} {model_name} {datetime.now():%H:%M:%S}"


# --------------------------------------------------------------------------------------
# 页面主体
# --------------------------------------------------------------------------------------
def main() -> None:
    init_state()

    st.title("电力负荷预测工具")
    st.caption("上传数据 → 数据诊断 → 预处理 → 共线性处理 → 建模预测 → 多模型对比")

    # ---------------- 侧边栏 ----------------
    with st.sidebar:
        st.header("当前状态")
        df_raw = st.session_state.df_raw
        if df_raw is None:
            st.info("尚未上传数据")
        else:
            st.write(f"文件：{st.session_state.file_name}")
            st.write(f"样本：{df_raw.shape[0]} 行 × {df_raw.shape[1]} 列")
            st.write(f"预处理：{'✅ 已完成' if st.session_state.df_processed is not None else '未执行'}")
            st.write(f"可建模结果：{len(st.session_state.model_results)} 个")
        st.divider()
        with st.expander("使用说明"):
            st.markdown(
                "1. **上传与列配置**：上传 CSV / XLSX / XLS，选择时间列、负荷列和影响因素；"
                "也可自动生成 hour、weekday、month 时间特征，并查看数据概览。\n"
                "2. **时序频次与数据诊断**：选择或自动识别采样频次，运行完整性、异常值、"
                "一致性、STL / 平稳性及相关性 / VIF 诊断。\n"
                "3. **数据预处理**：设置全局处理、逐列缺失值策略和时间特征重算规则；"
                "选择缩放方式后执行预处理，可下载处理结果和运行日志。缩放参数在训练阶段"
                "按训练段拟合，不会写回预处理数据。\n"
                "4. **共线性处理（可选）**：对诊断出的高相关特征组逐组选择保留、剔除冗余"
                "特征或局部 PCA，并可重新计算 VIF；没有诊断结果或无需处理时可直接继续。\n"
                "5. **模型配置与切分**：选择 ARIMA、SVM、LightGBM 或 LSTM 并设置参数；"
                "按比例、整日边界或指定时间点切分训练集和测试集。只有 ARIMA 支持未来外推。\n"
                "6. **训练与预测**：查看指标、预测曲线和残差；LSTM 还可查看训练过程。"
                "可下载预测明细和训练日志。测试评估使用测试时段已知特征，不等同于无未来"
                "特征输入的递归预测。\n"
                "7. **多模型对比**：选择已有训练结果，对比预测曲线和误差指标（按 RMSE 排序），"
                "并下载对比指标 CSV。\n\n"
                "更换数据会清空旧诊断和模型结果；点击「重置会话」可清空当前会话。"
            )
        if st.button("重置会话", width="stretch"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()

    # ---------------- 1. 上传 ----------------
    st.subheader("1. 上传数据文件")
    upload_file = st.file_uploader("支持 csv / xlsx / xls", type=["csv", "xlsx", "xls"])
    if upload_file is not None:
        sig = f"{upload_file.name}::{upload_file.size}"
        if st.session_state.file_sig != sig:
            try:
                df_new = service_read_table(upload_file.getvalue(), upload_file.name)
                if df_new.empty:
                    st.error("文件解析后为空，请检查内容")
                else:
                    st.session_state.df_raw = df_new
                    st.session_state.file_sig = sig
                    st.session_state.file_name = upload_file.name
                    # 换文件后清空下游结果，避免旧结果串台
                    st.session_state.df_processed = None
                    st.session_state.df_final = None
                    st.session_state.diag = None
                    st.session_state.diag_ctx = None
                    st.session_state["post_collinear_vif"] = None
                    st.session_state.model_results = {}
                    st.session_state.task_dir = None
                    st.success(f"文件上传成功：{upload_file.name}（{df_new.shape[0]} 行 × {df_new.shape[1]} 列）")
            except Exception as e:
                show_error("读取文件", e)
        if st.session_state.df_raw is not None:
            st.dataframe(st.session_state.df_raw.head(8), width="stretch")

    if st.session_state.df_raw is None:
        st.info("请先上传数据文件")
        st.stop()

    df_raw: pd.DataFrame = st.session_state.df_raw

    # ---------------- 2. 列配置 ----------------
    st.subheader("2. 列配置")
    all_cols = df_raw.columns.tolist()
    c1, c2 = st.columns(2)
    with c1:
        time_col = st.selectbox("时间列", options=all_cols, index=service_guess_time_col(all_cols))
    with c2:
        load_col = st.selectbox("负荷列（预测目标）", options=all_cols, index=service_guess_load_col(all_cols))

    default_feats = [c for c in ("temp", "humidity", "holiday", "weekday", "hour") if c in all_cols]
    feature_cols = st.multiselect("影响因素（特征列）", options=all_cols, default=default_feats,
                                help="数值型影响因素；若留空可勾选下方自动生成的时间特征")
    use_time_feature = st.checkbox("自动生成时间特征（hour / weekday / month）", value=not feature_cols)

    if time_col == load_col:
        st.error("时间列与负荷列不能是同一列")
        st.stop()

    # 预览：时间轴解析情况
    df_raw, nat_cnt = service_normalize_time(df_raw, time_col)
    if nat_cnt > 0:
        st.warning(f"时间列有 {nat_cnt} 条记录无法解析，已剔除")
    if df_raw.empty:
        st.error("时间列全部解析失败，请检查时间格式")
        st.stop()

    if use_time_feature:
        df_raw = service_add_time_features(df_raw, time_col)
        feature_cols = sorted(set(feature_cols) | {"hour", "weekday", "month"})

    with st.expander("数据概览"):
        st.write(f"时间范围：{df_raw[time_col].min()} ～ {df_raw[time_col].max()}")
        st.write(f"识别频次：{service_infer_freq(df_raw[time_col])}")
        fig_ov = service_build_load_overview(
            df_raw[time_col],
            pd.to_numeric(df_raw[load_col], errors="coerce"),
        )
        st.plotly_chart(fig_ov)

    # ---------------- 3. 频次与诊断 ----------------
    st.subheader("3. 时序频次与数据诊断")
    f1, f2 = st.columns([1, 2])
    with f1:
        freq_label = st.selectbox("频次", list(FREQ_LABELS.keys()), index=0,
                                    help="自动识别基于相邻时间点间隔中位数")
        manual_freq = FREQ_LABELS[freq_label]
    with f2:
        corr_threshold = st.slider("高相关判定阈值", 0.5, 0.99, 0.8, 0.01,
                                    help="影响诊断出的高相关特征组，共线性处理以其为依据")

    if st.button("数据诊断（完整性 / 异常 / STL / VIF）", type="primary"):
        try:
            with st.spinner("诊断中..."):
                res = basic_check(df_raw, time_col, load_col, feature_cols,
                                    user_freq=manual_freq, corr_threshold=corr_threshold)
            st.session_state.diag = res
            st.session_state.diag_ctx = {
                "time_col": time_col, "load_col": load_col,
                "feature_cols": list(feature_cols), "threshold": corr_threshold,
            }
            st.success("诊断完成")
        except Exception as e:
            show_error("数据诊断", e)

    diag = st.session_state.diag
    if diag is not None:
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["完整性", "异常值", "一致性", "STL / 平稳性", "相关性 / VIF"])
        with tab1:
            st.info(diag["integrity"]["freq_info"])
            stats = diag["integrity"]["stats"]
            kc = st.columns(4)
            kc[0].metric("样本点数", stats["total_points"])
            kc[1].metric("重复时间戳", stats["dup_time_cnt"])
            kc[2].metric("缺失时刻", stats["time_missing_cnt"])
            kc[3].metric("起始时间", str(stats["start_time"])[:10])
            miss_rows = []
            for col_name, info in diag["integrity"]["col_missing"].items():
                pos = diag["integrity"]["missing_positions"].get(col_name, [])
                miss_rows.append({"列名": col_name, "缺失数量": info["count"],
                                  "缺失占比(%)": round(info["count"] / max(stats["total_points"], 1) * 100, 2),
                                    "前20个缺失时刻": ", ".join(pos[:20])})
            st.dataframe(pd.DataFrame(miss_rows), width="stretch", hide_index=True)
            st.caption(diag["integrity"].get("warn_tip", ""))
            if stats["time_missing_cnt"] > 0:
                with st.expander("查看缺失时刻（前 20 个）"):
                    st.write(stats["time_missing_list"])
        with tab2:
            st.metric("3σ 异常点数", diag["outlier"]["stats"]["outlier_count"])
            st.caption(diag["outlier"]["warn_msg"])
            if diag["outlier"]["fig_outlier"] is not None:
                st.plotly_chart(diag["outlier"]["fig_outlier"])
        with tab3:
            if diag["consistency"]["warn"]:
                st.warning(diag["consistency"]["warn_msg"])
            else:
                st.success(diag["consistency"]["warn_msg"])
        with tab4:
            if diag["ts_stationary"]["fig_stl"] is not None:
                st.plotly_chart(diag["ts_stationary"]["fig_stl"])
            st.info(diag["ts_stationary"]["warn_msg"])
        with tab5:
            method = st.radio("相关系数方式", ["spearman", "pearson"], horizontal=True)
            if len(feature_cols) > 0:
                _, pairs = diagnose_correlation(df_raw, [load_col] + feature_cols,
                                                        threshold=corr_threshold, method=method)
                if pairs:
                    st.dataframe(pd.DataFrame(pairs), width="stretch", hide_index=True)
                else:
                    st.success("当前阈值下没有高相关特征对")
            if diag["collinear"]["fig_corr"] is not None:
                st.plotly_chart(diag["collinear"]["fig_corr"])
            vif_df = diag["collinear"]["vif_df"]
            if isinstance(vif_df, pd.DataFrame) and not vif_df.empty:
                st.dataframe(vif_df, width="stretch", hide_index=True)
            st.caption(diag["collinear"]["warn_msg"])
    else:
        st.caption("执行诊断后才会显示结果，共线性处理依赖此步骤产出的高相关特征组")

    # ---------------- 4. 预处理 ----------------
    st.subheader("4. 数据预处理")
    with st.expander("全局预处理开关", expanded=True):
        global_pre_list = st.multiselect(
            "勾选全局操作（对所有列生效）",
            GLOBAL_PRE_OPTIONS,
            default=["补全标准连续时间索引"],
        )
        st.caption("“特征标准化”只作用于特征列；ARIMA 场景请配合“负荷一阶差分”。")

    with st.expander("数值缩放（归一化）", expanded=True):
        scale_choice = st.selectbox(
            "数值缩放方式",
            ["Z-score 标准化（均值0 / 方差1）", "Min-Max 归一化（0~1）", "不做缩放（原始量纲）"],
            index=0,
            help="作用于特征列与负荷列；仅用训练段（时间序前段）统计量拟合，测试段与未来段沿用同一套参数。",
        )
        st.session_state["scaler_kind"] = {
            "Z-score 标准化（均值0 / 方差1）": "zscore",
            "Min-Max 归一化（0~1）": "minmax",
            "不做缩放（原始量纲）": "none",
        }[scale_choice]
        st.session_state["scale_load"] = st.checkbox(
            "负荷列 Load 一起归一化", value=True,
            help="勾选则负荷列也缩放（LSTM 等神经网络必须缩放）；取消则只缩放特征列，负荷保持原始量纲。")
        st.caption("归一化仅在建模阶段执行：根据最终训练/测试切分点只用训练段拟合缩放参数，"
                   "测试集沿用该参数，不会写回原始预处理数据。")

    with st.expander("按列缺失填充策略", expanded=True):
        all_proc_cols = [load_col] + feature_cols
        col_action: dict[str, str] = {}
        time_rule_map: dict[str, str] = {}
        n_cols = min(2, max(1, len(all_proc_cols)))
        grid = st.columns(n_cols)
        # 所有列都给“按时间重算”选项：换数据后列名不可预知，不靠白名单限制
        all_opts = COL_FILL_OPTIONS + ["根据时间戳重新计算填充"]
        rules = RULE_LABELS
        for i, c in enumerate(all_proc_cols):
            rule_auto, invert_auto = detect_time_feature_rule(c)
            default_idx = all_opts.index("线性时序插值")
            with grid[i % n_cols]:
                act = st.selectbox(f"【{c}】缺失处理", all_opts, index=default_idx, key=f"fill_{c}")
                col_action[c] = act
                if act == "根据时间戳重新计算填充":
                    if rule_auto:
                        note = f"已按列名识别规则：{rules[rule_auto]}" + ("（取反）" if invert_auto else "")
                        st.caption("· " + note)
                    else:
                        guessed = "is_holiday"
                        time_rule_map[c] = st.selectbox(
                            "该列对应的时间规则", list(rules.keys()),
                            index=list(rules.keys()).index(guessed),
                            format_func=lambda k: rules[k], key=f"rule_{c}",
                            help="列名无法自动识别，请手动指定按时间生成的值")
        st.caption("“根据时间戳重新计算填充”对所有列可用：能识别列名时自动套用规则"
                   "（如 holiday_True → 是否节假日），识别不到时在下方当场指定规则。")


    overwrite_tf = st.checkbox("时间特征重算时覆盖已有值（默认仅补缺失值，保留原始观测）",
                                value=False,
                                help="勾选后整列按时间重新计算；不勾选则只填 NaN，已有值不动")

    holiday_text = st.text_input("节假日（逗号分隔，YYYY-MM-DD），用于工作日特征", value="")
    holiday_set = {d.strip() for d in holiday_text.split(",") if d.strip()}

    # 全局选项以“列名 = 动作”的形式传给底层
    for g in global_pre_list:
        col_action[g] = g

    if st.button("执行预处理", type="primary"):
        try:
            if st.session_state.task_dir is None:
                st.session_state.task_dir = os.path.join("outputs", f"task_{datetime.now():%Y%m%d_%H%M%S}")
            task_dir = st.session_state.task_dir
            os.makedirs(task_dir, exist_ok=True)
            with st.spinner("预处理运行中..."):
                df_processed = run_preprocess(
                    df_raw=df_raw, time_col=time_col, load_col=load_col,
                    feature_cols=feature_cols, col_action=col_action,
                    holiday_set=holiday_set, task_dir=task_dir, manual_freq=manual_freq,
                    time_feature_rules=time_rule_map, overwrite_time_feature=overwrite_tf,
                )
            kind = st.session_state.get("scaler_kind", "zscore")
            st.session_state["pre_scale"] = None
            st.session_state["scale_log"] = (
                "归一化将在训练阶段按最终切分点执行"
                if kind != "none"
                else "未做归一化（未选择缩放方式）"
            )

            st.session_state.df_processed = df_processed
            st.session_state.df_final = df_processed.copy()
            st.session_state["post_collinear_vif"] = None
            st.session_state.feature_cols = [c for c in feature_cols if c in df_processed.columns]
            if "is_special_event" in df_processed.columns and "is_special_event" not in st.session_state.feature_cols:
                st.session_state.feature_cols.append("is_special_event")
            st.success(f"预处理完成：{len(df_processed)} 行 × {df_processed.shape[1]} 列"
                       f"　|　{st.session_state.get('scale_log', '')}")
        except Exception as e:
            show_error("预处理", e)

    df_processed = st.session_state.df_processed
    if df_processed is not None:
        if st.session_state.get("scale_log"):
            st.info(st.session_state["scale_log"])
        st.dataframe(df_processed.head(10), width="stretch")
        b1, b2 = st.columns(2)
        b1.download_button("下载预处理结果 CSV", data=service_to_bytes_csv(df_processed),
                            file_name=f"processed_{datetime.now():%Y%m%d_%H%M}.csv", mime="text/csv",
                            width="stretch")
        log_path = os.path.join(st.session_state.task_dir or "", "run.log")
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8") as f:
                b2.download_button("下载运行日志", data=f.read().encode("utf-8"),
                                    file_name="preprocess_run.log", mime="text/plain",
                                    width="stretch")
            with st.expander("查看运行日志"):
                with open(log_path, "r", encoding="utf-8") as f:
                    st.code(f.read(), language="text")
    else:
        st.info("请先执行预处理，再往下做共线性处理与建模")
        st.stop()

    # ---------------- 5. 共线性处理 ----------------
    st.subheader("5. 共线性处理")
    diag_ok = st.session_state.diag is not None
    if not diag_ok:
        st.caption("未执行数据诊断，跳过共线性处理，直接使用预处理结果建模")
        st.session_state.df_final = df_processed
        st.session_state["colli_methods"] = []
        df_final = df_processed
    else:
        # 诊断时使用的是负荷列 + 特征列，分组里可能含负荷列，必须剔除后再处理
        groups = st.session_state.diag["collinear"].get("corr_feature_groups", [])
        feat_groups = []
        for g in groups:
            g2 = [c for c in g if c != load_col and c in df_processed.columns]
            if len(g2) >= 2:
                feat_groups.append(g2)

        colli_methods = []
        if feat_groups:
            st.warning(f"检测到 {len(feat_groups)} 组高相关特征：{feat_groups}")
            method_options = ["不处理", "剔除冗余特征", "局部PCA"]
            for i, group in enumerate(feat_groups):
                group_label = "、".join(group)
                colli_methods.append(st.selectbox(
                    f"特征组 {i + 1}（{group_label}）处理方式",
                    method_options,
                    key=f"colli_method_{i}_{'_'.join(group)}",
                    help="可对每组单独选择处理方式；选择“不处理”会保留该组原特征。",
                ))
            if "局部PCA" in colli_methods:
                st.caption("PCA 后特征是线性组合，适合 SVM / LSTM / 线性模型，不建议配合 ARIMA。")
        else:
            st.success("未检测到高相关特征组")
            st.caption("无需应用共线性处理，可直接使用预处理结果进行模型训练与预测。")

        st.session_state["colli_methods"] = colli_methods
        if st.button("应用共线性处理", type="primary", disabled=not feat_groups):
            try:
                st.session_state["post_collinear_vif"] = None
                with st.spinner("处理中..."):
                    df_new = df_processed.copy()
                    logs = []
                    for group, method in zip(feat_groups, colli_methods):
                        if method == "不处理":
                            logs.append(f"特征组 {group}：保留原特征，不做处理")
                            continue
                        df_new, log = handle_collinear(df_new, [group], method=method)
                        if log:
                            logs.append(log.rstrip())
                st.session_state.df_final = df_new
                feats_after = [c for c in df_new.columns
                                if c not in (time_col, load_col)
                                and pd.to_numeric(df_new[c], errors="coerce").notna().any()]
                st.session_state.feature_cols = feats_after
                if logs:
                    st.info("\n".join(logs))
                st.success(f"共线性处理完成，当前特征：{feats_after}")
            except Exception as e:
                show_error("共线性处理", e)

        df_final = st.session_state.df_final if st.session_state.df_final is not None else df_processed
        if st.session_state.df_final is not None:
            st.dataframe(df_final.head(8), width="stretch")
            feats = [c for c in st.session_state.feature_cols if c in df_final.columns]
            if feats:
                if st.button("计算处理后 VIF", key="calculate_post_collinearity_vif"):
                    try:
                        with st.spinner("正在计算处理后 VIF..."):
                            vif_now = calc_vif(df_final, feats)
                        if vif_now.empty:
                            st.warning("未能计算处理后 VIF，请检查有效样本和特征数据。")
                            st.session_state["post_collinear_vif"] = None
                        else:
                            st.session_state["post_collinear_vif"] = vif_now
                    except Exception as e:
                        show_error("计算处理后 VIF", e)
                vif_now = st.session_state.get("post_collinear_vif")
                if isinstance(vif_now, pd.DataFrame) and not vif_now.empty:
                    st.markdown("##### 处理后 VIF")
                    st.dataframe(vif_now, width="stretch", hide_index=True)

    df_final = st.session_state.df_final if st.session_state.df_final is not None else df_processed
    feats_now = [c for c in st.session_state.feature_cols if c in df_final.columns]

    # ---------------- 6. 建模 ----------------
    st.subheader("6. 模型配置与训练")
    model_name = st.selectbox("模型", list(UI_MODEL_PARAM_SPEC.keys()))
    if "局部PCA" in st.session_state.get("colli_methods", []) and model_name == "ARIMA":
        st.error("PCA 主成分不适合 ARIMA，请更换模型或切换共线性处理方式")

    spec = UI_MODEL_PARAM_SPEC[model_name]
    params = {}
    param_cols = st.columns(min(len(spec), 4))
    for i, s in enumerate(spec):
        with param_cols[i % len(param_cols)]:
            if s["kind"] == "bool":
                params[s["key"]] = bool(st.checkbox(s["label"], value=bool(s["default"]), help=s.get("help")))
            elif s["kind"] == "select":
                params[s["key"]] = st.selectbox(s["label"], s["options"], index=s["options"].index(s["default"]),
                                                help=s.get("help"))
            elif s["kind"] == "int":
                params[s["key"]] = int(st.number_input(
                    s["label"], min_value=int(s["min_v"]), max_value=int(s["max_v"]),
                    value=int(s["default"]), step=int(s["step"]), help=s.get("help")))
            else:
                params[s["key"]] = float(st.number_input(
                    s["label"], min_value=float(s["min_v"]), max_value=float(s["max_v"]),
                    value=float(s["default"]), step=float(s["step"]), format=s.get("fmt", "%.4f"),
                    help=s.get("help")))

    if model_name == "LSTM" and int(params.get("num_layers", 1)) > 1:
        n_layers = int(params["num_layers"])
        with st.expander(f"逐层隐藏维度（{n_layers} 层）", expanded=False):
            custom = st.checkbox("逐层自定义隐藏维度", value=False,
                                 help="默认所有层同宽（= 上方的“隐藏层维度”）；堆叠 LSTM 常让宽度逐层递减，如 128→64")
            if custom:
                size_cols = st.columns(min(n_layers, 4))
                sizes = []
                for i in range(n_layers):
                    with size_cols[i % len(size_cols)]:
                        sizes.append(int(st.number_input(
                            f"第 {i + 1} 层维度", min_value=8, max_value=512,
                            value=int(params.get("hidden_size", 64)), step=8,
                            key=f"lstm_h_{i}")))
                params["hidden_sizes"] = sizes
                st.caption("逐层维度：" + " → ".join(str(x) for x in sizes))
            else:
                st.caption(f"当前等宽：{[int(params.get('hidden_size', 64))] * n_layers}")

    if model_name == "LSTM":
        if params.get("optimizer") == "SGD" and params.get("lr", 1.0) < 0.01:
            st.warning("SGD 在 0.001 量级学习率下 30 轮基本不收敛（实测 R²≈0），"
                       "建议学习率 ≥0.02，或改用 Adam / AdamW。")
        if int(params.get("out_steps", 1)) > 1:
            st.caption(f"多步预测：每 {params['out_steps']} 步为一组，用块起点之前的真实历史窗口"
                       f"一次性输出 {params['out_steps']} 步；温度等非时间类外生特征按最后已知值延续。")
        if st.session_state.get("scaler_kind", "zscore") == "none":
            st.warning("当前选择“不做缩放”：LSTM 的激活与梯度按百级负荷量纲计算容易不收敛，"
                       "SVM 的 RBF 核尺度也会失衡，建议至少使用 Z-score。")
        if int(params.get("num_layers", 1)) > 1 and float(params.get("dropout", 0)) == 0:
            st.caption("堆叠 LSTM 层间已自动启用 dropout，建议整体 dropout 取 0.1~0.2 抑制过拟合。")

    c3, c4 = st.columns(2)
    with c3:
        train_ratio = st.slider("训练集比例（按时间顺序切分）", 0.5, 0.95, 0.8, 0.01)
        # 供下次“执行预处理”做归一化时对齐训练段长度
        st.session_state["train_ratio_last"] = float(train_ratio)
    with c4:
        if model_name == "ARIMA":
            forecast_len = st.number_input("未来外推步数", min_value=0, max_value=720, value=24, step=1)
        else:
            forecast_len = 0
            st.number_input("未来外推步数（仅 ARIMA 支持）", min_value=0, max_value=0, value=0,
                            disabled=True, help="树模型 / SVM / LSTM 缺少未来特征值，暂不做外推")

    split_label = st.radio("训练/测试切分方式", list(SPLIT_MODE_LABELS.values()),
                           horizontal=True, key="split_label")
    split_mode = {v: k for k, v in SPLIT_MODE_LABELS.items()}[split_label]
    split_time = None
    if split_mode == "day":
        st.caption("切点 = 按比例算出的位置，再下移到最近的日界（当天第一条记录），"
                   "保证测试段从完整的一天开始，不会出现半天训练、半天测试。")
    elif split_mode == "time":
        dcols = st.columns(2)
        with dcols[0]:
            split_date = st.date_input("切分日期（该时间及之后进入测试段）", value=None)
        with dcols[1]:
            split_hour = st.selectbox("切分小时", list(range(24)), index=0)
        if split_date is None:
            st.caption("请选择切分日期；不选则按比例切分。")
        else:
            split_time = pd.Timestamp(split_date) + pd.Timedelta(hours=int(split_hour))

    if st.button("训练并预测", type="primary"):
        prog_bar = st.progress(0, text="正在准备训练数据...")
        live_info = st.empty()
        live_chart = st.empty()
        live = {"t0": time.time(), "step": 0, "drawn": -1,
                "step_x": [], "train": [], "val": [],
                "draw_every": max(3, int(params.get("epochs", 30)) // 8)}
        try:

            def _on_epoch(ev):
                phase = ev.get("phase", "train")
                e, total = int(ev.get("epoch", 0)), max(1, int(ev.get("total", 1)))
                if phase == "val":
                    frac, label = 0.7 * e / total, "阶段一 · 验证集选轮次"
                elif phase == "refit":
                    frac, label = 0.7 + 0.3 * e / total, "阶段二 · 按最优轮次重训"
                else:
                    frac, label = e / total, "训练中"
                elapsed = time.time() - live["t0"]
                eta = elapsed / max(e, 1) * (total - e)
                prog_bar.progress(min(1.0, float(frac)), text=f"{label}：第 {e} / {total} 轮")

                v, best = ev.get("val_loss"), ev.get("best_val")
                live_info.markdown(
                    f"第 **{e}/{total}** 轮 ｜ 训练损失 **{ev.get('train_loss', 0):.4f}** ｜ "
                    f"验证损失 **{'—' if v is None else format(v, '.4f')}** ｜ "
                    f"最优验证 **{'—' if best is None else format(best, '.4f')}**"
                    f"（第 {ev.get('best_epoch', 0)} 轮）｜ lr {ev.get('lr', 0):.2e} ｜ "
                    f"已用 {elapsed:.0f}s" + (f"，预计还需 {eta:.0f}s" if eta > 0 else "")
                )

                live["step"] += 1
                live["step_x"].append(live["step"])
                live["train"].append(ev.get("train_loss"))
                live["val"].append(v)
                if live["step"] - live["drawn"] >= live["draw_every"]:
                    live["drawn"] = live["step"]
                    fig_live = go.Figure()
                    fig_live.add_trace(go.Scatter(x=live["step_x"], y=live["train"],
                                                  mode="lines+markers", name="训练损失",
                                                  line=dict(color="#8BC8EA", width=2),
                                                  marker=dict(size=4)))
                    val_x = [x for x, y in zip(live["step_x"], live["val"]) if y is not None]
                    val_y = [y for y in live["val"] if y is not None]
                    if val_x:
                        fig_live.add_trace(go.Scatter(x=val_x, y=val_y, mode="lines+markers",
                                                      name="验证损失",
                                                      line=dict(color="#F2C14E", width=2),
                                                      marker=dict(size=4)))
                    fig_live.update_layout(height=240, hovermode="x unified",
                                           margin=dict(l=10, r=10, t=24, b=10),
                                           legend=dict(orientation="h", y=1.12, x=0))
                    fig_live.update_xaxes(title_text="累计训练轮次")
                    fig_live.update_yaxes(title_text="损失")
                    live_chart.plotly_chart(fig_live, width="stretch")

            with st.spinner(f"{model_name} 训练中..."):
                res = service_train_and_predict(model_name, params, df_final, time_col, load_col,
                                        feats_now, train_ratio, forecast_len,
                                        scaler_kind=st.session_state.get("scaler_kind", "zscore"),
                                        load_scaled=st.session_state.get("scale_load", True),
                                        split_mode=split_mode, split_time=split_time,
                                        progress_cb=_on_epoch if model_name == "LSTM" else None)
            elapsed = time.time() - live["t0"]
            res["train_cost"] = round(elapsed, 1)
            prog_bar.progress(1.0, text=f"训练完成，用时 {elapsed:.0f}s")
            live_chart.empty()  # 逐轮迷你曲线在下方“训练过程”页签有完整版本，避免重复
            live_info.markdown(
                f"训练结束：共推送 {live['step']} 条逐轮记录，用时 {elapsed:.0f}s"
                f"｜最终 MAE={res['metrics']['MAE']:.4f} R²={res['metrics']['R2']:.4f}"
            )
            res["log_path"] = service_save_train_log(res)
            key = result_key(model_name, st.session_state.model_results)
            st.session_state.model_results[key] = res
            st.success(f"{model_name} 训练完成，结果已保存为 {key}"
                       + (f"，训练日志已写入 {res['log_path']}" if res.get("log_path") else ""))
        except Exception as e:
            prog_bar.empty()
            show_error("模型训练", e)

    results = st.session_state.model_results
    if results:
        last_key = list(results.keys())[-1]
        last = results[last_key]
        st.markdown(f"##### 最新结果：{last_key}")
        st.caption(f"评估口径：{last.get('eval_mode', '')}"
                    f"｜归一化：{last.get('scaler', '未记录')}"
                    f"｜切分：{last.get('split_note', '按比例切分')}"
                    f"｜训练 {last.get('n_train', 0)} / 测试 {len(last['y_true'])} 条")
        render_metrics(last["metrics"])
        info = last.get("train_info")
        tab_names = ["预测曲线", "残差"] + (["训练过程"] if info else [])
        tabs = st.tabs(tab_names)
        with tabs[0]:
            st.plotly_chart(service_build_pred_fig(last))
        with tabs[1]:
            st.plotly_chart(service_build_residual_fig(last))
        if info:
            with tabs[2]:
                state = "已提前停止（验证损失连续无改善）" if info["early_stopped"] else "跑满设定轮数"
                refit = ("已按最优轮次在全量训练窗口重训" if info.get("refit_full")
                        else "未重训，直接使用验证最优权重")
                st.info(
                    f"阶段一训练 {info['trained_epochs']} 轮（{state}）｜最优轮次 {info['best_epoch']}"
                    f"｜验证集 {info['n_val_samples']} 条序列，阶段一训练 {info['n_train_samples']} 条"
                    f"｜{refit}（{info.get('final_epochs', 0)} 轮）"
                    f"｜训练总耗时 {last.get('train_cost', 0)}s"
                )
                st.caption(
                    f"结构：{info['num_layers']} 层 LSTM"
                    f"（维度 {'→'.join(str(h) for h in info.get('hidden_sizes', []))}）"
                    f"{'（双向）' if info['bidirectional'] else ''}"
                    f"｜优化器 {info['optimizer']}｜损失 {info['loss_scale']}"
                    f"｜学习率调度 {info['lr_scheduler']}｜预测输出步数 {info['out_steps']}"
                )
                st.plotly_chart(service_build_loss_fig(info))
                with st.expander("逐轮损失明细（逐轮记录，可下载）", expanded=False):
                    h = info.get("history") or {}
                    hist_df = pd.DataFrame({
                        "轮次": h.get("epoch", []),
                        "训练损失": h.get("train_loss", []),
                        "验证损失": h.get("val_loss", []),
                        "学习率": h.get("lr", []),
                    })
                    st.dataframe(hist_df, width="stretch", hide_index=True)
                    st.download_button("下载逐轮损失 CSV", data=service_to_bytes_csv(hist_df),
                                       file_name=f"loss_curve_{last['model']}_"
                                                 f"{datetime.now():%Y%m%d_%H%M}.csv",
                                       mime="text/csv", key=f"dl_hist_{last_key}")
        pred_df = pd.DataFrame({time_col: last["time"], "真实值": last["y_true"], "预测值": last["y_pred"]})
        pred_df["残差"] = pred_df["真实值"] - pred_df["预测值"]
        st.download_button("下载该模型预测明细", data=service_to_bytes_csv(pred_df),
                            file_name=f"pred_{last['model']}_{datetime.now():%Y%m%d_%H%M}.csv",
                            mime="text/csv")

        with st.expander("模型训练日志", expanded=False):
            st.code(last.get("log", "无日志"), language="text")
            if last.get("log_path") and os.path.exists(last["log_path"]):
                with open(last["log_path"], "r", encoding="utf-8") as f:
                    st.download_button("下载当日训练日志", data=f.read().encode("utf-8"),
                                       file_name=os.path.basename(last["log_path"]),
                                       mime="text/plain",
                                       help="同一工作目录下所有训练记录按天追加，便于横向对比")

    # ---------------- 7. 多模型对比 ----------------
    st.subheader("7. 多模型对比")
    if not results:
        st.caption("暂无训练结果，训练完成后可在此对比")
    else:
        keys = list(results.keys())
        picked = st.multiselect("选择对比结果", keys, default=keys[-len(keys):])
        if picked:
            fig_cmp = go.Figure()
            base = results[picked[0]]
            fig_cmp.add_trace(go.Scatter(x=base["time"], y=base["y_true"], name="真实负荷",
                                        line=dict(color="#1f4e79", width=2)))
            for k in picked:
                fig_cmp.add_trace(go.Scatter(x=results[k]["time"], y=results[k]["y_pred"], name=k))
            fig_cmp.update_layout(title="多模型预测对比", height=430, hovermode="x unified",
                                margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig_cmp)

            metric_rows = []
            for k in picked:
                row = {"结果": k, "模型": results[k]["model"]}
                row.update(results[k]["metrics"])
                row["切分"] = results[k].get("split_note", "")
                row["归一化"] = results[k].get("scaler", "")
                metric_rows.append(row)
            m_df = pd.DataFrame(metric_rows).sort_values("RMSE")
            st.dataframe(m_df, width="stretch", hide_index=True)

            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(x=m_df["结果"], y=m_df["MAE"], name="MAE", marker_color="#4c78a8"))
            fig_bar.add_trace(go.Bar(x=m_df["结果"], y=m_df["RMSE"], name="RMSE", marker_color="#f58518"))
            fig_bar.update_layout(title="误差指标对比（越小越好）", barmode="group", height=320,
                                margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig_bar)

            st.download_button("下载对比指标 CSV", data=service_to_bytes_csv(m_df),
                                file_name=f"metrics_{datetime.now():%Y%m%d_%H%M}.csv", mime="text/csv")

        if st.button("清空全部模型结果"):
            st.session_state.model_results = {}
            st.rerun()


if __name__ == "__main__":
    main()
