import altair as alt
import json
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import time
from typing import Any, Dict, List, Tuple, Union

from app.data_prep import prepare_datasets
from app.model_training import (
    RecommendationModel,
    PropensityModel,
    describe_feature,
    top_feature_contributions,
    train_propensity_model,
    train_recommendation_model,
)


st.set_page_config(page_title="零售贷款智能运营演示", page_icon="🧠", layout="wide")

DATASET_STATE_KEY = "datasets"
PIPELINE_STEP_KEY = "pipeline_step"
PAGE_SIZE = 20


def _render_training_steps(steps):
    if not steps:
        st.info("暂无训练过程说明。")
        return
    for idx, step in enumerate(steps, start=1):
        title = step.get("title", f"步骤 {idx}")
        detail = step.get("detail", "")
        st.markdown(f"{idx}. **{title}**：{detail}")


def _render_training_step_bar(step_text: str, step_num: int, total_steps: int, placeholder: st.delta_generator.DeltaGenerator) -> None:
    """渲染单个训练步骤的蓝色横条"""
    html = f"""
    <div style="
        margin-bottom: 12px;
        padding: 14px 20px;
        border-radius: 10px;
        border-left: 5px solid #4facfe;
        background: linear-gradient(120deg, #f6f9ff 0%, #eef3ff 100%);
        box-shadow: 0 3px 10px rgba(79,172,254,0.12);
        font-size: 14px;
        color: #1f2a53;
        font-weight: 600;
        animation: slideIn 0.4s ease-out;
    ">
        <span style="color: #4facfe; margin-right: 8px;">步骤 {step_num}/{total_steps}</span>
        {step_text}
    </div>
    <style>
        @keyframes slideIn {{
            from {{
                opacity: 0;
                transform: translateX(-10px);
            }}
            to {{
                opacity: 1;
                transform: translateX(0);
            }}
        }}
    </style>
    """
    placeholder.markdown(html, unsafe_allow_html=True)


def render_stepper(current_step: int) -> None:
    steps = [
        {"number": 1, "title": "数据管理与查看"},
        {"number": 2, "title": "模型训练"},
        {"number": 3, "title": "模型演示"},
    ]

    num_steps = len(steps)
    connector_width = 0
    if current_step > 1:
        connector_width = round((current_step - 1) * 100 / (num_steps - 1), 2)

    steps_html = ""
    for step in steps:
        if step["number"] < current_step:
            circle_class = "completed"
            title_class = "completed"
            display_text = "✓"
        elif step["number"] == current_step:
            circle_class = "active"
            title_class = "active"
            display_text = str(step["number"])
        else:
            circle_class = "pending"
            title_class = "pending"
            display_text = str(step["number"])

        steps_html += f"""
        <div class="wizard-step">
            <div class="step-circle {circle_class}">{display_text}</div>
            <div class="step-title {title_class}">{step['title']}</div>
        </div>
        """

    html_content = f"""
    <div class="wizard-container">
        <div class="wizard-steps">
            <div class="step-connector">
                <div class="step-connector-fill" style="width: {connector_width}%"></div>
            </div>
            {steps_html}
        </div>
    </div>
    <style>
        .wizard-container {{
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            padding: 20px 15px;
            border-radius: 15px;
            margin: 15px 0;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1), 0 2px 5px rgba(0,0,0,0.05);
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        }}
        .wizard-steps {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            position: relative;
            padding: 0 15px 10px 15px;
        }}
        .wizard-step {{
            flex: 1;
            display: flex;
            flex-direction: column;
            align-items: center;
            position: relative;
            z-index: 2;
        }}
        .step-connector {{
            position: absolute;
            top: 28px;
            left: 25px;
            right: 25px;
            height: 4px;
            background: linear-gradient(90deg, #e0e0e0 0%, #d0d0d0 100%);
            z-index: 1;
            border-radius: 10px;
            box-shadow: inset 0 1px 2px rgba(0,0,0,0.1);
        }}
        .step-connector-fill {{
            height: 100%;
            background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%);
            transition: width 0.5s cubic-bezier(0.4, 0, 0.2, 1);
            border-radius: 10px;
            box-shadow: 0 2px 8px rgba(79, 172, 254, 0.4), inset 0 1px 1px rgba(255,255,255,0.3);
        }}
        .step-circle {{
            width: 50px;
            height: 50px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 20px;
            font-weight: bold;
            margin-bottom: 10px;
            border: 3px solid;
            background: white;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: 0 2px 8px rgba(0,0,0,0.15);
        }}
        .step-circle.active {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-color: #667eea;
            box-shadow: 0 0 0 6px rgba(102, 126, 234, 0.2), 0 4px 15px rgba(102, 126, 234, 0.4);
        }}
        .step-circle.completed {{
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
            color: white;
            border-color: #11998e;
        }}
        .step-circle.pending {{
            background: white;
            color: #999;
            border-color: #d0d0d0;
        }}
        .step-title {{
            font-size: 13px;
            font-weight: 600;
            text-align: center;
            color: #333;
        }}
        .step-title.active {{
            color: #667eea;
        }}
        .step-title.completed {{
            color: #11998e;
        }}
        .step-title.pending {{
            color: #999;
        }}
    </style>
    """

    components.html(html_content, height=150, scrolling=False)


def _prepare_for_display(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    def _clean_value(value):
        if isinstance(value, (np.generic,)):
            return value.item()
        if isinstance(value, (pd.Timestamp, pd.Timedelta)):
            return value.isoformat() if hasattr(value, "isoformat") else str(value)
        if isinstance(value, (list, tuple, set)):
            try:
                return json.dumps(list(value), ensure_ascii=False)
            except TypeError:
                return str(list(value))
        if isinstance(value, dict):
            try:
                return json.dumps(value, ensure_ascii=False)
            except TypeError:
                return str(value)
        if isinstance(value, np.ndarray):
            try:
                return json.dumps(value.tolist(), ensure_ascii=False)
            except TypeError:
                return str(value.tolist())
        if pd.isna(value):
            return ""
        return value

    prepared = df.copy()
    object_columns = [col for col in prepared.columns if prepared[col].dtype == "object"]
    for column in object_columns:
        prepared[column] = prepared[column].map(_clean_value)

    for column in prepared.columns:
        if np.issubdtype(prepared[column].dtype, np.number):
            prepared[column] = prepared[column].apply(
                lambda v: v.item() if isinstance(v, np.generic) else v
            )

    return prepared


def _build_display_pages(total_pages: int, current_page: int) -> List[Union[int, str]]:
    if total_pages <= 7:
        return list(range(1, total_pages + 1))

    pages: List[Union[int, str]] = []

    if current_page <= 4:
        pages.extend(range(1, min(6, total_pages) + 1))
        if total_pages > 6:
            pages.append("...")
            pages.append(total_pages)
    elif current_page >= total_pages - 3:
        pages.extend([1, 2, 3, "..."])
        pages.extend(range(max(total_pages - 5, 1), total_pages + 1))
    else:
        pages.extend([1, 2, 3, "...", current_page - 1, current_page, current_page + 1, "...", total_pages])

    cleaned: List[Union[int, str]] = []
    for entry in pages:
        if isinstance(entry, int) and (entry < 1 or entry > total_pages):
            continue
        if cleaned and entry == cleaned[-1]:
            continue
        if cleaned and entry == "..." and cleaned[-1] == "...":
            continue
        cleaned.append(entry)

    return cleaned


def _render_pagination(total_pages: int, state_key: str, key_prefix: str) -> int:
    if total_pages <= 1:
        return 1

    current_page = st.session_state.get(state_key, 1)
    display_pages = _build_display_pages(total_pages, current_page)
    css = f"""
    <style>
    div[data-widget-st-key^="{key_prefix}_"] button {{
        background-color: #f1f3f8;
        color: #1f274f;
        border-radius: 8px;
        border: 1px solid #d6ddf5;
        margin: 0 1.5px;
        padding: 4px 12px;
        font-size: 13px;
        transition: all 0.2s ease-in-out;
    }}
    div[data-widget-st-key^="{key_prefix}_"] button:hover {{
        border-color: #4facfe;
        color: #4facfe;
    }}
    div[data-widget-st-key="{key_prefix}_page_{current_page}"] button {{
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: #fff;
        border: none;
        box-shadow: 0 2px 8px rgba(79, 172, 254, 0.25);
    }}
    div[data-widget-st-key="{key_prefix}_prev"] button,
    div[data-widget-st-key="{key_prefix}_next"] button {{
        background-color: #eef1f7;
        padding: 4px 10px;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

    spec = [0.3] + [0.2] * len(display_pages) + [2.0]
    cols = st.columns(spec, gap="small")

    prev_disabled = current_page == 1
    if cols[0].button("上一页", key=f"{key_prefix}_prev", disabled=prev_disabled):
        st.session_state[state_key] = max(1, current_page - 1)
        st.rerun()
        return st.session_state[state_key]

    for idx, entry in enumerate(display_pages):
        col = cols[idx + 1]
        if entry == "...":
            col.markdown(
                "<div style='padding:8px 0;font-size:16px;color:#7380a0;'>…</div>",
                unsafe_allow_html=True,
            )
            continue

        is_current = entry == current_page
        button = col.button(str(entry), key=f"{key_prefix}_page_{entry}", disabled=is_current)
        if button:
            st.session_state[state_key] = entry
            st.rerun()
            return st.session_state[state_key]

    next_disabled = current_page == total_pages
    if cols[-1].button("下一页", key=f"{key_prefix}_next", disabled=next_disabled):
        st.session_state[state_key] = min(total_pages, current_page + 1)
        st.rerun()
        return st.session_state[state_key]

    return st.session_state.get(state_key, current_page)


def _paginate(df: pd.DataFrame, page: int, page_size: int) -> pd.DataFrame:
    start = (page - 1) * page_size
    end = start + page_size
    sliced = df.iloc[start:end].reset_index(drop=True)
    sliced.insert(0, "序号", range(start + 1, start + 1 + len(sliced)))
    return sliced


def _render_propensity_training_summary(model: PropensityModel) -> None:
    summary = model.training_summary
    st.markdown("**训练步骤**")
    _render_training_steps(summary.get("steps", []))

    dataset_info = summary.get("dataset_info", {})
    if dataset_info:
        info_cols = st.columns(max(1, len(dataset_info)))
        for col, (label, value) in zip(info_cols, dataset_info.items()):
            col.metric(label, value)

    performance = summary.get("performance", {})
    if performance:
        st.markdown("**评估指标（默认阈值 0.5）**")
        perf_cols = st.columns(max(1, len(performance)))
        for col, (label, value) in zip(perf_cols, performance.items()):
            col.metric(label, f"{value:.1%}")

    roc_curve_df = summary.get("roc_curve")
    if roc_curve_df is not None and not roc_curve_df.empty:
        st.markdown("**ROC 曲线**")
        roc_chart = (
            alt.Chart(roc_curve_df)
            .mark_line(point=True)
            .encode(
                x=alt.X("false_positive_rate", title="假正率"),
                y=alt.Y("true_positive_rate", title="真正率"),
                tooltip=["false_positive_rate", "true_positive_rate"],
            )
            .properties(height=300)
        )
        baseline = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[5, 5]).encode(x="x", y="y")
        st.altair_chart(roc_chart + baseline, use_container_width=True)

    pr_curve_df = summary.get("pr_curve")
    if pr_curve_df is not None and not pr_curve_df.empty:
        st.markdown("**Precision-Recall 曲线**")
        pr_chart = (
            alt.Chart(pr_curve_df)
            .mark_line(point=True)
            .encode(
                x=alt.X("recall", title="召回率"),
                y=alt.Y("precision", title="精确率"),
                tooltip=["recall", "precision"],
            )
            .properties(height=300)
        )
        st.altair_chart(pr_chart, use_container_width=True)

    threshold_metrics = summary.get("threshold_metrics")
    if threshold_metrics is not None and not threshold_metrics.empty:
        st.markdown("**阈值对比**")
        metric_labels = {"precision": "精确率", "recall": "召回率", "accuracy": "准确率", "f1": "F1 分数"}
        threshold_chart = (
            alt.Chart(
                threshold_metrics.melt(
                    id_vars="threshold",
                    value_vars=list(metric_labels.keys()),
                    var_name="metric",
                    value_name="value",
                ).replace({"metric": metric_labels})
            )
            .mark_line(point=True)
            .encode(
                x=alt.X("threshold:Q", title="概率阈值"),
                y=alt.Y("value:Q", title="指标值", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("metric:N", title="指标"),
                tooltip=["threshold", "metric", alt.Tooltip("value", format=".1%")],
            )
            .properties(height=300)
        )
        st.altair_chart(threshold_chart, use_container_width=True)

        threshold_table = threshold_metrics.rename(
            columns={
                "threshold": "阈值",
                "precision": "精确率",
                "recall": "召回率",
                "accuracy": "准确率",
                "f1": "F1 分数",
            }
        ).copy()
        for col in ["精确率", "召回率", "准确率", "F1 分数"]:
            threshold_table[col] = threshold_table[col].map(lambda v: f"{v:.1%}")
        st.dataframe(threshold_table, use_container_width=True)

    confusion = summary.get("confusion_matrix")
    if confusion is not None and not confusion.empty:
        st.markdown("**混淆矩阵（测试集）**")
        st.dataframe(confusion, use_container_width=True)

    segment_metrics = summary.get("segment_metrics")
    if segment_metrics is not None and not segment_metrics.empty:
        st.markdown("**分群指标（阈值 0.5）**")
        metrics_columns = ["准确率", "精确率", "召回率", "F1 分数"]
        for dimension in segment_metrics["分群维度"].unique():
            subset = segment_metrics[segment_metrics["分群维度"] == dimension].copy()
        
        st.markdown(f"**{dimension}**")
        
        # 为风险偏好维度跳过图表，直接显示表格，使标题和表格紧密相连
        if dimension != "风险偏好":
            chart = (
                alt.Chart(
                    subset.melt(
                        id_vars=["分群标签"],
                        value_vars=metrics_columns,
                        var_name="metric",
                        value_name="value",
                    )
                )
                .mark_bar()
                .encode(
                    x=alt.X("分群标签:N", title="分群标签"),
                    y=alt.Y("value:Q", title="指标值", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("metric:N", title="指标"),
                    tooltip=["分群标签", "metric", alt.Tooltip("value", format=".1%")],
                )
                .properties(height=280)
            )
            st.altair_chart(chart, use_container_width=True)
        else:
            # 为风险偏好维度添加紧密间距样式
            st.markdown(
                """
                <style>
                /* 减少风险偏好标题后的间距 */
                div[data-testid="stMarkdownContainer"]:nth-of-type(n+1) {
                    margin-bottom: 0.25rem !important;
                }
                /* 减少表格上方间距 */
                div[data-testid="stDataFrame"] {
                    margin-top: 0.25rem !important;
                }
                </style>
                """,
                unsafe_allow_html=True,
            )

        display = subset.copy()
        display["平均概率"] = display["平均概率"].map(lambda v: f"{v:.2f}")
        for col in metrics_columns:
            display[col] = display[col].map(lambda v: f"{v:.1%}")
        st.dataframe(display.drop(columns=["分群维度"]), use_container_width=True)

    feature_weights = summary.get("feature_weights")
    if feature_weights is not None and not feature_weights.empty:
        top_weights = (
            feature_weights[["label", "weight"]]
            .head(10)
            .rename(columns={"label": "特征", "weight": "系数权重"})
        )
        card_table = (
            feature_weights[["label", "weight"]]
            .head(15)
            .rename(columns={"label": "特征", "weight": "系数权重"})
        )
        weight_chart = (
            alt.Chart(top_weights)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("系数权重:Q", title="权重", axis=alt.Axis(format=".2f")),
                y=alt.Y("特征:N", sort="-x", title=None),
                color=alt.condition(
                    "datum.系数权重 >= 0",
                    alt.value("#4FACFE"),
                    alt.value("#FF6B6B"),
                ),
                tooltip=[
                    alt.Tooltip("特征:N", title="特征"),
                    alt.Tooltip("系数权重:Q", title="权重", format=".3f"),
                ],
            )
            .properties(height=320)
        )
        st.markdown("**关键特征权重（正值推动贷款意愿，负值抑制）**")
        st.altair_chart(weight_chart, use_container_width=True)
        st.dataframe(card_table, use_container_width=True)
        st.caption(
            "贷款意愿模型通过逻辑回归综合客户资产、风险标签与行为匹配度，输出贷款意愿概率，并使用 ROC-AUC（受试者工作特征曲线下面积）等指标监控表现。"
        )


def _render_recommendation_training_summary(model: RecommendationModel) -> None:
    summary = model.training_summary
    st.markdown("**训练步骤**")
    _render_training_steps(summary.get("steps", []))

    stats = summary.get("stats", {})
    if stats:
        stat_cols = st.columns(max(1, len(stats)))
        for col, (label, value) in zip(stat_cols, stats.items()):
            col.metric(label, value)

    top_items = summary.get("top_items")
    if top_items is not None and not top_items.empty:
        st.markdown("**高频贷款产品（按历史交互次数）**")
        chart_df = top_items.set_index("item_id")[["交互次数"]]
        st.bar_chart(chart_df)
        st.dataframe(top_items.rename(columns={"item_id": "产品ID"}).head(15), use_container_width=True)

    st.caption(
        "推荐模型采用基于相似度的 SAR（Similarity Alternating Recommendations）算法，从客户-产品交互中学习相似关系，实现个性化贷款推荐与相似产品检索。"
    )


@st.cache_data(show_spinner=True)
def load_data():
    return prepare_datasets(size="100k")


def build_feature_row(
    user_row: pd.Series,
    item_row: pd.Series,
    recency_lookup: pd.DataFrame,
) -> pd.Series:
    user_id = user_row["user_id"]
    recent_value = recency_lookup.loc[user_id, "recent_interaction"] if user_id in recency_lookup.index else 0.5
    overlap = len(set(user_row["top_tags"]).intersection(set(item_row["product_tags"])))
    data = {
        "asset_score": user_row["asset_score"],
        "user_risk_score": user_row["user_risk_score"],
        "item_risk_score": item_row["item_risk_score"],
        "genre_overlap": overlap,
        "risk_gap": user_row["user_risk_score"] - item_row["item_risk_score"],
        "recent_interaction": recent_value,
        "asset_label": user_row["asset_label"],
        "user_risk_label": user_row["user_risk_label"],
        "item_risk_label": item_row["item_risk_label"],
    }
    return pd.Series(data)


def compute_recency(interactions: pd.DataFrame) -> pd.DataFrame:
    max_ts = interactions["timestamp"].max()
    agg = interactions.groupby("user_id")["timestamp"].max().to_frame()
    agg["recent_interaction"] = agg["timestamp"] / max_ts
    return agg[["recent_interaction"]]


def explain_propensity(
    model: PropensityModel,
    features: pd.Series,
):
    contributions = model.explain_instance(features)
    top_contribs = top_feature_contributions(contributions, top_k=5)
    readable = [describe_feature(name, value) for name, value in top_contribs]
    return readable


def render_training_page() -> None:
    st.header("模型训练看板")
    st.write(
        "该看板用于手动触发训练流程，并查看训练过程、性能指标、阈值对比与分群分析。"
        " 每次点击\"开始训练模型\"都会基于当前缓存的数据重新训练模型。"
    )

    datasets = st.session_state.get(DATASET_STATE_KEY)
    if datasets is None:
        st.warning("尚未加载数据，请先在\"数据管理与查看\"页面导入数据。")
        if st.button("直接加载示例数据", key="train_load_data"):
            with st.spinner("数据加载中，请稍候..."):
                datasets = load_data()
            st.session_state[DATASET_STATE_KEY] = datasets
            st.success("数据已准备完毕，可继续训练。")
        else:
            st.info("也可以前往\"数据管理与查看\"页面加载并浏览数据。")
            return

    datasets = st.session_state.get(DATASET_STATE_KEY)
    if datasets is None:
        return
    interactions, user_profiles, item_profiles = datasets

    if interactions.empty or user_profiles.empty or item_profiles.empty:
        st.error("当前数据为空，请先在\"数据管理与查看\"页面重新加载数据。")
        return

    # 初始化显示训练细节的状态
    if "show_training_details" not in st.session_state:
        st.session_state["show_training_details"] = False

    # 只有在未显示训练细节时才显示"开始训练模型"按钮
    if not st.session_state.get("show_training_details", False):
        if st.button("开始训练模型", type="primary"):
            # 创建步骤横条容器
            steps_container = st.empty()
            
            # 记录开始时间
            start_time = time.time()
            
            # 训练步骤列表
            training_steps = [
                ("初始化训练环境...", 0.3),
                ("构建特征表...", 0.5),
                ("划分训练/测试集...", 0.4),
                ("训练贷款意愿模型...", None),  # None表示实际训练，时间由训练函数决定
                ("训练推荐模型...", None),  # None表示实际训练，时间由训练函数决定
                ("评估模型性能...", 0.6),
                ("生成训练报告...", 0.5),
            ]
            
            total_steps = len(training_steps)
            min_duration = 5.0  # 最小持续时间（秒）
            
            # 用于累积显示所有步骤的HTML
            all_steps_html = ""
            
            # 执行训练步骤
            for i, (step_msg, step_delay) in enumerate(training_steps):
                step_num = i + 1
                
                # 添加当前步骤的横条
                step_html = f'<div style="margin-bottom: 12px; padding: 14px 20px; border-radius: 10px; border-left: 5px solid #4facfe; background: linear-gradient(120deg, #f6f9ff 0%, #eef3ff 100%); box-shadow: 0 3px 10px rgba(79,172,254,0.12); font-size: 14px; color: #1f2a53; font-weight: 600; animation: slideIn 0.4s ease-out;"><span style="color: #4facfe; margin-right: 8px;">步骤 {step_num}/{total_steps}</span>{step_msg}</div>'
                all_steps_html += step_html
                
                # 渲染所有步骤
                full_html = f"""
                <style>
                    @keyframes slideIn {{
                        from {{
                            opacity: 0;
                            transform: translateX(-10px);
                        }}
                        to {{
                            opacity: 1;
                            transform: translateX(0);
                        }}
                    }}
                </style>
                <div style="padding: 10px 0;">
                    {all_steps_html}
                </div>
                """
                steps_container.markdown(full_html, unsafe_allow_html=True)
                
                # 根据步骤执行实际训练或延迟
                if i == 3:  # 训练贷款意愿模型
                    propensity = train_propensity_model(interactions, user_profiles, item_profiles)
                elif i == 4:  # 训练推荐模型
                    recommender = train_recommendation_model(interactions)
                else:
                    # 其他步骤添加延迟
                    if step_delay:
                        time.sleep(step_delay)
            
            # 确保总时间至少5秒
            elapsed_time = time.time() - start_time
            if elapsed_time < min_duration:
                remaining_time = min_duration - elapsed_time
                time.sleep(remaining_time)
            
            # 完成训练 - 添加完成标记
            completion_html = '<div style="margin-top: 16px; padding: 14px 20px; border-radius: 10px; border-left: 5px solid #4facfe; background: linear-gradient(120deg, #e8f5ff 0%, #d6e8ff 100%); box-shadow: 0 3px 10px rgba(79,172,254,0.2); font-size: 14px; color: #1f2a53; font-weight: 600;"><span style="color: #4facfe; margin-right: 8px;">✓</span>训练完成！</div>'
            all_steps_html += completion_html
            
            # 最终渲染所有步骤
            final_html = f"""
            <style>
                @keyframes slideIn {{
                    from {{
                        opacity: 0;
                        transform: translateX(-10px);
                    }}
                    to {{
                        opacity: 1;
                        transform: translateX(0);
                    }}
                }}
            </style>
            <div style="padding: 10px 0;">
                {all_steps_html}
            </div>
            """
            steps_container.markdown(final_html, unsafe_allow_html=True)
            
            # 保存步骤HTML到session state，以便页面重新渲染后仍能显示
            st.session_state["training_steps_html"] = final_html
            
            time.sleep(0.5)  # 短暂延迟以显示完成状态
            
            # 保存模型到session state
            st.session_state["propensity_model"] = propensity
            st.session_state["recommendation_model"] = recommender
            
            st.success("训练完成！可在下方查看训练监控，或切换至\"模型演示\"体验。")
            # 不清除步骤容器，让训练过程中的横条保留显示
            # steps_container 会在页面重新渲染时自动处理

    if "propensity_model" in st.session_state and "recommendation_model" in st.session_state:
        # 显示"查看训练细节"按钮
        if not st.session_state["show_training_details"]:
            if st.button("查看训练细节", type="primary", key="show_training_details_btn"):
                st.session_state["show_training_details"] = True
                st.rerun()
        else:
            # 显示训练细节
            if st.button("隐藏训练细节", type="secondary", key="hide_training_details_btn"):
                st.session_state["show_training_details"] = False
                st.rerun()
            
            # 使用标签页展示两个模型
            tab1, tab2 = st.tabs(["贷款意愿模型", "推荐模型"])
            
            with tab1:
                _render_propensity_training_summary(st.session_state["propensity_model"])

            with tab2:
                _render_recommendation_training_summary(st.session_state["recommendation_model"])
    else:
        st.info("尚未训练模型，请先点击上方按钮。")

    col_prev, col_next = st.columns([1, 1])
    prev_btn = col_prev.button("上一步：数据管理与查看", key="train_prev", type="secondary")
    next_disabled = "propensity_model" not in st.session_state or "recommendation_model" not in st.session_state
    next_btn = col_next.button("下一步：模型演示", key="train_next", type="primary", disabled=next_disabled)

    if prev_btn:
        st.session_state[PIPELINE_STEP_KEY] = 1
        st.rerun()

    if next_btn:
        st.session_state[PIPELINE_STEP_KEY] = 3
        st.rerun()


def render_demo_page() -> None:
    st.title("🧠 零售贷款智能运营演示")
    st.caption("基于 recommenders 框架 + 机器学习模型的客户贷款意愿评估与产品推荐示例")

    datasets = st.session_state.get(DATASET_STATE_KEY)
    if datasets is None:
        st.warning("尚未加载数据，请先在\"数据管理与查看\"页面导入数据。")
        if st.button("立即加载示例数据", key="demo_load_data"):
            with st.spinner("数据加载中，请稍候..."):
                st.session_state[DATASET_STATE_KEY] = load_data()
            datasets = st.session_state.get(DATASET_STATE_KEY)
            st.success("数据已准备完毕，可直接在本页面继续操作。")
        else:
            return

    datasets = st.session_state.get(DATASET_STATE_KEY)
    if datasets is None:
        return
    interactions, user_profiles, item_profiles = datasets

    if user_profiles.empty or item_profiles.empty:
        st.warning("数据集中缺少客户或贷款产品信息，请先在\"数据管理与查看\"页面重新加载数据。")
        return

    col_prev, _ = st.columns([1, 3])
    if col_prev.button("上一步：模型训练", key="demo_prev", type="secondary"):
        st.session_state[PIPELINE_STEP_KEY] = 2
        st.rerun()

    with st.expander("数据预览", expanded=False):
        st.caption("快速查看当前加载的数据集，确保内容符合预期。")
        preview_tabs = st.tabs(["交互行为", "客户画像", "贷款产品"])
        with preview_tabs[0]:
            st.data_editor(
                _prepare_for_display(interactions.head(50)),
                num_rows="dynamic",
                use_container_width=True,
            )
        with preview_tabs[1]:
            st.data_editor(
                _prepare_for_display(user_profiles.head(50)),
                num_rows="dynamic",
                use_container_width=True,
            )
        with preview_tabs[2]:
            st.data_editor(
                _prepare_for_display(item_profiles.head(50)),
                num_rows="dynamic",
                use_container_width=True,
            )

    if "propensity_model" not in st.session_state or "recommendation_model" not in st.session_state:
        st.warning("尚未训练模型，请先切换至\"模型训练看板\"并点击\"开始训练模型\"。")
        return

    propensity_model: PropensityModel = st.session_state["propensity_model"]
    recommendation_model: RecommendationModel = st.session_state["recommendation_model"]
    recency_lookup = compute_recency(interactions)

    st.sidebar.header("客户筛选")
    sample_size = min(len(user_profiles), 30)
    sample_users = user_profiles["user_id"].sample(n=sample_size, random_state=42).tolist() if sample_size > 0 else []
    selected_user = st.sidebar.selectbox("示例客户", sorted(sample_users) if sample_users else user_profiles["user_id"].tolist())
    top_k = st.sidebar.slider("推荐贷款数量", min_value=3, max_value=10, value=5)

    user_row = user_profiles[user_profiles["user_id"] == selected_user].iloc[0]
    st.subheader("客户画像")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("<div style='margin-bottom:2px;font-weight:600;'>客户层级</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='margin:0;font-size:20px;font-weight:600;'>{user_row['asset_label']}</div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div style='margin-bottom:2px;font-weight:600;'>风险承受力</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div style='margin:0;font-size:20px;font-weight:600;'>{user_row['user_risk_label']} · {user_row['user_risk_score']:.2f}</div>",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown("<div style='margin-bottom:2px;font-weight:600;'>贷款需求标签</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div style='margin:0;font-size:20px;font-weight:600;'>{' / '.join(user_row['top_tags'])}</div>",
            unsafe_allow_html=True,
        )

    with st.expander("模型整体表现与说明", expanded=False):
        st.markdown(
            f"""
            - **贷款意愿模型 ROC-AUC（曲线下面积）**：`{propensity_model.roc_auc:.3f}`  
            - 意愿模型：逻辑回归 + 特征标准化 / One-Hot（将类别变量拆分成0/1特征）  
            - 推荐模型：SAR（基于客户协同相似度的推荐）  
            """
        )
        st.text("分类效果报告：")
        st.code(propensity_model.report, language="text")

    st.subheader("贷款推荐与意愿评估")

    rec_items = recommendation_model.recommend(selected_user, top_k=top_k)
    rec_items = rec_items.merge(item_profiles, on="item_id", how="left")

    explanations = []
    for _, item in rec_items.iterrows():
        feature_row = build_feature_row(user_row, item, recency_lookup)
        propensity = propensity_model.predict_proba(pd.DataFrame([feature_row]))[0]
        contribs = explain_propensity(propensity_model, feature_row)
        explanations.append(
            {
                "item_id": item["item_id"],
                "title": item["title"],
                "推荐得分": round(item["prediction"], 3),
                "贷款意愿概率": round(float(propensity), 3),
                "贷款标签": " / ".join(item["product_tags"]),
                "风险标签": item["item_risk_label"],
                "解释": contribs,
            }
        )

    for idx, row in enumerate(explanations, start=1):
        with st.container():
            st.markdown(f"#### 推荐 #{idx} · {row['title']}")
            cols = st.columns([2, 1, 1])
            cols[0].markdown(
                f"""
                - 预测贷款意愿：`{row['贷款意愿概率']}`
                - 推荐模型得分：`{row['推荐得分']}`
                - 产品标签：{row['贷款标签']}
                - 风险等级：{row['风险标签']}
                """
            )
            similar = recommendation_model.similar_items(row["item_id"], top_k=3)
            similar_titles = (
                similar.merge(item_profiles, on="item_id", how="left")["title"].fillna("").tolist()
                if not similar.empty
                else []
            )
            cols[1].markdown("**相似贷款产品**")
            if similar_titles:
                cols[1].write("\n".join(similar_titles))
            else:
                cols[1].write("暂无数据")
            cols[2].markdown("**贷款意愿影响因子**")
            cols[2].write("\n".join(row["解释"]))
            st.divider()

    st.subheader("贷款产品标签总览")
    st.dataframe(
        item_profiles[["title", "product_tags", "item_risk_label"]]
        .head(20)
        .assign(product_tags=lambda df: df["product_tags"].apply(lambda tags: " / ".join(tags))),
        use_container_width=True,
    )


def render_data_page() -> None:
    st.title("📦 数据管理与查看")
    st.caption("管理示例数据的加载，并通过数据查看器快速浏览交互行为、客户画像与贷款产品。")

    column_labels = {
        "user_id": "user_id(用户ID)",
        "item_id": "item_id(贷款产品ID)",
        "rating": "rating(评分)",
        "timestamp": "timestamp(行为时间戳)",
        "top_tags": "top_tags(偏好标签)",
        "user_risk_label": "user_risk_label(用户风险标签)",
        "user_risk_score": "user_risk_score(用户风险分)",
        "asset_label": "asset_label(资产等级)",
        "asset_score": "asset_score(资产分)",
        "product_tags": "product_tags(贷款产品标签)",
        "item_risk_label": "item_risk_label(贷款产品风险标签)",
        "item_risk_score": "item_risk_score(贷款产品风险分)",
        "title": "title(贷款产品名称)",
        "genres": "genres(类型)",
    }

    col_load, col_clear = st.columns(2)
    if col_load.button("加载/刷新示例数据", type="primary"):
        with st.spinner("数据加载中，请稍候..."):
            datasets = load_data()
        st.session_state[DATASET_STATE_KEY] = datasets
        st.success("数据已加载完成。")
        st.session_state["item_page"] = 1
        st.session_state["user_page"] = 1
        st.session_state["interaction_page"] = 1

    if col_clear.button("清除会话数据"):
        if DATASET_STATE_KEY in st.session_state:
            del st.session_state[DATASET_STATE_KEY]
        if "propensity_model" in st.session_state:
            del st.session_state["propensity_model"]
        if "recommendation_model" in st.session_state:
            del st.session_state["recommendation_model"]
        st.info("已清除会话内的数据与模型。")
        st.session_state.pop("item_page", None)
        st.session_state.pop("user_page", None)
        st.session_state.pop("interaction_page", None)

    datasets = st.session_state.get(DATASET_STATE_KEY)
    if datasets is None:
        st.info("暂未加载数据。点击\"加载/刷新示例数据\"开始准备数据。")
        return

    interactions, user_profiles, item_profiles = datasets

    st.markdown("### 数据概况")
    metric_cols = st.columns(3)
    metric_cols[0].metric("交互记录数", f"{len(interactions):,}")
    metric_cols[1].metric("客户数量", f"{user_profiles['user_id'].nunique():,}")
    metric_cols[2].metric("贷款产品数量", f"{item_profiles['item_id'].nunique():,}")

    st.subheader("贷款产品")
    total_items = len(item_profiles)
    item_pages = max(1, (total_items + PAGE_SIZE - 1) // PAGE_SIZE)
    item_page = st.session_state.get("item_page", 1)
    item_page = max(1, min(item_page, item_pages))
    st.session_state["item_page"] = item_page
    st.markdown(f"共 **{total_items:,}** 条记录，分 **{item_pages}** 页")
    _render_pagination(item_pages, "item_page", "item_pagination")
    item_page = st.session_state.get("item_page", 1)
    item_view = _prepare_for_display(_paginate(item_profiles, item_page, PAGE_SIZE))
    item_view = item_view.rename(columns={col: column_labels.get(col, col) for col in item_view.columns})
    st.data_editor(item_view, num_rows="dynamic", use_container_width=True)

    st.subheader("客户画像")
    total_users = len(user_profiles)
    user_pages = max(1, (total_users + PAGE_SIZE - 1) // PAGE_SIZE)
    user_page = st.session_state.get("user_page", 1)
    user_page = max(1, min(user_page, user_pages))
    st.session_state["user_page"] = user_page
    st.markdown(f"共 **{total_users:,}** 条记录，分 **{user_pages}** 页")
    _render_pagination(user_pages, "user_page", "user_pagination")
    user_page = st.session_state.get("user_page", 1)
    user_view = _prepare_for_display(_paginate(user_profiles, user_page, PAGE_SIZE))
    user_view = user_view.rename(columns={col: column_labels.get(col, col) for col in user_view.columns})
    st.data_editor(user_view, num_rows="dynamic", use_container_width=True)

    st.subheader("交互行为")
    total_interactions = len(interactions)
    interaction_pages = max(1, (total_interactions + PAGE_SIZE - 1) // PAGE_SIZE)
    interaction_page = st.session_state.get("interaction_page", 1)
    interaction_page = max(1, min(interaction_page, interaction_pages))
    st.session_state["interaction_page"] = interaction_page
    st.markdown(f"共 **{total_interactions:,}** 条记录，分 **{interaction_pages}** 页")
    _render_pagination(interaction_pages, "interaction_page", "interaction_pagination")
    interaction_page = st.session_state.get("interaction_page", 1)
    adjusted_interactions = interactions.copy()
    if "timestamp" in adjusted_interactions.columns:
        base_date = pd.Timestamp("2025-11-13")
        adjusted_interactions["timestamp"] = base_date - pd.to_timedelta(
            adjusted_interactions["timestamp"].rank(method="first") % 30, unit="D"
        )
        adjusted_interactions["timestamp"] = adjusted_interactions["timestamp"].astype("int64") // 10**9
    inter_view = _prepare_for_display(_paginate(adjusted_interactions, interaction_page, PAGE_SIZE))
    if "timestamp" in inter_view.columns:
        inter_view["timestamp"] = pd.to_datetime(inter_view["timestamp"], unit="s", errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
    inter_view = inter_view.rename(columns={col: column_labels.get(col, col) for col in inter_view.columns})
    st.data_editor(inter_view, num_rows="dynamic", use_container_width=True)

    st.caption("数据查看器仅展示前若干行，若需全量导出可在研发环境直接使用 pandas 保存。")

    _, col_next = st.columns([3, 1])
    if col_next.button("下一步：模型训练", key="data_next", type="primary"):
        st.session_state[PIPELINE_STEP_KEY] = 2
        st.rerun()


def main():
    if PIPELINE_STEP_KEY not in st.session_state:
        st.session_state[PIPELINE_STEP_KEY] = 1

    current_step = st.session_state.get(PIPELINE_STEP_KEY, 1)
    if current_step not in (1, 2, 3):
        current_step = 1
        st.session_state[PIPELINE_STEP_KEY] = current_step

    render_stepper(current_step)

    if current_step == 1:
        render_data_page()
    elif current_step == 2:
        render_training_page()
    else:
        render_demo_page()


if __name__ == "__main__":
    main()

