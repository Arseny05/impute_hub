import streamlit as st
import os
import io
from dotenv import load_dotenv
import json
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import requests 
import pandas as pd
import numpy as np
import threading
import time
import signal

def start_master_heartbeat_watcher(master_url="http://web_master:8000/health", timeout_limit=3):
    def watcher():
        time.sleep(5)
        failed_attempts = 0
        while True:
            try:
                response = requests.get(master_url, timeout=1.5)
                if response.status_code == 200:
                    failed_attempts = 0
                else:
                    failed_attempts += 1
            except requests.RequestException:
                failed_attempts += 1

            if failed_attempts >= timeout_limit:
                    print(f"[SHUTDOWN] web_master unreachable for {failed_attempts}s. Exiting...")
                    os._exit(0)
                    break
            time.sleep(1)

    thread = threading.Thread(target=watcher, daemon=True)
    thread.start()

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
def load_config():
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: Failed to load config.json: {e}")
    return {}

CONFIG = load_config()

load_dotenv()
API_GATEWAY_URL = os.getenv(
    'WEB_MASTER_URL', 
    CONFIG.get('gateway_url', 'http://web_master:8000')
)
KDE_POINTS = CONFIG.get('analysis', {}).get('kde_points', 200)
MAX_HEATMAP_ROWS = CONFIG.get('analysis', {}).get('max_heatmap_rows', 500)

def check_gateway_health():
    try:
        resp = requests.get(f'{API_GATEWAY_URL}/api/storage/dataset', timeout=5)
        return resp.status_code in [200, 404]
    except Exception:
        return False


def delete_dataset_by_id(dataset_id):
    try:
        resp = requests.delete(
            f"{API_GATEWAY_URL}/api/storage/dataset",
            params={"dataset_id": dataset_id},
            timeout=5
        )
        return resp.status_code == 200, resp.json()
    except Exception as e:
        return False, {"error": str(e)}

def render_database_management_tab(catalog_list):
    st.header("Database & Storage Management")
    col_btn, _ = st.columns([1, 5])
    with col_btn:
        if st.button("🔄 Refresh tables"):
            st.rerun()
    subtab_ds, subtab_met = st.tabs(["📁 Datasets table", "📊 Metrics table"])
    with subtab_ds:
        if not catalog_list:
            st.info("No records in dataset table")
        else:
            df_ds = pd.DataFrame(catalog_list)
            st.dataframe(df_ds, use_container_width=True, hide_index=True)
            st.download_button(
                label="📥 Download datasets table (CSV)",
                data=df_ds.to_csv(index=False).encode("utf-8"),
                file_name="datasets_table.csv",
                mime="text/csv"
            )
            st.divider()
            st.subheader("Delete dataset record")
            options_map = {
                row["id"]: f"ID {row['id']} | {row.get('name', 'N/A')} | class: {row.get('type', 'o')} | method: {row.get('algorithm', 'None')}"
                for row in catalog_list
            }
            selected_id = st.selectbox(
                "Select dataset to delete (removes DB record, metrics, and CSV/JSON files):",
                options=list(options_map.keys()),
                format_func=lambda x: options_map[x]
            )
            if st.button("🗑️ Delete selected record", type="primary"):
                ok, res = delete_dataset_by_id(selected_id)
                if ok:
                    st.success(f"Dataset ID {selected_id} deleted successfully.")
                    time.sleep(0.5)
                    st.rerun()
                else:
                    st.error(f"Deletion failed: {res.get('error', res)}")
    with subtab_met:
        df_met = build_benchmarks_summary(catalog_list)
        if df_met.empty:
            st.info("No records in metrics table.")
        else:
            st.dataframe(df_met, use_container_width=True, hide_index=True)
            st.download_button(
                label="📥 Download metrics table (CSV)",
                data=df_met.to_csv(index=False).encode("utf-8"),
                file_name="metrics_table.csv",
                mime="text/csv"
            )

def fetch_datasets_catalog():
    try:
        resp = requests.get(f'{API_GATEWAY_URL}/api/storage/dataset', timeout=5)
        if resp.status_code == 200:
            return resp.json().get('datasets', [])
        return []
    except Exception as e:
        st.sidebar.error(f'Error occured while getting catalog {e}')
        return []

def fetch_dataset_dataframe(dataset_id):
    try:
        headers = {'Accept': 'application/json'}
        resp = requests.get(
            f'{API_GATEWAY_URL}/api/storage/dataset',
            params={'dataset_id': dataset_id, 'format': 'json'},
            headers=headers,
            timeout=10
        )
        if resp.status_code == 200:
            return pd.read_json(io.StringIO(resp.text), orient='split')
        return None
    except Exception as e:
        st.sidebar.error(f'Unable to get dataset with id {dataset_id}: {e}')
        return None

def fetch_imputation_metrics(dataset_id):
    try:
        resp = requests.get(f"{API_GATEWAY_URL}/api/storage/metrics/{dataset_id}", timeout=5)
        if resp.status_code == 200:
            return resp.json()
        return None
    except Exception:
        return None


def calculate_kde_curves(series_orig, series_imp, num_points=KDE_POINTS):
    vals_orig = series_orig.dropna().values
    vals_imp = series_imp.dropna().values
    if np.var(vals_orig) < 1e-9 or np.var(vals_imp) < 1e-9:
        return None, None, None
    
    x_min = min(np.min(vals_orig), np.min(vals_imp))
    x_max = max(np.max(vals_orig), np.max(vals_imp))
    x_grid = np.linspace(x_min, x_max, num_points)

    kde_orig_estimator = stats.gaussian_kde(vals_orig)
    kde_imp_estimator = stats.gaussian_kde(vals_imp)
    kde_orig = kde_orig_estimator(x_grid)
    kde_imp = kde_imp_estimator(x_grid)
    return x_grid, kde_orig, kde_imp

def build_benchmarks_summary(datasets_list):
    records = []
    for item in datasets_list:
        is_imputed = item.get('type') == 'i' or item.get('table_class') == 'i'
        if is_imputed:
            m_data = fetch_imputation_metrics(item["id"])
            if m_data and isinstance(m_data, dict):
                metrics_dict = m_data.get("metrics", m_data)
                
                cleaned_metrics = {
                    k: v for k, v in metrics_dict.items() 
                    if k not in ["dataset_id", "created_at"] and v is not None
                }
                
                record = {
                    "dataset_id": item["id"],
                    "dataset_name": item.get("name", f"Dataset {item['id']}"),
                    "algorithm": item.get("algorithm") or item.get("imputation_method", "Undefined"),
                    **cleaned_metrics
                }
                records.append(record)
    return pd.DataFrame(records)

def plot_kde_comparison(x_grid, kde_orig, kde_imp, feature_name):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_grid,
        y=kde_orig,
        mode="lines",
        name="Original",
        line=dict(color="#1f77b4", width=2.5),
        fill="tozeroy",
        fillcolor="rgba(31, 119, 180, 0.15)"
    ))
    fig.add_trace(go.Scatter(
        x=x_grid,
        y=kde_imp,
        mode='lines',
        name='Imputted',
        line=dict(color="#e75b03", width=2.5, dash='dash'),
        fill='tozeroy',
        fillcolor="rgba(255, 127, 14, 0.15)"
    ))

    fig.update_layout(
        title=f"Kernel density estimation: feature '{feature_name}'",
        xaxis_title=feature_name,
        yaxis_title="Probability density",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(x=0.75, y=0.98, bgcolor="rgba(255,255,255,0.7)")
    )
    return fig

def plot_models_benchmark(df_bench, metric_col):
    fig = px.bar(df_bench,
                x='algorithm',
                y=metric_col,
                color="algorithm",
                text_auto=".4f",
                title=f"Comparison algorithms by metric {metric_col.upper()}",
                template="plotly_white")
    fig.update_layout(showlegend=False, xaxis_title="Algorithm", yaxis_title=metric_col.upper())
    return fig

def plot_missing_heatmap(df, max_rows=MAX_HEATMAP_ROWS):
    missing_sub = df.iloc[:max_rows].isnull().astype(int)
    fig = px.imshow(
        missing_sub.T,
        labels=dict(x="Index string", y="Feature", color="Missing"),
        color_continuous_scale=[[0, "#2ca02c"], [1, "#d62728"]],
        title=f"Heatmap missings (showed first {min(max_rows, len(df))} rows)"
    )
    fig.update_layout(coloraxis_showscale=False, template="plotly_white")
    return fig

def export_figure_to_html(fig):
    return fig.to_html(include_plotlyjs="cdn").encode("utf-8")


st.set_page_config(page_title="Visualization Service", page_icon="📈", layout="wide")

if "heartbeat_started" not in st.session_state:
    st.session_state["heartbeat_started"] = True
    start_master_heartbeat_watcher(master_url="http://web_master:8000/health", timeout_limit=3)

st.sidebar.title('Панель управления')
is_healthy = check_gateway_health()
if is_healthy:
    st.sidebar.success('Web master is online!')
else:
    st.sidebar.error('Web master is offline!')

catalog = fetch_datasets_catalog()

tab_bench, tab_distrib, tab_matrix, tab_db = st.tabs([
    "🏆 Models benchmarks",
    "🔬 Dencity estimation",
    "🧩 Missings patterns",
    "🗄️ Database management"
])

with tab_bench:
    if not catalog:
        st.info("No available datasets!")

    else:
        st.header("Effectiveness imputation algorithm comparison")
        df_benchmark = build_benchmarks_summary(catalog)
        if not df_benchmark.empty:
            st.dataframe(df_benchmark, use_container_width=True, hide_index=True)
            available_metrics = [c for c in df_benchmark.columns if c not in ["dataset_id", "dataset_name", "algorithm"]]

            if available_metrics:
                chosen_metric = st.selectbox("Choose metrics for diagramm:", available_metrics)
                fig_bar = plot_models_benchmark(df_benchmark, chosen_metric)
                st.plotly_chart(fig_bar, use_container_width=True)

                st.download_button(
                    label=f"📥 Download ({chosen_metric}) in HTML",
                    data=export_figure_to_html(fig_bar),
                    file_name=f"benchmark_{chosen_metric}.html",
                    mime="text/html"
                )

        else:
            st.warning("No available metrics!")

with tab_distrib:
    if not catalog:
        st.info("No available datasets!")
    else:
        st.header("Estimation of dencity difference")
        orig_options = [f"{d['id']} | {d['name']}" for d in catalog if d.get("type") == "o"]
        imp_options = [f"{d['id']} | {d['name']}" for d in catalog if d.get("type") == "i"]

        col1, col2 = st.columns(2)
        with col1:
            sel_orig = st.selectbox("Original dataset", orig_options if orig_options else ['No data'])
        with col2:
            sel_imp = st.selectbox("Imputted dataset", imp_options if imp_options else ["No data"])

        if (sel_orig != 'No data') and (sel_imp != 'No data'):
            id_o = int(sel_orig.split(" | ")[0])
            id_i = int(sel_imp.split(" | ")[0])
            df_o = fetch_dataset_dataframe(id_o)
            df_i = fetch_dataset_dataframe(id_i)
            if df_o is not None and df_i is not None:
                common_num_cols = list(df_o.select_dtypes(include=[np.number]).columns.intersection(
                    df_i.select_dtypes(include=[np.number]).columns
                ))

                if common_num_cols:
                    feat = st.selectbox("Choose feature", common_num_cols)
                    x_grid, kde_orig, kde_imp = calculate_kde_curves(df_o[feat], df_i[feat])

                    if x_grid is not None:
                        fig_kde = plot_kde_comparison(x_grid, kde_orig, kde_imp, feat)
                        st.plotly_chart(fig_kde, use_container_width=True)

                        st.download_button(
                            label=f"📥 Download KDE-plot ({feat}) in HTML",
                            data=export_figure_to_html(fig_kde),
                            file_name=f"kde_{feat}.html",
                            mime="text/html"
                        )

                    else:
                        st.warning('Choosen feature has zero variation!')

                else:
                    st.info('No common numerical columns!')

with tab_matrix:

    if not catalog:
        st.info("No available datasets!")
    else:
        st.header('Missings heatmap')
        sel_matrix_dataset = st.selectbox(
            "Choose dataset for missings analysis:",
            [f"{d['id']} | {d['name']}" for d in catalog]
        )
        if sel_matrix_dataset:
            d_id = int(sel_matrix_dataset.split(" | ")[0])
            df_mat = fetch_dataset_dataframe(d_id)
            if df_mat is not None and not df_mat.empty:
                total_cells = df_mat.size
                null_cells = int(df_mat.isnull().sum().sum())
                null_pct = (null_cells / total_cells) * 100 if total_cells > 0 else 0
                c1, c2 = st.columns(2)
                c1.metric("Total missings", f"{null_cells} cells")
                c2.metric("Fraction of missings", f"{null_pct:.2f}%")
                fig_mat = plot_missing_heatmap(df_mat)
                st.plotly_chart(fig_mat, use_container_width=True)

with tab_db:
    render_database_management_tab(catalog)


