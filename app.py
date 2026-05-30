"""
App Streamlit - Modelo de Frontera Eficiente de Henry Markowitz

Archivo unico para GitHub / Streamlit Cloud.
Permite definir de forma interactiva maximos y minimos de:
- rentabilidad anualizada
- volatilidad anualizada
- ratio de Sharpe

Autor: generado para modelo financiero LATAM
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import scipy.optimize as sco
import streamlit as st
import yfinance as yf


TRADING_DAYS = 252


@dataclass
class PortfolioResult:
    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe: float
    success: bool
    message: str


# -----------------------------------------------------------------------------
# Configuracion general
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Frontera Eficiente Markowitz",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Modelo de Frontera Eficiente - Henry Markowitz")
st.caption(
    "Optimización de portafolios con restricciones interactivas de rentabilidad, "
    "volatilidad y Sharpe."
)


# -----------------------------------------------------------------------------
# Funciones financieras
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def download_prices(tickers: Tuple[str, ...], start_date, end_date) -> pd.DataFrame:
    """Descarga precios ajustados desde Yahoo Finance."""
    data = yf.download(
        list(tickers),
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )

    if data.empty:
        return pd.DataFrame()

    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.get_level_values(0):
            prices = data["Close"].copy()
        else:
            prices = data.xs("Close", axis=1, level=1, drop_level=True).copy()
    else:
        prices = data[["Close"]].copy()
        prices.columns = list(tickers)[:1]

    prices = prices.dropna(axis=1, how="all").dropna(how="all")
    prices = prices.ffill().dropna()
    return prices


def calculate_returns(prices: pd.DataFrame, periodicity: str) -> pd.DataFrame:
    """Calcula rendimientos segun periodicidad seleccionada."""
    if periodicity == "Diaria":
        periodic_prices = prices
        annual_factor = 252
    elif periodicity == "Semanal":
        periodic_prices = prices.resample("W-FRI").last()
        annual_factor = 52
    elif periodicity == "Mensual":
        periodic_prices = prices.resample("ME").last()
        annual_factor = 12
    else:
        periodic_prices = prices
        annual_factor = 252

    returns = periodic_prices.pct_change().dropna()
    returns.attrs["annual_factor"] = annual_factor
    return returns


def asset_metrics(returns: pd.DataFrame, risk_free_rate: float) -> pd.DataFrame:
    annual_factor = returns.attrs.get("annual_factor", TRADING_DAYS)
    mean_returns = returns.mean() * annual_factor
    vol = returns.std() * np.sqrt(annual_factor)
    sharpe = (mean_returns - risk_free_rate) / vol.replace(0, np.nan)

    metrics = pd.DataFrame(
        {
            "Rentabilidad anualizada": mean_returns,
            "Volatilidad anualizada": vol,
            "Sharpe": sharpe,
        }
    )
    return metrics


def portfolio_metrics(
    weights: np.ndarray,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float,
) -> Tuple[float, float, float]:
    expected_return = float(np.dot(weights, mean_returns))
    variance = float(weights.T @ cov_matrix.values @ weights)
    volatility = float(np.sqrt(max(variance, 0)))
    sharpe = (expected_return - risk_free_rate) / volatility if volatility > 0 else np.nan
    return expected_return, volatility, sharpe


def optimize_portfolio(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float,
    objective: str,
    min_return: float,
    max_return: float,
    min_volatility: float,
    max_volatility: float,
    min_sharpe: float,
    max_sharpe: float,
    min_weight: float,
    max_weight: float,
) -> PortfolioResult:
    """Optimiza pesos bajo restricciones interactivas."""
    n_assets = len(mean_returns)
    initial_weights = np.repeat(1 / n_assets, n_assets)
    bounds = tuple((min_weight, max_weight) for _ in range(n_assets))

    def get_metrics(w):
        return portfolio_metrics(w, mean_returns, cov_matrix, risk_free_rate)

    def objective_function(w):
        ret, vol, sharpe = get_metrics(w)
        if objective == "Maximizar Sharpe":
            return -sharpe
        if objective == "Minimizar volatilidad":
            return vol
        if objective == "Maximizar rentabilidad":
            return -ret
        return -sharpe

    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1},
        {"type": "ineq", "fun": lambda w: get_metrics(w)[0] - min_return},
        {"type": "ineq", "fun": lambda w: max_return - get_metrics(w)[0]},
        {"type": "ineq", "fun": lambda w: get_metrics(w)[1] - min_volatility},
        {"type": "ineq", "fun": lambda w: max_volatility - get_metrics(w)[1]},
        {"type": "ineq", "fun": lambda w: get_metrics(w)[2] - min_sharpe},
        {"type": "ineq", "fun": lambda w: max_sharpe - get_metrics(w)[2]},
    ]

    result = sco.minimize(
        objective_function,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-10},
    )

    if not result.success:
        ret, vol, sharpe = get_metrics(initial_weights)
        return PortfolioResult(
            weights=initial_weights,
            expected_return=ret,
            volatility=vol,
            sharpe=sharpe,
            success=False,
            message=result.message,
        )

    weights = np.clip(result.x, 0, 1)
    weights = weights / weights.sum()
    ret, vol, sharpe = get_metrics(weights)

    return PortfolioResult(
        weights=weights,
        expected_return=ret,
        volatility=vol,
        sharpe=sharpe,
        success=True,
        message="Optimización exitosa.",
    )


def simulate_portfolios(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float,
    n_portfolios: int,
    min_weight: float,
    max_weight: float,
) -> pd.DataFrame:
    """Genera portafolios aleatorios para visualizar la frontera eficiente."""
    rng = np.random.default_rng(42)
    n_assets = len(mean_returns)
    rows = []

    attempts = 0
    while len(rows) < n_portfolios and attempts < n_portfolios * 50:
        attempts += 1
        weights = rng.dirichlet(np.ones(n_assets))
        if np.all(weights >= min_weight - 1e-9) and np.all(weights <= max_weight + 1e-9):
            ret, vol, sharpe = portfolio_metrics(weights, mean_returns, cov_matrix, risk_free_rate)
            rows.append(
                {
                    "Rentabilidad": ret,
                    "Volatilidad": vol,
                    "Sharpe": sharpe,
                    **{f"Peso {asset}": weight for asset, weight in zip(mean_returns.index, weights)},
                }
            )

    return pd.DataFrame(rows)


def build_excel_download(
    weights_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    cov_matrix: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    portfolio_summary: pd.DataFrame,
) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        portfolio_summary.to_excel(writer, sheet_name="Resumen", index=False)
        weights_df.to_excel(writer, sheet_name="Pesos", index=False)
        metrics_df.to_excel(writer, sheet_name="Metricas")
        cov_matrix.to_excel(writer, sheet_name="Covarianzas")
        corr_matrix.to_excel(writer, sheet_name="Correlaciones")
    return output.getvalue()


# -----------------------------------------------------------------------------
# Sidebar: entradas
# -----------------------------------------------------------------------------
st.sidebar.header("1. Configuración del portafolio")

default_tickers = "AMZN, BTC-USD, HSBC, ^GSPC, GC=F"
tickers_text = st.sidebar.text_area(
    "Tickers Yahoo Finance",
    value=default_tickers,
    help="Separar tickers por coma. Ejemplo: AMZN, BTC-USD, HSBC, ^GSPC, GC=F",
)

tickers = tuple(t.strip().upper() for t in tickers_text.split(",") if t.strip())

col_dates_1, col_dates_2 = st.sidebar.columns(2)
with col_dates_1:
    start_date = st.date_input("Fecha inicio", value=pd.to_datetime("2020-01-01"))
with col_dates_2:
    end_date = st.date_input("Fecha fin", value=pd.Timestamp.today())

periodicity = st.sidebar.selectbox("Periodicidad", ["Diaria", "Semanal", "Mensual"], index=0)
risk_free_rate = st.sidebar.number_input(
    "Tasa libre de riesgo anual",
    min_value=-1.0,
    max_value=1.0,
    value=0.04,
    step=0.005,
    format="%.4f",
)
capital = st.sidebar.number_input("Capital inicial", min_value=0.0, value=1_000_000.0, step=10_000.0)
objective = st.sidebar.selectbox(
    "Objetivo de optimización",
    ["Maximizar Sharpe", "Minimizar volatilidad", "Maximizar rentabilidad"],
)

st.sidebar.header("2. Restricciones interactivas")
st.sidebar.caption("Define mínimos y máximos para rentabilidad, volatilidad y Sharpe.")

min_return, max_return = st.sidebar.slider(
    "Rentabilidad anualizada permitida",
    min_value=-1.00,
    max_value=2.00,
    value=(-0.10, 0.80),
    step=0.01,
    format="%.2f",
)

min_volatility, max_volatility = st.sidebar.slider(
    "Volatilidad anualizada permitida",
    min_value=0.00,
    max_value=2.00,
    value=(0.00, 0.90),
    step=0.01,
    format="%.2f",
)

min_sharpe, max_sharpe = st.sidebar.slider(
    "Sharpe permitido",
    min_value=-3.00,
    max_value=5.00,
    value=(-1.00, 3.00),
    step=0.05,
    format="%.2f",
)

min_weight, max_weight = st.sidebar.slider(
    "Peso por activo permitido",
    min_value=0.00,
    max_value=1.00,
    value=(0.00, 0.60),
    step=0.01,
    format="%.2f",
)

n_simulations = st.sidebar.slider("Portafolios simulados", 500, 10000, 3000, step=500)


# -----------------------------------------------------------------------------
# Validaciones y ejecución
# -----------------------------------------------------------------------------
if len(tickers) < 2:
    st.warning("Ingresa al menos dos tickers para optimizar el portafolio.")
    st.stop()

if start_date >= end_date:
    st.error("La fecha de inicio debe ser anterior a la fecha final.")
    st.stop()

if min_weight * len(tickers) > 1 or max_weight * len(tickers) < 1:
    st.error("Las restricciones de peso no permiten que la suma de pesos sea igual a 1.")
    st.stop()

with st.spinner("Descargando precios y calculando métricas..."):
    prices = download_prices(tickers, start_date, end_date)

if prices.empty or prices.shape[1] < 2:
    st.error("No se pudieron descargar suficientes datos. Revisa los tickers y el rango de fechas.")
    st.stop()

returns = calculate_returns(prices, periodicity)
annual_factor = returns.attrs.get("annual_factor", TRADING_DAYS)
mean_returns = returns.mean() * annual_factor
cov_matrix = returns.cov() * annual_factor
corr_matrix = returns.corr()
metrics_df = asset_metrics(returns, risk_free_rate)

result = optimize_portfolio(
    mean_returns=mean_returns,
    cov_matrix=cov_matrix,
    risk_free_rate=risk_free_rate,
    objective=objective,
    min_return=min_return,
    max_return=max_return,
    min_volatility=min_volatility,
    max_volatility=max_volatility,
    min_sharpe=min_sharpe,
    max_sharpe=max_sharpe,
    min_weight=min_weight,
    max_weight=max_weight,
)

frontier_df = simulate_portfolios(
    mean_returns=mean_returns,
    cov_matrix=cov_matrix,
    risk_free_rate=risk_free_rate,
    n_portfolios=n_simulations,
    min_weight=min_weight,
    max_weight=max_weight,
)

feasible_df = frontier_df[
    (frontier_df["Rentabilidad"] >= min_return)
    & (frontier_df["Rentabilidad"] <= max_return)
    & (frontier_df["Volatilidad"] >= min_volatility)
    & (frontier_df["Volatilidad"] <= max_volatility)
    & (frontier_df["Sharpe"] >= min_sharpe)
    & (frontier_df["Sharpe"] <= max_sharpe)
].copy()

# -----------------------------------------------------------------------------
# Resultados principales
# -----------------------------------------------------------------------------
if result.success:
    st.success(result.message)
else:
    st.warning(
        "No se encontró una solución óptima con las restricciones actuales. "
        "Se muestra un portafolio equiponderado como referencia. "
        f"Detalle técnico: {result.message}"
    )

kpi_1, kpi_2, kpi_3, kpi_4 = st.columns(4)
kpi_1.metric("Rentabilidad esperada", f"{result.expected_return:.2%}")
kpi_2.metric("Volatilidad esperada", f"{result.volatility:.2%}")
kpi_3.metric("Sharpe", f"{result.sharpe:.2f}")
kpi_4.metric("Capital", f"${capital:,.0f}")

weights_df = pd.DataFrame(
    {
        "Activo": mean_returns.index,
        "Peso óptimo": result.weights,
        "Asignación monetaria": result.weights * capital,
    }
)

summary_df = pd.DataFrame(
    [
        {"Métrica": "Rentabilidad esperada", "Valor": result.expected_return},
        {"Métrica": "Volatilidad esperada", "Valor": result.volatility},
        {"Métrica": "Sharpe", "Valor": result.sharpe},
        {"Métrica": "Tasa libre de riesgo", "Valor": risk_free_rate},
        {"Métrica": "Capital inicial", "Valor": capital},
    ]
)

left, right = st.columns([1, 1])
with left:
    st.subheader("Pesos óptimos")
    st.dataframe(
        weights_df.style.format({"Peso óptimo": "{:.2%}", "Asignación monetaria": "${:,.2f}"}),
        use_container_width=True,
    )

with right:
    st.subheader("Composición del portafolio")
    fig_pie = px.pie(weights_df, names="Activo", values="Peso óptimo", hole=0.45)
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(fig_pie, use_container_width=True)

# -----------------------------------------------------------------------------
# Frontera eficiente
# -----------------------------------------------------------------------------
st.subheader("Frontera eficiente y restricciones")

if frontier_df.empty:
    st.info("No se generaron portafolios aleatorios con las restricciones de peso seleccionadas.")
else:
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=frontier_df["Volatilidad"],
            y=frontier_df["Rentabilidad"],
            mode="markers",
            name="Portafolios simulados",
            marker=dict(
                size=6,
                color=frontier_df["Sharpe"],
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Sharpe"),
                opacity=0.45,
            ),
            text=[f"Sharpe: {s:.2f}" for s in frontier_df["Sharpe"]],
        )
    )

    if not feasible_df.empty:
        fig.add_trace(
            go.Scatter(
                x=feasible_df["Volatilidad"],
                y=feasible_df["Rentabilidad"],
                mode="markers",
                name="Portafolios dentro de restricciones",
                marker=dict(size=7, symbol="circle-open"),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[result.volatility],
            y=[result.expected_return],
            mode="markers",
            name="Portafolio óptimo",
            marker=dict(size=16, symbol="star"),
            text=[f"Sharpe: {result.sharpe:.2f}"],
        )
    )

    fig.add_vrect(x0=min_volatility, x1=max_volatility, opacity=0.08, line_width=0)
    fig.add_hrect(y0=min_return, y1=max_return, opacity=0.08, line_width=0)

    fig.update_layout(
        xaxis_title="Volatilidad anualizada",
        yaxis_title="Rentabilidad anualizada",
        legend_title="Portafolios",
        height=620,
    )
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"Portafolios simulados dentro de las restricciones seleccionadas: "
        f"{len(feasible_df):,} de {len(frontier_df):,}."
    )

# -----------------------------------------------------------------------------
# Métricas detalladas
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["Métricas por activo", "Covarianzas", "Correlaciones", "Precios y rendimientos"]
)

with tab1:
    st.dataframe(
        metrics_df.style.format(
            {
                "Rentabilidad anualizada": "{:.2%}",
                "Volatilidad anualizada": "{:.2%}",
                "Sharpe": "{:.2f}",
            }
        ),
        use_container_width=True,
    )

with tab2:
    st.dataframe(cov_matrix.style.format("{:.6f}"), use_container_width=True)

with tab3:
    st.dataframe(corr_matrix.style.format("{:.2f}"), use_container_width=True)
    fig_corr = px.imshow(corr_matrix, text_auto=True, aspect="auto", title="Mapa de correlaciones")
    st.plotly_chart(fig_corr, use_container_width=True)

with tab4:
    st.write("Precios descargados")
    st.dataframe(prices.tail(20), use_container_width=True)
    st.write("Rendimientos calculados")
    st.dataframe(returns.tail(20), use_container_width=True)

# -----------------------------------------------------------------------------
# Descarga
# -----------------------------------------------------------------------------
st.subheader("Descarga de resultados")
excel_bytes = build_excel_download(weights_df, metrics_df, cov_matrix, corr_matrix, summary_df)
st.download_button(
    label="Descargar resultados en Excel",
    data=excel_bytes,
    file_name="resultados_markowitz.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

st.caption(
    "Nota: Los resultados dependen de los datos disponibles en Yahoo Finance, del rango de fechas "
    "y de las restricciones seleccionadas. Este modelo es analítico y no constituye recomendación de inversión."
)
