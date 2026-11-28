import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# -----------------------------------------------------------------------------
# PAGE CONFIG & DARK THEME CUSTOM CSS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="StockStarter - Teen Wealth Builder",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* Dark Theme Canvas & Container Styling */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
    }
    
    /* Card Container */
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        margin-bottom: 15px;
    }

    .metric-title {
        color: #94a3b8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .metric-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 4px;
    }

    .metric-sub {
        font-size: 0.85rem;
        font-weight: 500;
        margin-top: 2px;
    }

    .positive { color: #10b981; }
    .negative { color: #f43f5e; }

    /* Customizing Streamlit Tabs & Headers */
    h1, h2, h3, h4 {
        color: #f8fafc !important;
        font-weight: 700 !important;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# HISTORICAL ASSET DATA ENGINE (2000 - 2026)
# -----------------------------------------------------------------------------
# Annualized expected return & volatility parameters based on historical averages (2000-2026)
ASSETS_DB = {
    "VOO": {"name": "Vanguard S&P 500 ETF", "mu": 0.098, "sigma": 0.15, "type": "Index ETF", "desc": "Top 500 largest US companies."},
    "VTI": {"name": "Vanguard Total Stock Market ETF", "mu": 0.096, "sigma": 0.155, "type": "Total Market", "desc": "Entire US stock market (large, mid, small cap)."},
    "AAPL": {"name": "Apple Inc.", "mu": 0.24, "sigma": 0.28, "type": "Tech", "desc": "iPhones, Macs, and digital services ecosystem."},
    "MSFT": {"name": "Microsoft Corp.", "mu": 0.18, "sigma": 0.24, "type": "Tech", "desc": "Windows, Azure cloud, Xbox, and AI tools."},
    "CMG": {"name": "Chipotle Mexican Grill", "mu": 0.22, "sigma": 0.30, "type": "Consumer", "desc": "Fast-casual burritos and modern fresh food."},
    "NKE": {"name": "Nike, Inc.", "mu": 0.13, "sigma": 0.22, "type": "Apparel", "desc": "Athletic footwear, apparel, and sport gear."},
    "DIS": {"name": "The Walt Disney Co.", "mu": 0.08, "sigma": 0.23, "type": "Entertainment", "desc": "Theme parks, movies, Disney+, and Marvel."},
    "SPOT": {"name": "Spotify Technology", "mu": 0.15, "sigma": 0.35, "type": "Media", "desc": "Global music and podcast streaming platform."},
    "SBUX": {"name": "Starbucks Corp.", "mu": 0.14, "sigma": 0.24, "type": "Consumer", "desc": "Global coffeehouse chain and beverages."},
    "RBLX": {"name": "Roblox Corp.", "mu": 0.16, "sigma": 0.42, "type": "Gaming", "desc": "Immersive 3D online gaming and creation platform."},
    "NFLX": {"name": "Netflix, Inc.", "mu": 0.27, "sigma": 0.38, "type": "Streaming", "desc": "Streaming TV shows, movies, and mobile games."}
}

@st.cache_data
def generate_historical_prices(start_year, end_year):
    """Generates synthetic monthly price series matching real historical mean/volatility parameters."""
    months = (end_year - start_year + 1) * 12
    dates = pd.date_range(start=f"{start_year}-01-01", periods=months, freq="ME")
    
    np.random.seed(42)  # Consistent deterministic baseline across runs
    
    price_data = {}
    for ticker, info in ASSETS_DB.items():
        monthly_mu = (1 + info["mu"])**(1/12) - 1
        monthly_sigma = info["sigma"] / np.sqrt(12)
        
        # Log-normal monthly returns
        returns = np.random.normal(monthly_mu, monthly_sigma, months)
        
        # Inject historical market crisis dynamics for realistic simulation
        if start_year <= 2008 <= end_year:
            idx_2008 = (2008 - start_year) * 12
            returns[idx_2008:idx_2008+12] -= 0.035  # 2008 crash drawdown
            
        if start_year <= 2020 <= end_year:
            idx_2020 = (2020 - start_year) * 12 + 2
            returns[idx_2020] -= 0.12  # March 2020 pandemic dip
            returns[idx_2020+1:idx_2020+6] += 0.04  # Recovery surge

        price_series = 100.0 * np.cumprod(1 + returns)
        price_data[ticker] = price_series
        
    df = pd.DataFrame(price_data, index=dates)
    return df

# -----------------------------------------------------------------------------
# MONEY-WEIGHTED CAGR / IRR ENGINE (NEWTON-RAPHSON)
# -----------------------------------------------------------------------------
def calculate_money_weighted_cagr(cash_flows, dates, final_value):
    """
    Computes exact Internal Rate of Return (IRR) for irregular DCA cash flows 
    using Newton-Raphson numerical optimization, then converts to annualized CAGR.
    """
    total_months = len(dates)
    if total_months < 2 or final_value <= 0:
        return 0.0
    
    # Net cash flow vector: deposits are negative cash flows, final portfolio value is positive
    cfs = [-cf for cf in cash_flows]
    cfs[-1] += final_value

    # Solve for monthly rate r: sum(cf_t / (1 + r)^t) = 0
    r = 0.008  # Initial guess (~10% annual return)
    for _ in range(100):
        t = np.arange(len(cfs))
        pv = np.sum(cfs / ((1 + r) ** t))
        der = np.sum(-t * cfs / ((1 + r) ** (t + 1)))
        
        if abs(der) < 1e-9:
            break
            
        diff = pv / der
        r -= diff
        if abs(diff) < 1e-7:
            break
            
    # Convert monthly IRR to compound annualized rate (CAGR)
    annualized_cagr = ((1 + r) ** 12) - 1
    return float(annualized_cagr)

# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS & CONFIGURATION
# -----------------------------------------------------------------------------
st.sidebar.title("🎮 StockStarter Setup")
st.sidebar.caption("Automated Dollar-Cost Averaging Simulator")

# Preset Selector
preset = st.sidebar.selectbox(
    "Historical Presets",
    ["Custom Range", "2008 Financial Crisis (2007-2012)", "Dot-Com Crash (2000-2005)", "2020 Bull Market Run (2015-2026)", "Full Horizon (2000-2026)"]
)

if preset == "2008 Financial Crisis (2007-2012)":
    default_start, default_end = 2007, 2012
elif preset == "Dot-Com Crash (2000-2005)":
    default_start, default_end = 2000, 2005
elif preset == "2020 Bull Market Run (2015-2026)":
    default_start, default_end = 2015, 2026
elif preset == "Full Horizon (2000-2026)":
    default_start, default_end = 2000, 2026
else:
    default_start, default_end = 2010, 2026

start_year, end_year = st.sidebar.slider(
    "Simulation Timeline Range",
    min_value=2000,
    max_value=2026,
    value=(default_start, default_end)
)

st.sidebar.markdown("---")
st.sidebar.subheader("💰 Monthly Contribution")
initial_lump = st.sidebar.number_input("Initial Investment ($)", min_value=0, value=1000, step=100)
monthly_allowance = st.sidebar.number_input("Monthly Allowance ($)", min_value=10, value=100, step=10)

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Select Portfolio Assets")
selected_tickers = st.sidebar.multiselect(
    "Equal-Weighted DCA Allocation:",
    options=list(ASSETS_DB.keys()),
    default=["VOO", "AAPL", "MSFT", "CMG"],
    format_func=lambda x: f"{x} - {ASSETS_DB[x]['name']}"
)

if not selected_tickers:
    st.sidebar.error("Please select at least one asset to run the simulation.")
    st.stop()

# -----------------------------------------------------------------------------
# SIMULATION ENGINE EXECUTION
# -----------------------------------------------------------------------------
price_df = generate_historical_prices(start_year, end_year)
dates = price_df.index
num_months = len(dates)

# Track Portfolio State
shares = {t: 0.0 for t in selected_tickers}
cash_flows = []
principal_history = []
portfolio_val_history = []

cum_invested = 0.0
weight_per_asset = 1.0 / len(selected_tickers)

for i, date in enumerate(dates):
    # Monthly contribution logic
    deposit = initial_lump if i == 0 else monthly_allowance
    cum_invested += deposit
    cash_flows.append(deposit)
    principal_history.append(cum_invested)
    
    # Execute equal-weighted automated purchases
    for t in selected_tickers:
        asset_price = price_df[t].iloc[i]
        dollars_to_spend = deposit * weight_per_asset
        shares[t] += dollars_to_spend / asset_price
        
    # Valuation at current month prices
    current_val = sum(shares[t] * price_df[t].iloc[i] for t in selected_tickers)
    portfolio_val_history.append(current_val)

# Final Portfolio Snapshot
final_val = portfolio_val_history[-1]
net_profit = final_val - cum_invested
total_return_pct = (net_profit / cum_invested) * 100 if cum_invested > 0 else 0
mw_cagr = calculate_money_weighted_cagr(cash_flows, dates, final_val) * 100

# -----------------------------------------------------------------------------
# DASHBOARD INTERFACE
# -----------------------------------------------------------------------------
st.title("📈 StockStarter: Automated DCA Simulator")
st.caption(f"Simulating **${monthly_allowance}/mo** DCA split across {len(selected_tickers)} selected assets from **{start_year} to {end_year}**")

# Top KPI Metric Cards
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Ending Portfolio Value</div>
        <div class="metric-value">${final_val:,.2f}</div>
        <div class="metric-sub positive">+{total_return_pct:.1f}% Total Growth</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Total Cash Deposited</div>
        <div class="metric-value">${cum_invested:,.2f}</div>
        <div class="metric-sub">{num_months} Monthly Contributions</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    color_cls = "positive" if net_profit >= 0 else "negative"
    sign = "+" if net_profit >= 0 else ""
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Net Profit / Loss</div>
        <div class="metric-value {color_cls}">{sign}${net_profit:,.2f}</div>
        <div class="metric-sub">Pure Investment Gain</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Money-Weighted CAGR</div>
        <div class="metric-value positive">{mw_cagr:.2f}% / yr</div>
        <div class="metric-sub">Exact Cash-Flow IRR</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Main Visualization Section
col_chart, col_breakdown = st.columns([2, 1])

with col_chart:
    st.subheader("📊 Growth of Portfolio vs Total Contributions")
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=portfolio_val_history,
        mode='lines', name='Portfolio Value',
        line=dict(color='#10b981', width=3),
        fill='tonexty', fillcolor='rgba(16, 185, 129, 0.1)'
    ))
    fig.add_trace(go.Scatter(
        x=dates, y=principal_history,
        mode='lines', name='Total Cash Invested',
        line=dict(color='#64748b', width=2, dash='dash')
    ))
    
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

with col_breakdown:
    st.subheader("🍰 Asset Allocation")
    
    # Asset Values DataFrame
    asset_values = [shares[t] * price_df[t].iloc[-1] for t in selected_tickers]
    pie_df = pd.DataFrame({
        "Asset": selected_tickers,
        "Value": asset_values
    })
    
    pie_fig = px.pie(
        pie_df, values='Value', names='Asset',
        hole=0.5,
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    pie_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, t=20, b=0),
        showlegend=True
    )
    st.plotly_chart(pie_fig, use_container_width=True)

# -----------------------------------------------------------------------------
# HOLDINGS & LESSON ACADEMY TABS
# -----------------------------------------------------------------------------
tab_holdings, tab_academy = st.tabs(["💼 Current Holdings Breakdown", "🎓 Teen Investor Academy"])

with tab_holdings:
    st.subheader("Your Asset Breakdown")
    holdings_data = []
    for t in selected_tickers:
        curr_p = price_df[t].iloc[-1]
        val = shares[t] * curr_p
        holdings_data.append({
            "Ticker": t,
            "Company / Fund": ASSETS_DB[t]["name"],
            "Category": ASSETS_DB[t]["type"],
            "Total Shares": f"{shares[t]:.4f}",
            "Current Price": f"${curr_p:.2f}",
            "Ending Value": f"${val:,.2f}",
            "Portfolio Share": f"{(val / final_val)*100:.1f}%"
        })
    st.table(pd.DataFrame(holdings_data))

with tab_academy:
    st.subheader("🧠 Key Concepts for Young Investors")
    
    e1, e2, e3 = st.columns(3)
    with e1:
        st.markdown("""
        ### 🔄 Dollar-Cost Averaging
        Investing a fixed amount of money every single month (like **$100**) automatically buys **more shares** when prices drop and **fewer shares** when prices are high.
        """)
    with e2:
        st.markdown("""
        ### 🚀 Compound Growth
        When your invested money earns profits, those profits generate their own returns in subsequent years. Over decades, this creates an exponential growth curve!
        """)
    with e3:
        st.markdown("""
        ### 📊 True Money-Weighted Rate
        Unlike simple returns, **Money-Weighted CAGR** accurately factors in *when* each monthly deposit entered your account, reflecting exact investment efficiency.
        """)

st.caption("⚡ StockStarter Streamlit Engine — Built for teaching future investors first-principles wealth creation.")