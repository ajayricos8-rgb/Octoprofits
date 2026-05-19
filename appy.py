import streamlit as st
import numpy as np
import pandas as pd
import json
import asyncio
import websockets
import threading
import time
from collections import Counter

# Set up global web app layout configurations
st.set_page_config(page_title="Deriv Quantum Analyser Pro", layout="wide")

# Initialize global application states securely across screen re-renders
if 'tick_history' not in st.session_state:
    st.session_state.tick_history = []
if 'digit_history' not in st.session_state:
    st.session_state.digit_history = []
if 'bot_logs' not in st.session_state:
    st.session_state.bot_logs = []
if 'is_running' not in st.session_state:
    st.session_state.is_running = False
if 'last_processed_tick_time' not in st.session_state:
    st.session_state.last_processed_tick_time = 0

# Mapping UI human-readable names to Deriv API Asset System symbols
ASSET_MAPPING = {
    "Volatility 10 (1s) Index": "1HZ10V",
    "Volatility 10 Index": "R_10",
    "Volatility 75 Index": "R_75",
    "Volatility 100 Index": "R_100",
    "Jump 50 Index": "JD50"
}

# -------------------------------------------------------------
# CORE MATHEMATICAL ANALYSIS & INDICATORS
# -------------------------------------------------------------
def calculate_rsi(prices, period=14):
    if len(prices) < period + 1:
        return 50
    deltas = np.diff(prices)
    seed = deltas[:period]
    up = seed[seed >= 0].sum() / period
    down = -seed[seed < 0].sum() / period
    rs = up / down if down != 0 else 0
    rsi = np.zeros_like(prices)
    rsi[:period] = 100. - 100. / (1. + rs)

    for i in range(period, len(prices)):
        delta = deltas[i - 1]
        if delta > 0:
            upval = delta
            downval = 0.
        else:
            upval = 0.
            downval = -delta
        up = (up * (period - 1) + upval) / period
        down = (down * (period - 1) + downval) / period
        rs = up / down if down != 0 else 0
        rsi[i] = 100. - 100. / (1. + rs)
    return rsi[-1]

def calculate_bollinger_bands(prices, period=20, num_std=2):
    if len(prices) < period:
        return prices[-1], prices[-1], prices[-1]
    sma = np.mean(prices[-period:])
    std = np.std(prices[-period:])
    return sma + (num_std * std), sma, sma - (num_std * std)

def calculate_macd(prices, slow=26, fast=12, signal=9):
    if len(prices) < slow:
        return 0, 0, 0
    df = pd.Series(prices)
    exp1 = df.ewm(span=fast, adjust=False).mean()
    exp2 = df.ewm(span=slow, adjust=False).mean()
    macd_line = exp1 - exp2
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line.iloc[-1], signal_line.iloc[-1], histogram.iloc[-1]

# -------------------------------------------------------------
# DETAILED SIGNAL PREDICTION ENGINE
# -------------------------------------------------------------
def run_prediction_models(ticks, digits):
    predictions = {}
    if len(ticks) < 30:
        return {"Status": "Gathering more market data data..."}
    
    # Rise/Fall prediction via Technical Alignment
    rsi = calculate_rsi(ticks)
    _, _, macd_hist = calculate_macd(ticks)
    if rsi < 30 and macd_hist > 0:
        predictions["Rise/Fall"] = ("RISE", "High probability oversold structural reversal.")
    elif rsi > 70 and macd_hist < 0:
        predictions["Rise/Fall"] = ("FALL", "High probability overbought trend exhaustion.")
    else:
        predictions["Rise/Fall"] = ("NEUTRAL", "Market displaying non-directional consolidation.")

    # Over/Under Digit Probability Metrics
    last_digits_subset = digits[-25:] if len(digits) >= 25 else digits
    under_count = sum(1 for d in last_digits_subset if d < 5)
    if under_count > 16:
        predictions["Over/Under"] = ("PREDICT OVER 4", "Low digits statistical saturation. Mean snapback expected.")
    elif under_count < 8:
        predictions["Over/Under"] = ("PREDICT UNDER 5", "High digits statistical saturation. Mean snapback expected.")
    else:
        predictions["Over/Under"] = ("NEUTRAL", "Balanced distribution across middle boundaries.")

    # Only Ups / Only Downs Path Predictor
    recent_direction = np.diff(ticks[-5:])
    if all(x > 0 for x in recent_direction):
        predictions["Only Ups/Downs"] = ("ONLY DOWNS", "Exhaustive consecutive climb detected. Local drop incoming.")
    elif all(x < 0 for x in recent_direction):
        predictions["Only Ups/Downs"] = ("ONLY UPS", "Exhaustive consecutive drop detected. Local spike incoming.")
    else:
        predictions["Only Ups/Downs"] = ("NEUTRAL", "Choppy direction shifts. Avoid multi-step path positions.")
        
    return predictions

# -------------------------------------------------------------
# THE 11 ALGORITHMIC STRATEGIES ENGINE
# -------------------------------------------------------------
def execute_strategy_logic(strategy_id, ticks, digits):
    if len(ticks) < 50:
        return "⏳ INITIALIZING BUFFER - Collecting tick history..."
        
    last_digit = digits[-1]
    counts = Counter(digits[-50:])
    for i in range(10):
        if i not in counts: counts[i] = 0
    ranked_digits = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    
    dom_digit = ranked_digits[0][0]
    sec_digit = ranked_digits[1][0]
    
    # Check if the dominant digit's presence is strictly rising compared to the previous tick state
    prev_counts = Counter(digits[-51:-1])
    is_dom_rising = counts[dom_digit] > prev_counts[dom_digit]
    
    # Adaptive rule override check
    target_digit = dom_digit if is_dom_rising else sec_digit

    # Strategy 1: Adaptive 2nd Digit Rebound (Matches)
    if strategy_id == "Adaptive 2nd Digit Rebound":
        if target_digit not in digits[-9:]:
            return f"🟢 BUY MATCHES on Digit [{target_digit}]"
            
    # Strategy 2: Adaptive 2nd Digit Momentum (Matches)
    elif strategy_id == "Adaptive 2nd Digit Momentum":
        if digits[-4:].count(target_digit) >= 2:
            return f"🟢 BUY MATCHES on Digit [{target_digit}]"

    # Strategy 3: Mean Reversion Over/Under
    elif strategy_id == "Mean Reversion Over/Under":
        if sum(1 for d in digits[-15:] if d <= 2) >= 7:
            return "🟢 BUY OVER 2"
        elif sum(1 for d in digits[-15:] if d >= 7) >= 7:
            return "🟢 BUY UNDER 7"

    # Strategy 4: RSI Extreme Scalper
    elif strategy_id == "RSI Extreme Scalper":
        rsi = calculate_rsi(ticks)
        if rsi > 82: return "🔴 BUY FALL"
        if rsi < 18: return "🟢 BUY RISE"

    # Strategy 5: Bollinger Band Breakout
    elif strategy_id == "Bollinger Band Breakout":
        upper, _, lower = calculate_bollinger_bands(ticks)
        if ticks[-1] > upper: return "🔴 BUY LOWER"
        if ticks[-1] < lower: return "🟢 BUY HIGHER"

    # Strategy 6: MACD Velocity Chaser
    elif strategy_id == "MACD Velocity Chaser":
        _, _, hist = calculate_macd(ticks)
        prev_hist = calculate_macd(ticks[:-1])[2]
        if hist > 0 and prev_hist <= 0: return "🟢 BUY RISE"
        if hist < 0 and prev_hist >= 0: return "🔴 BUY FALL"

    # Strategy 7: Martingale Digit Differs
    elif strategy_id == "Martingale Digit Differs":
        coldest_digit = ranked_digits[-1][0]
        return f"🟢 BUY DIFFERS from [{coldest_digit}]"

    # Strategy 8: EMA Golden Cross Engine
    elif strategy_id == "EMA Golden Cross Engine":
        ema_fast = pd.Series(ticks).ewm(span=7).mean().iloc[-1]
        ema_slow = pd.Series(ticks).ewm(span=14).mean().iloc[-1]
        if ema_fast > ema_slow: return "🟢 BUY RISE"
        if ema_fast < ema_slow: return "🔴 BUY FALL"

    # Strategy 9: Path-Dependent Step Rider
    elif strategy_id == "Path-Dependent Step Rider":
        if all(x > 0 for x in np.diff(ticks[-4:])): return "🔴 BUY ONLY DOWNS"
        if all(x < 0 for x in np.diff(ticks[-4:])): return "🟢 BUY ONLY UPS"

    # Strategy 10: Consecutive Digit Flip
    elif strategy_id == "Consecutive Digit Flip":
        evens = sum(1 for d in digits[-5:] if d % 2 == 0)
        if evens == 5: return "🟢 BUY ODD"
        if evens == 0: return "🟢 BUY EVEN"

    # Strategy 11: Tick Volatility Squeeze
    elif strategy_id == "Tick Volatility Squeeze":
        upper, _, lower = calculate_bollinger_bands(ticks)
        band_width = upper - lower
        if band_width < (ticks[-1] * 0.0005):
            return "🟢 BUY HIGHER/LOWER SQUEEZE"

    return "⏳ SCANNING - Market conditions neutral..."

# -------------------------------------------------------------
# LIVE ASYNCHRONOUS DERIV WEBSOCKET HANDLER
# -------------------------------------------------------------
async def run_deriv_live_stream(api_token, asset_symbol):
    app_id = "1089"  # Default global public app_id for custom applications
    uri = f"wss://ws.derivws.com/websockets/v3?app_id={app_id}"
    
    try:
        async with websockets.connect(uri) as websocket:
            # 1. Dispatch Authorization Request Payload
            auth_payload = {"authorize": api_token}
            await websocket.send(json.dumps(auth_payload))
            
            auth_raw = await websocket.recv()
            auth_res = json.loads(auth_raw)
            
            if "error" in auth_res:
                st.session_state.bot_logs.insert(0, f"❌ Token Rejection Error: {auth_res['error']['message']}")
                st.session_state.is_running = False
                return
                
            st.session_state.bot_logs.insert(0, f"✅ Handshake Complete. Authorized Account: {auth_res['authorize']['email']}")
            
            # 2. Dispatch Live Asset Telemetry Subscription
            sub_payload = {"ticks": asset_symbol}
            await websocket.send(json.dumps(sub_payload))
            
            # 3. Endless Processing Loop for Incoming Telemetry Messages
            while st.session_state.is_running:
                raw_msg = await websocket.recv()
                msg_data = json.loads(raw_msg)
                
                if "tick" in msg_data:
                    tick_price = float(msg_data["tick"]["quote"])
                    # Safely convert price float to accurate string representation and extract last char
                    price_str = str(msg_data["tick"]["quote"])
                    tick_digit = int(price_str[-1])
                    
                    st.session_state.tick_history.append(tick_price)
                    st.session_state.digit_history.append(tick_digit)
                    
                    # Clean arrays regularly to prevent browser memory leaks
                    if len(st.session_state.tick_history) > 120:
                        st.session_state.tick_history.pop(0)
                        st.session_state.digit_history.pop(0)
                        
                    st.session_state.last_processed_tick_time = time.time()
                    
                elif "error" in msg_data:
                    st.session_state.bot_logs.insert(0, f"⚠️ Server Warning: {msg_data['error']['message']}")
                    
    except Exception as e:
        st.session_state.bot_logs.insert(0, f"❌ WebSocket Disconnected: {str(e)}")
        st.session_state.is_running = False

def start_async_thread(api_token, asset_symbol):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(run_deriv_live_stream(api_token, asset_symbol))
    loop.close()

# -------------------------------------------------------------
# GRAPHICAL INTERFACE PRESENTATION LAYER
# -------------------------------------------------------------
st.title("⚡ Deriv Quantum Analyser & Algorithmic Armory")
st.markdown("---")

# Navigation Controller Sidebar
st.sidebar.header("🕹️ Global Controls")
api_token_input = st.sidebar.text_input("Deriv API Token Setup", type="password", help="Input your authorized Read or Trade token from account settings.")
ui_asset_selection = st.sidebar.selectbox("Synthetic Indices Selection", list(ASSET_MAPPING.keys()))
mapped_asset_code = ASSET_MAPPING[ui_asset_selection]

col_start, col_stop = st.sidebar.columns(2)

if col_start.button("START ENGINE", use_container_width=True):
    if not api_token_input:
        st.sidebar.error("Authentication Token required before executing live data sub routines.")
    elif not st.session_state.is_running:
        st.session_state.is_running = True
        # Clear out historical arrays to receive clean structural streams
        st.session_state.tick_history = []
        st.session_state.digit_history = []
        # Launch the independent network daemon background worker thread
        threading.Thread(
            target=start_async_thread, 
            args=(api_token_input, mapped_asset_code), 
            daemon=True
        ).start()

if col_stop.button("STOP ENGINE", use_container_width=True):
    st.session_state.is_running = False
    st.session_state.bot_logs.insert(0, "🛑 Algorithmic core requested global system halt sequence.")

st.sidebar.markdown("---")
selected_bot = st.sidebar.selectbox("Select Bot Deployment Strategy", [
    "Adaptive 2nd Digit Rebound", "Adaptive 2nd Digit Momentum", "Mean Reversion Over/Under",
    "RSI Extreme Scalper", "Bollinger Band Breakout", "MACD Velocity Chaser",
    "Martingale Digit Differs", "EMA Golden Cross Engine", "Path-Dependent Step Rider",
    "Consecutive Digit Flip", "Tick Volatility Squeeze"
])
stake = st.sidebar.number_input("Trading Stake Amount ($)", min_value=0.35, value=1.0, step=0.5)

# Primary Grid Dashboard Setup
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📊 Live Telemetry Dashboard")
    if len(st.session_state.tick_history) > 0:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Live Tick Price", f"{st.session_state.tick_history[-1]:.2f}")
        m2.metric("Calculated RSI (14)", f"{calculate_rsi(st.session_state.tick_history):.1f}")
        m3.metric("Terminal Digit Focus", f"{st.session_state.digit_history[-1]}")
        
        counts = Counter(st.session_state.digit_history[-50:])
        most_common = counts.most_common(2)
        m4.metric("Dominant #1 Digit", f"{most_common[0][0]}" if len(most_common) > 0 else "-")
        
        # Display structural streaming layout line data
        st.line_chart(st.session_state.tick_history[-40:])
        
        st.markdown("#### 🔢 Terminal Digit Intensity Breakdown (Last 50 Ticks)")
        df_pcts = pd.DataFrame([{"Digit": str(i), "Percentage": (counts[i]/len(st.session_state.digit_history[-50:]))*100} for i in range(10)])
        st.bar_chart(df_pcts.set_index("Digit"))
    else:
        st.info("System Standby. Input your private Deriv token and hit 'START ENGINE' to initialize WebSocket handshakes.")

with col2:
    st.subheader("🧠 Multi-Contract Predictions")
    if len(st.session_state.tick_history) >= 30:
        preds = run_prediction_models(st.session_state.tick_history, st.session_state.digit_history)
        for key, val in preds.items():
            st.markdown(f"**{key} Matrix:**")
            if "NEUTRAL" in val[0]:
                st.warning(f"⚠️ {val[0]} \n\n {val[1]}")
            else:
                st.success(f"🎯 {val[0]} \n\n {val[1]}")
            st.markdown("---")
    else:
        st.caption("Awaiting live stream pricing signals to build mathematical trend prediction buffers...")

st.markdown("---")
st.subheader("🤖 Live Algorithmic Deployment Status")

if st.session_state.is_running:
    current_signal = execute_strategy_logic(selected_bot, st.session_state.tick_history, st.session_state.digit_history)
    
    # Log valid structural buy signals instantly when detected
    if current_signal and "BUY" in current_signal:
        log_entry = f"[{time.strftime('%H:%M:%S')}] Strategy: {selected_bot} -> Triggered {current_signal}"
        # Prevent identical signal log duplicates on identical ticks
        if not st.session_state.bot_logs or st.session_state.bot_logs[0] != log_entry:
            st.session_state.bot_logs.insert(0, log_entry)
            
            # --- WEB-SOCKET REAL CONTRACT EXECUTION PLACEHOLDER ---
            # To execute actual market contracts automatically, you can pass the authorized websocket
            # instance handle down into this thread scope loop and execute payloads formatted as:
            # {"buy": 1, "price": stake, "parameters": {"amount": stake, "basis": "stake", "contract_type": "MATCHES", "currency": "USD", "duration": 1, "duration_unit": "t", "symbol": mapped_asset_code, "barrier": str(target_digit)}}
            # ------------------------------------------------------

    if len(st.session_state.bot_logs) > 20:
        st.session_state.bot_logs.pop()

    st.info(f"⚡ Currently Executing System Architecture Strategy: **{selected_bot}**")
    st.markdown(f"**Live Engine Output Evaluation:** `{current_signal}`")
else:
    st.error("Algorithmic deployment infrastructure currently disengaged. Turn on the Global Control Engine.")

st.markdown("#### 📋 Live Active Execution Log Matrix")
if st.session_state.bot_logs:
    for log in st.session_state.bot_logs:
        st.code(log)
else:
    st.caption("System monitoring channels idling. Active trade alerts will display here instantly.")

# Force reactive structural screen layout update loops if streaming thread is engaged
if st.session_state.is_running:
    time.sleep(0.5)
    st.rerun()

