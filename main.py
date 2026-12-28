"""TradePilot AI v2.0 — All-in-One Trading Co-Pilot Backend (FastAPI, Zero-Cost Render Ready).
Features:
1. AI Chart Scanner + AI Double-Check Verdict + High-Impact News Risk Filter (Gemini Vision)
2. Describe-Strategy-in-Words -> MetaTrader 5 (.mq5) & TradingView Pine Script v5 (.pine) Builder
3. 10,000-Run Monte Carlo Time Machine Simulator (Pure Python)
"""
import json
import math
import os
import random
import re
from pathlib import Path
from typing import List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="TradePilot AI Co-Pilot by Shaikh Shahbaz", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChartAnalyzeRequest(BaseModel):
    image_base64: str
    mime_type: str = "image/jpeg"
    notes: Optional[str] = ""
    style: Optional[str] = "Intraday / Swing"
    ai_double_check: bool = True
    news_filter: bool = True
    gemini_key: Optional[str] = ""


class StrategyGenerateRequest(BaseModel):
    description: str = Field(..., min_length=5, max_length=3000)
    platform: str = "mql5"  # "mql5" or "pinescript"
    symbol: str = "XAUUSD"
    timeframe: str = "15m"
    sl_pct: float = Field(0.35, gt=0.01, le=20.0)
    tp_pct: float = Field(0.70, gt=0.01, le=50.0)
    risk_pct: float = Field(1.0, gt=0.05, le=10.0)
    include_trailing_stop: bool = True
    include_news_filter: bool = True
    gemini_key: Optional[str] = ""


class SimulationRequest(BaseModel):
    direction: str = "LONG"
    entry: float = Field(..., gt=0)
    stop_loss: float = Field(..., gt=0)
    take_profit: float = Field(..., gt=0)
    volatility_pct: float = Field(0.65, gt=0.01, le=25.0)
    steps: int = Field(30, ge=5, le=120)
    num_runs: int = Field(10000, ge=500, le=10000)


CHART_SYSTEM_PROMPT = """You are an institutional technical chart analyst and risk auditor for educational trade journaling.
Analyze the uploaded trading chart screenshot carefully. Read the visible price axis, symbol, timeframe, candlesticks, trend structure, liquidity sweeps, order blocks / support & resistance zones, and indicators.
Then run an independent AI Double-Check audit (scoring the setup honestly from 1 to 10 and spotting any traps or counter-trend risks) and a macro News Risk Assessment for the detected asset (e.g. XAU/USD & USD pairs -> US CPI, NFP, FOMC, Powell speeches; EUR -> ECB; NIFTY -> RBI/Expiry; BTC -> US CPI/ETF flows).

Return ONLY a valid raw JSON object (no markdown fences, no extra commentary) with these exact keys:
{
  "pair": "string (e.g. XAU/USD, BTC/USD, NIFTY 50, EUR/USD)",
  "timeframe": "string (e.g. 15m, 1H, 4H, 1D)",
  "bias": "LONG or SHORT or NEUTRAL",
  "confidence": 78,
  "setup_score": 8,
  "verdict": "YES" or "CAUTION" or "NO",
  "double_check_reason": "1-2 sharp sentences auditing R:R quality, trend confluence, and biggest trap/fakeout risk.",
  "news_risk_level": "LOW" or "MEDIUM" or "HIGH",
  "news_events": ["US CPI / Core CPI", "FOMC / Fed Speech", "NFP Jobs Data"],
  "news_advice": "1 concise sentence advising how to handle session/macro volatility for this pair.",
  "order_type": "Market or Buy Limit or Sell Limit or Wait for Confirmation",
  "entry": 2650.50,
  "stop_loss": 2638.00,
  "tp1": 2670.00,
  "tp2": 2688.00,
  "risk_reward": "1:2.0",
  "key_support": "string with price zone",
  "key_resistance": "string with price zone",
  "structure_summary": "2-3 concise sentences explaining the trend, key structure, and why these levels make sense.",
  "invalidation": "1 sentence describing what invalidates this setup.",
  "checklist": [
    "Point 1",
    "Point 2",
    "Point 3"
  ]
}
Rules:
- entry, stop_loss, tp1, tp2 MUST be numeric floats matching the visible chart price scale.
- For LONG: stop_loss < entry < tp1 < tp2.
- For SHORT: tp2 < tp1 < entry < stop_loss.
- setup_score MUST be an integer from 1 to 10. verdict MUST be "YES" (score >= 7), "CAUTION" (5-6), or "NO" (<= 4).
- Never promise guaranteed profit; frame as technical chart analysis for educational use."""


STRATEGY_SYSTEM_PROMPT = """You are a Principal Quantitative Developer specializing in MetaTrader 5 (MQL5) Expert Advisors and TradingView Pine Script v5 strategies.
Convert the trader's plain-English strategy description into clean, complete, compilable, production-ready code with zero placeholder TODOs.

Return ONLY a valid raw JSON object (no markdown fences outside JSON) with these exact keys:
{
  "strategy_name": "Short clean title (e.g. EMA 9/21 Pullback Scalper)",
  "filename": "Clean filename ending in .mq5 or .pine (e.g. TradePilot_EMA_Scalper.mq5)",
  "platform": "MQL5 (MetaTrader 5)" or "Pine Script v5 (TradingView)",
  "summary": "2 concise sentences explaining how the automated strategy works.",
  "entry_rules": ["Rule 1", "Rule 2", "Rule 3"],
  "exit_rules": ["Rule 1", "Rule 2"],
  "risk_rules": ["Rule 1", "Rule 2"],
  "backtest_checklist": [
    "Checklist item 1",
    "Checklist item 2",
    "Checklist item 3",
    "Checklist item 4"
  ],
  "code": "Full, complete, properly indented source code as a single JSON string using \\n for newlines."
}

Coding Standards:
- If platform is mql5:
  * Include `#property strict`, `#property copyright "TradePilot AI by Shaikh Shahbaz"`, `#include <Trade\\Trade.mqh>`.
  * Use `CTrade trade;` with proper `input` parameters (LotSize / RiskPercent, SLPercent, TPPercent, MagicNumber, MaxSpreadPoints, SessionStartHour, SessionEndHour, UseTrailingStop, NewsPauseFilter).
  * Properly create indicator handles in `OnInit()`, release them in `OnDeinit()`, copy buffers in `OnTick()` on new bar, check existing positions by MagicNumber, normalize prices with `_Digits`, and execute `trade.Buy` / `trade.Sell`.
  * Must be valid MQL5 syntax (no MQL4 `OrderSend` / `iMA` direct value calls; always use `CopyBuffer`).
- If platform is pinescript:
  * Start with `//@version=5` and `strategy(..., overlay=true, default_qty_type=strategy.percent_of_equity, ...)`.
  * Include clean `input.*` settings for indicators, SL %, TP %, trailing stop toggle, and session/news avoidance window.
  * Plot key indicators and buy/sell markers clearly on chart, and execute `strategy.entry` and `strategy.exit`.
- Never claim guaranteed profits; include a short educational header comment."""


def _parse_json_safe(raw_text: str) -> Optional[dict]:
    txt = (raw_text or "").strip()
    if not txt:
        return None
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s*```$", "", txt)
    try:
        return json.loads(txt)
    except Exception:
        start = txt.find("{")
        end = txt.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(txt[start : end + 1])
            except Exception:
                return None
    return None


async def _discover_gemini_models(client: httpx.AsyncClient, api_key: str) -> List[str]:
    try:
        r = await client.get(f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}")
        if r.status_code != 200:
            return []
        models = r.json().get("models") or []
        valid = []
        for m in models:
            name = (m.get("name") or "").replace("models/", "")
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" in methods and "gemini" in name.lower() and "embedding" not in name.lower():
                valid.append(name)
        valid.sort(key=lambda x: (0 if "2.5-flash" in x.lower() else (1 if "flash" in x.lower() else 2), x))
        return valid[:5]
    except Exception:
        return []


@app.get("/api/health")
async def health():
    has_gemini = bool(os.getenv("GEMINI_API_KEY", "").strip())
    return {
        "status": "ok",
        "version": "2.0.0",
        "gemini_server_ready": has_gemini,
        "agents": ["SCAN", "VET", "NEWS", "RISK", "CODER"],
    }


@app.post("/api/analyze-chart")
async def analyze_chart(req: ChartAnalyzeRequest):
    api_key = (os.getenv("GEMINI_API_KEY") or req.gemini_key or "").strip()
    if not api_key:
        return {
            "ok": False,
            "error": "GEMINI_API_KEY is not configured. Add it in Render Environment Variables or ⚙️ API Key settings.",
        }

    b64 = req.image_base64.strip()
    if "," in b64:
        b64 = b64.split(",", 1)[1]

    user_text = f"Trading Style: {req.style or 'Intraday / Swing'}. "
    user_text += f"AI Double-Check Audit: {'ENABLED (be strict and realistic)' if req.ai_double_check else 'BASIC'}. "
    user_text += f"High-Impact News Filter: {'ENABLED (list relevant macro events like CPI, NFP, FOMC, RBI/ECB)' if req.news_filter else 'STANDARD'}. "
    if req.notes:
        user_text += f"Trader notes: {req.notes.strip()}. "
    user_text += "Extract exact price levels from the chart's right-side price scale and return strict JSON."

    payload_base = {
        "systemInstruction": {"parts": [{"text": CHART_SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": user_text},
                    {"inlineData": {"mimeType": req.mime_type or "image/jpeg", "data": b64}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 2400,
            "responseMimeType": "application/json",
        },
    }

    errors: List[str] = []
    async with httpx.AsyncClient(timeout=60.0) as client:
        discovered = await _discover_gemini_models(client, api_key)
        models = discovered or ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]

        for model in models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            try:
                r = await client.post(url, json=payload_base)
                if r.status_code == 200:
                    data = r.json()
                    cands = data.get("candidates") or []
                    raw_txt = ""
                    if cands:
                        for p in (cands[0].get("content") or {}).get("parts") or []:
                            if isinstance(p, dict) and p.get("text"):
                                raw_txt += p["text"]
                    parsed = _parse_json_safe(raw_txt)
                    if parsed:
                        return {"ok": True, "provider": f"Gemini Vision ({model})", "analysis": parsed}
                    errors.append(f"{model}: invalid JSON")
                else:
                    errors.append(f"{model}: HTTP {r.status_code}")
            except Exception as e:
                errors.append(f"{model}: {type(e).__name__}")

    return {"ok": False, "error": "Chart analysis failed: " + " | ".join(errors)}


@app.post("/api/generate-strategy")
async def generate_strategy(req: StrategyGenerateRequest):
    api_key = (os.getenv("GEMINI_API_KEY") or req.gemini_key or "").strip()
    if not api_key:
        return {
            "ok": False,
            "error": "GEMINI_API_KEY is not configured. Add it in Render Environment Variables or ⚙️ API Key settings.",
        }

    plat = "pinescript" if "pine" in (req.platform or "").lower() else "mql5"
    plat_label = "TradingView Pine Script v5 (.pine)" if plat == "pinescript" else "MetaTrader 5 MQL5 Expert Advisor (.mq5)"

    user_prompt = (
        f"Target Platform: {plat_label}\n"
        f"Symbol: {req.symbol.upper().strip()} | Timeframe: {req.timeframe.strip()}\n"
        f"Default Risk Controls: Stop Loss = {req.sl_pct}%, Take Profit = {req.tp_pct}%, Risk per Trade = {req.risk_pct}%\n"
        f"Include Trailing Stop Logic: {'YES' if req.include_trailing_stop else 'NO'}\n"
        f"Include Session/News Avoidance Guard: {'YES (skip high-volatility news window / outside session hours)' if req.include_news_filter else 'NO'}\n\n"
        f"Trader's Strategy Description:\n{req.description.strip()}\n\n"
        f"Generate the complete structured JSON response with compilable {plat.upper()} code."
    )

    payload_base = {
        "systemInstruction": {"parts": [{"text": STRATEGY_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.25,
            "maxOutputTokens": 6000,
            "responseMimeType": "application/json",
        },
    }

    errors: List[str] = []
    async with httpx.AsyncClient(timeout=75.0) as client:
        discovered = await _discover_gemini_models(client, api_key)
        models = discovered or ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]

        for model in models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            try:
                r = await client.post(url, json=payload_base)
                if r.status_code == 200:
                    data = r.json()
                    cands = data.get("candidates") or []
                    raw_txt = ""
                    if cands:
                        for p in (cands[0].get("content") or {}).get("parts") or []:
                            if isinstance(p, dict) and p.get("text"):
                                raw_txt += p["text"]
                    parsed = _parse_json_safe(raw_txt)
                    if parsed and parsed.get("code"):
                        return {"ok": True, "provider": f"Gemini Coder ({model})", "strategy": parsed}
                    errors.append(f"{model}: invalid JSON")
                else:
                    errors.append(f"{model}: HTTP {r.status_code}")
            except Exception as e:
                errors.append(f"{model}: {type(e).__name__}")

    return {"ok": False, "error": "Strategy generation failed: " + " | ".join(errors)}


@app.post("/api/simulate")
async def simulate_time_machine(req: SimulationRequest):
    direction = req.direction.upper().strip()
    if direction not in ("LONG", "SHORT"):
        raise HTTPException(status_code=400, detail="Direction must be LONG or SHORT")

    entry = float(req.entry)
    sl = float(req.stop_loss)
    tp = float(req.take_profit)

    if direction == "LONG" and not (sl < entry < tp):
        raise HTTPException(status_code=400, detail="For LONG setup, Stop Loss must be below Entry and Take Profit above Entry.")
    if direction == "SHORT" and not (tp < entry < sl):
        raise HTTPException(status_code=400, detail="For SHORT setup, Take Profit must be below Entry and Stop Loss above Entry.")

    sigma = max(0.0005, float(req.volatility_pct) / 100.0)
    drift = -0.5 * sigma * sigma
    steps = int(req.steps)
    num_runs = int(req.num_runs)
    is_long = direction == "LONG"

    tp_hits = 0
    sl_hits = 0
    open_count = 0
    tp_bars_sum = 0
    sl_bars_sum = 0
    finals: List[float] = []
    sample_paths: List[dict] = []
    step_buckets: List[List[float]] = [[] for _ in range(steps + 1)]

    gauss = random.gauss
    exp = math.exp
    dec = 2 if entry >= 50 else (4 if entry >= 1 else 5)

    for run in range(num_runs):
        price = entry
        hit = 0
        keep_path = run < 36
        if keep_path:
            path = [round(price, dec)]
        if run < 1200:
            step_buckets[0].append(price)

        for step in range(1, steps + 1):
            if hit == 0:
                price = price * exp(drift + sigma * gauss(0.0, 1.0))
                if is_long:
                    if price >= tp:
                        price = tp
                        hit = 1
                        tp_hits += 1
                        tp_bars_sum += step
                    elif price <= sl:
                        price = sl
                        hit = -1
                        sl_hits += 1
                        sl_bars_sum += step
                else:
                    if price <= tp:
                        price = tp
                        hit = 1
                        tp_hits += 1
                        tp_bars_sum += step
                    elif price >= sl:
                        price = sl
                        hit = -1
                        sl_hits += 1
                        sl_bars_sum += step
            if keep_path:
                path.append(round(price, dec))
            if run < 1200:
                step_buckets[step].append(price)

        if hit == 0:
            open_count += 1
        finals.append(price)
        if keep_path:
            sample_paths.append({"status": hit, "points": path})

    finals.sort()
    median_path = []
    p10_path = []
    p90_path = []
    for b in step_buckets:
        b.sort()
        n = len(b)
        median_path.append(round(b[n // 2], dec))
        p10_path.append(round(b[int(n * 0.1)], dec))
        p90_path.append(round(b[int(n * 0.9)], dec))

    risk_dist = abs(entry - sl)
    reward_dist = abs(tp - entry)
    rr_ratio = round(reward_dist / risk_dist, 2) if risk_dist > 0 else 0.0
    tp_prob = tp_hits / num_runs
    sl_prob = sl_hits / num_runs
    expected_r = round((tp_prob * rr_ratio) - (sl_prob * 1.0), 2)
    breakeven_winrate = round((1.0 / (1.0 + rr_ratio)) * 100.0, 1) if rr_ratio > 0 else 50.0

    return {
        "ok": True,
        "runs": num_runs,
        "steps": steps,
        "direction": direction,
        "entry": round(entry, dec),
        "stop_loss": round(sl, dec),
        "take_profit": round(tp, dec),
        "rr_ratio": rr_ratio,
        "breakeven_winrate_pct": breakeven_winrate,
        "target_first_pct": round(tp_prob * 100.0, 1),
        "stop_first_pct": round(sl_prob * 100.0, 1),
        "still_open_pct": round((open_count / num_runs) * 100.0, 1),
        "expected_r": expected_r,
        "avg_bars_to_tp": round(tp_bars_sum / tp_hits, 1) if tp_hits else 0,
        "avg_bars_to_sl": round(sl_bars_sum / sl_hits, 1) if sl_hits else 0,
        "median_final": round(finals[num_runs // 2], dec),
        "p10_final": round(finals[int(num_runs * 0.1)], dec),
        "p90_final": round(finals[int(num_runs * 0.9)], dec),
        "median_path": median_path,
        "p10_path": p10_path,
        "p90_path": p90_path,
        "sample_paths": sample_paths,
    }


@app.get("/manifest.json")
async def manifest():
    return {
        "name": "TradePilot AI by Shaikh Shahbaz",
        "short_name": "TradePilot",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#090D16",
        "theme_color": "#090D16",
        "description": "AI Chart Scanner, AI Double-Check & News Guard, MQL5/Pine Strategy Builder, 10K Time Machine & P&L Journal",
    }


@app.get("/")
async def root():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
