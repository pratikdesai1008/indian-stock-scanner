import json
import os
import time
from datetime import datetime, timedelta, timezone
from typing import List, Literal, Optional

import requests
import yfinance as yf
from dotenv import load_dotenv
from google import genai
from google.genai import errors
from nse import NSE
from pydantic import BaseModel, Field

load_dotenv()

IST = timezone(timedelta(hours=5, minutes=30))

MODELS_TO_TRY = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]

CATALYST_KEYWORDS = [
    "order", "award", "contract", "bagged", "loa", "letter of award",
    "financial results", "quarterly results", "acquisition", "merger",
    "expansion", "approval", "usfda", "joint venture", "mou",
    "capacity", "capex", "dividend", "buyback", "bonus", "split",
]

NOISE_KEYWORDS = [
    "allotment of equity shares", "esop", "closure of trading window",
    "newspaper publication", "certificate under regulation 74(5)",
    "reappointment of", "change in directorate", "loss of share certificate",
]


class StockPick(BaseModel):
    symbol: str = Field(description="NSE Ticker Symbol")
    company_name: str
    catalyst_type: Literal[
        "Order Win", "Earnings", "Expansion/Approval", "Corporate Action", "Other"
    ]
    headline_summary: str = Field(description="Concise 1-sentence summary of the filing")
    materiality_analysis: str = Field(
        description="How significant the catalyst is relative to Market Cap and trend"
    )
    conviction_score: int = Field(
        description="Score from 1 to 10 based on financial impact and technical setup"
    )
    risk_note: str = Field(description="Key risk or caveat to watch at market open")


class DailyReport(BaseModel):
    generated_at_ist: str
    market_summary: str = Field(description="Brief overview of overnight corporate catalysts")
    top_picks: List[StockPick] = Field(description="Top 5 to 7 highest-conviction bullish stocks")


def generate_with_retry(
    client: genai.Client, prompt: str, config=None, retries_per_model: int = 4
):
    for model_name in MODELS_TO_TRY:
        for attempt in range(1, retries_per_model + 1):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
            except errors.ServerError as e:
                if e.code == 503 and attempt < retries_per_model:
                    wait_sec = 4 * attempt
                    print(
                        f"[503] {model_name} busy. Retrying in {wait_sec}s "
                        f"(attempt {attempt}/{retries_per_model})..."
                    )
                    time.sleep(wait_sec)
                else:
                    print(
                        f"[Warn] {model_name} server error ({e.code}). Trying next model..."
                    )
                    break
            except errors.ClientError as e:
                print(
                    f"[Warn] {model_name} client error ({e.code}). Trying next model..."
                )
                break

    raise RuntimeError("All Gemini models failed or were unavailable after retries.")


def fetch_catalyst_filings(days_back: int = 1, max_items: int = 35):
    print(f"Fetching NSE corporate announcements (lookback: {days_back} day(s))...")
    os.makedirs("./nse_data", exist_ok=True)
    nse = NSE(download_folder="./nse_data")

    now_ist = datetime.now(IST)
    start_date = now_ist - timedelta(days=days_back)

    announcements = nse.announcements(
        index="equities", from_date=start_date, to_date=now_ist
    )
    candidates = []
    seen_symbols = set()

    for item in announcements:
        symbol = (item.get("symbol") or "").strip()
        subject = (item.get("desc") or "").strip()
        details = (item.get("attchmntText") or "").strip()
        combined_lower = f"{subject} {details}".lower()

        if not symbol or symbol in seen_symbols:
            continue
        if any(noise in combined_lower for noise in NOISE_KEYWORDS):
            continue
        if any(kw in combined_lower for kw in CATALYST_KEYWORDS):
            candidates.append({
                "symbol": symbol,
                "company_name": item.get("sm_name") or symbol,
                "subject": subject,
                "details": details[:800],
                "timestamp": item.get("an_dt") or "",
            })
            seen_symbols.add(symbol)

    print(
        f"Found {len(candidates)} candidate catalyst filings out of "
        f"{len(announcements)} total."
    )
    return candidates[:max_items]


def enrich_with_quant_metrics(
    candidates, min_mcap_cr: float = 100.0, min_avg_vol: int = 25000
):
    print("Enriching candidates with Market Cap, liquidity, and 50-DMA...")
    enriched = []

    for stock in candidates:
        symbol = stock["symbol"]
        try:
            ticker = yf.Ticker(f"{symbol}.NS")
            hist = ticker.history(period="3mo")
            info = ticker.info or {}

            if hist.empty or len(hist) < 20:
                continue

            last_close = round(float(hist["Close"].iloc[-1]), 2)
            avg_vol_20d = int(hist["Volume"].tail(20).mean())
            mcap_cr = round(float(info.get("marketCap") or 0) / 1e7, 2)

            dma_50: Optional[float] = None
            trend_status = "Insufficient 50-day history"
            if len(hist) >= 50:
                val = hist["Close"].rolling(50).mean().iloc[-1]
                if val == val:  # guards against NaN
                    dma_50 = round(float(val), 2)
                    trend_status = (
                        "Above 50-DMA (Uptrend)"
                        if last_close >= dma_50
                        else "Below 50-DMA (Pullback/Downtrend)"
                    )

            if mcap_cr < min_mcap_cr or avg_vol_20d < min_avg_vol:
                continue

            stock["quant"] = {
                "last_close_inr": last_close,
                "market_cap_crores": mcap_cr,
                "dma_50": dma_50,
                "trend_status": trend_status,
                "avg_daily_volume_20d": avg_vol_20d,
            }
            enriched.append(stock)
        except Exception:
            continue

    print(f"{len(enriched)} stocks passed liquidity & market cap filters.")
    return enriched


def rank_top_picks(enriched_stocks, now_ist_str: str) -> str:
    print("Scoring and ranking top 5 to 7 stocks with Gemini...")
    client = genai.Client()

    prompt = f"""
    You are an equity research analyst preparing an 8:00 AM IST pre-market watchlist
    of 5 to 7 stocks with strong positive catalysts for the Indian stock market (NSE).
    Set `generated_at_ist` to "{now_ist_str}".

    Instructions:
    1. Select 5 to 7 stocks with genuine positive catalysts (order wins, strong earnings/margins,
       major approvals/expansions, or favorable corporate actions). Do not select routine filings.
    2. Compare deal/news size against `market_cap_crores` when values are mentioned.
    3. Factor in `trend_status` and liquidity (`avg_daily_volume_20d`).
    4. Give each pick a `conviction_score` from 1 to 10 and an objective `risk_note`.

    Candidates:
    {json.dumps(enriched_stocks, indent=2)}
    """

    response = generate_with_retry(
        client,
        prompt=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": DailyReport,
            "temperature": 0.2,
        },
    )
    return response.text


def send_s25_alert(report_json_str: str):
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    if not topic:
        print("[Info] NTFY_TOPIC not set; skipping push notification.")
        return

    data = json.loads(report_json_str)
    picks = data.get("top_picks", [])
    picks_line = ", ".join(
        f"#{i + 1} {p.get('symbol')} ({p.get('conviction_score')}/10)"
        for i, p in enumerate(picks[:7])
    )
    body = f"{picks_line}\n{data.get('market_summary', '')[:200]}"
    dashboard_url = os.environ.get("DASHBOARD_URL", "").strip()

    headers = {
        "Title": "NSE 8:00 AM Pre-Market Picks",
        "Priority": "high",
        "Tags": "chart_with_upwards_trend",
    }
    if dashboard_url:
        headers["Click"] = dashboard_url

    try:
        resp = requests.post(
            f"https://ntfy.sh/{topic}",
            data=body.encode("utf-8"),
            headers=headers,
            timeout=15,
        )
        resp.raise_for_status()
        print(f"[ntfy] Push alert sent to topic '{topic}'.")
    except Exception as e:
        print(f"[Warn] Failed to send ntfy notification: {e}")


def main():
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. Add it to .env or your environment."
        )

    now_ist = datetime.now(IST)
    now_ist_str = now_ist.strftime("%Y-%m-%d %H:%M IST")

    # On Mondays (weekday == 0), look back 3 days to catch Friday evening & weekend filings
    days_back = 3 if now_ist.weekday() == 0 else 1

    candidates = fetch_catalyst_filings(days_back=days_back, max_items=35)
    enriched = enrich_with_quant_metrics(candidates)

    if not enriched:
        print("No stocks passed the catalyst and liquidity filters.")
        return

    report_json = rank_top_picks(enriched, now_ist_str)
    with open("daily_picks.json", "w", encoding="utf-8") as f:
        f.write(report_json)

    print("\nSaved top picks to daily_picks.json:\n")
    print(report_json)

    send_s25_alert(report_json)


if __name__ == "__main__":
    main()