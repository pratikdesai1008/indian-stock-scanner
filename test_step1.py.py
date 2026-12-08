import os
import time
from datetime import datetime, timedelta
import yfinance as yf
from nse import NSE
from google import genai
from google.genai import errors

MODELS_TO_TRY = ["gemini-3.8-flash", "gemini-2.5-flash", "gemini-2.0-flash"]


def generate_with_retry(client: genai.Client, prompt: str, retries_per_model: int = 3):
    for model_name in MODELS_TO_TRY:
        for attempt in range(1, retries_per_model + 1):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
            except errors.ServerError as e:
                if e.code == 503 and attempt < retries_per_model:
                    wait_sec = 2**attempt
                    print(
                        f"[503] {model_name} busy. Retrying in {wait_sec}s "
                        f"(attempt {attempt}/{retries_per_model})..."
                    )
                    time.sleep(wait_sec)
                else:
                    print(f"[Warn] {model_name} server error ({e.code}). Trying next model...")
                    break
            except errors.ClientError as e:
                print(f"[Warn] {model_name} client error ({e.code}). Trying next model...")
                break

    raise RuntimeError("All Gemini models failed or were unavailable after retries.")


def main():
    # 1. Verify API Key
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Run: set GEMINI_API_KEY=your_api_key_here"
        )

    # 2. Fetch NSE equity announcements
    nse = NSE(download_folder="./nse_data")
    today = datetime.now()
    yesterday = today - timedelta(days=1)
    announcements = nse.announcements(index="equities", from_date=yesterday, to_date=today)
    print(f"[NSE] Fetched {len(announcements)} equity announcements.")

    sample_symbol = "RELIANCE"
    sample_headline = "Sample order win announcement"
    if announcements:
        sample_symbol = announcements[0].get("symbol") or sample_symbol
        sample_headline = announcements[0].get("desc") or sample_headline

    # 3. Fetch Market Cap and 50-DMA via yfinance
    ticker = yf.Ticker(f"{sample_symbol}.NS")
    hist = ticker.history(period="3mo")
    info = ticker.info or {}
    mcap_cr = round((info.get("marketCap") or 0) / 1e7, 2)
    dma_50 = round(hist["Close"].rolling(50).mean().iloc[-1], 2) if len(hist) >= 50 else None
    print(f"[yfinance] {sample_symbol}.NS -> Market Cap: ₹{mcap_cr} Cr | 50-DMA: {dma_50}")

    # 4. Classify headline with Gemini (with retry & model fallback)
    client = genai.Client()
    prompt = (
        "In one short sentence, classify whether this NSE corporate filing is "
        "bullish, bearish, or routine, and state why.\n"
        f"Stock: {sample_symbol}\n"
        f"Filing: {sample_headline}"
    )
    resp = generate_with_retry(client, prompt)
    print(f"[Gemini] {resp.text.strip()}")


if __name__ == "__main__":
    main()