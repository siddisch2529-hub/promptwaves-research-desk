"""Live NSE market data fetching via yfinance and Evidence Ledger construction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Any, Dict, List, Optional

import pandas as pd
import yfinance as yf

from src.config import BENCHMARK_NAME, BENCHMARK_TICKER
from src.schemas import EvidenceItem


@dataclass
class MarketSnapshot:
    """Container for live yfinance metrics, OHLCV history, benchmark series, and Evidence Ledger."""

    ticker: str
    company_name: str
    sector: str
    industry: str
    currency: str
    fetched_at_ist: str
    history: pd.DataFrame
    benchmark_history: pd.DataFrame
    metrics: Dict[str, Any]
    yfinance_news: List[Dict[str, str]]
    evidence_ledger: List[EvidenceItem]


def normalize_indian_ticker(raw_ticker: str) -> str:
    """Ensure an Indian equity symbol defaults to .NS unless .NS, .BO, or ^ index is given."""
    cleaned = raw_ticker.strip().upper()
    if not cleaned:
        return "RELIANCE.NS"
    if cleaned.startswith("^") or cleaned.endswith(".NS") or cleaned.endswith(".BO"):
        return cleaned
    return f"{cleaned}.NS"


def _safe_float(val: Any) -> Optional[float]:
    try:
        if val is None or pd.isna(val):
            return None
        f = float(val)
        return None if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return None


def _pct_return(series: pd.Series, lookback_bars: int) -> Optional[float]:
    if series is None or len(series) <= lookback_bars:
        return None
    latest = _safe_float(series.iloc[-1])
    prev = _safe_float(series.iloc[-1 - lookback_bars])
    if latest is None or prev is None or prev == 0:
        return None
    return ((latest - prev) / prev) * 100.0


def _compute_atr_14(df: pd.DataFrame) -> Optional[float]:
    if df is None or len(df) < 15:
        return None
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean().iloc[-1]
    return _safe_float(atr)


def _compute_beta(stock_close: pd.Series, bench_close: pd.Series, window: int = 90) -> Optional[float]:
    if stock_close is None or bench_close is None:
        return None
    joined = pd.concat(
        [stock_close.pct_change().rename("stock"), bench_close.pct_change().rename("bench")],
        axis=1,
    ).dropna()
    if len(joined) < 20:
        return None
    recent = joined.tail(window)
    var_bench = recent["bench"].var()
    if var_bench is None or var_bench == 0 or pd.isna(var_bench):
        return None
    cov = recent["stock"].cov(recent["bench"])
    return _safe_float(cov / var_bench)


def _parse_yf_news(raw_news: Optional[List[Dict[str, Any]]], limit: int = 5) -> List[Dict[str, str]]:
    """Support both legacy yfinance flat news dicts and newer nested 'content' dicts."""
    parsed: List[Dict[str, str]] = []
    if not raw_news:
        return parsed

    for item in raw_news[:limit]:
        if not isinstance(item, dict):
            continue
        content = item.get("content") if isinstance(item.get("content"), dict) else item
        title = str(content.get("title") or "").strip()
        if not title:
            continue

        provider = content.get("provider")
        if isinstance(provider, dict):
            publisher = str(provider.get("displayName") or "Yahoo Finance").strip()
        else:
            publisher = str(content.get("publisher") or "Yahoo Finance").strip()

        pub_date = str(content.get("pubDate") or content.get("providerPublishTime") or "").strip()
        if pub_date.isdigit():
            try:
                pub_date = datetime.fromtimestamp(int(pub_date), tz=timezone.utc).strftime("%Y-%m-%d")
            except (OSError, ValueError):
                pass
        elif "T" in pub_date:
            pub_date = pub_date.split("T")[0]

        summary = str(content.get("summary") or "").strip()
        if len(summary) > 220:
            summary = summary[:217].rstrip() + "..."

        parsed.append(
            {
                "title": title,
                "publisher": publisher,
                "date": pub_date or "Recent",
                "summary": summary,
            }
        )
    return parsed


def format_inr_crores(amount_inr: Optional[float]) -> str:
    """Format large INR values into Crores (1 Cr = 10,000,000)."""
    if amount_inr is None:
        return "N/A"
    crores = amount_inr / 1e7
    return f"₹{crores:,.0f} Cr"


def fetch_market_snapshot(raw_ticker: str) -> MarketSnapshot:
    """Fetch live NSE stock & Nifty 50 data via yfinance and build the Evidence Ledger."""
    symbol = normalize_indian_ticker(raw_ticker)
    ticker_obj = yf.Ticker(symbol)
    bench_obj = yf.Ticker(BENCHMARK_TICKER)

    history = ticker_obj.history(period="1y", interval="1d", auto_adjust=True)
    if history is None or history.empty:
        raise ValueError(
            f"No live price data found for '{symbol}' on Yahoo Finance. "
            "Verify the NSE symbol (e.g., RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS)."
        )

    bench_history = bench_obj.history(period="1y", interval="1d", auto_adjust=True)

    try:
        info: Dict[str, Any] = ticker_obj.info or {}
    except Exception:
        info = {}

    try:
        raw_news = ticker_obj.news or []
    except Exception:
        raw_news = []

    close = history["Close"].dropna()
    volume = history["Volume"].dropna() if "Volume" in history.columns else pd.Series(dtype=float)

    ltp = _safe_float(close.iloc[-1])
    if ltp is None:
        raise ValueError(f"Unable to read latest closing price for {symbol}.")

    prev_close = _safe_float(close.iloc[-2]) if len(close) >= 2 else None
    ret_1d = _pct_return(close, 1)
    ret_1w = _pct_return(close, 5)
    ret_4w = _pct_return(close, 20)
    ret_3m = _pct_return(close, 63)
    ret_1y = _pct_return(close, len(close) - 1) if len(close) > 20 else None

    bench_close = bench_history["Close"].dropna() if bench_history is not None and not bench_history.empty else pd.Series(dtype=float)
    bench_ret_4w = _pct_return(bench_close, 20)
    bench_ret_3m = _pct_return(bench_close, 63)
    bench_ret_1y = _pct_return(bench_close, len(bench_close) - 1) if len(bench_close) > 20 else None

    alpha_4w = (ret_4w - bench_ret_4w) if (ret_4w is not None and bench_ret_4w is not None) else None
    alpha_3m = (ret_3m - bench_ret_3m) if (ret_3m is not None and bench_ret_3m is not None) else None

    sma_20 = _safe_float(close.rolling(20).mean().iloc[-1]) if len(close) >= 20 else None
    sma_50 = _safe_float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else None
    sma_200 = _safe_float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None

    daily_returns = close.pct_change().dropna()
    vol_30d = (
        _safe_float(daily_returns.tail(30).std() * math.sqrt(252) * 100.0)
        if len(daily_returns) >= 15
        else None
    )
    atr_14 = _compute_atr_14(history)
    atr_14_pct = ((atr_14 / ltp) * 100.0) if (atr_14 is not None and ltp > 0) else None
    beta = _compute_beta(close, bench_close)

    high_52w = _safe_float(info.get("fiftyTwoWeekHigh")) or _safe_float(history["High"].max())
    low_52w = _safe_float(info.get("fiftyTwoWeekLow")) or _safe_float(history["Low"].min())
    dist_from_52w_high_pct = (((ltp - high_52w) / high_52w) * 100.0) if (high_52w and high_52w > 0) else None

    latest_vol = _safe_float(volume.iloc[-1]) if len(volume) >= 1 else None
    avg_vol_20d = _safe_float(volume.tail(20).mean()) if len(volume) >= 5 else None
    vol_ratio = (latest_vol / avg_vol_20d) if (latest_vol is not None and avg_vol_20d and avg_vol_20d > 0) else None

    trailing_pe = _safe_float(info.get("trailingPE"))
    forward_pe = _safe_float(info.get("forwardPE"))
    pb_ratio = _safe_float(info.get("priceToBook"))
    market_cap = _safe_float(info.get("marketCap"))
    dividend_yield_raw = _safe_float(info.get("dividendYield"))
    dividend_yield_pct = (
        dividend_yield_raw * 100.0
        if (dividend_yield_raw is not None and dividend_yield_raw < 1.0)
        else dividend_yield_raw
    )
    roe_raw = _safe_float(info.get("returnOnEquity"))
    roe_pct = (roe_raw * 100.0) if (roe_raw is not None and abs(roe_raw) < 2.0) else roe_raw
    rev_growth_raw = _safe_float(info.get("revenueGrowth"))
    rev_growth_pct = (
        rev_growth_raw * 100.0
        if (rev_growth_raw is not None and abs(rev_growth_raw) < 3.0)
        else rev_growth_raw
    )
    debt_to_equity = _safe_float(info.get("debtToEquity"))

    company_name = str(info.get("longName") or info.get("shortName") or symbol).strip()
    sector = str(info.get("sector") or "Indian Equities").strip()
    industry = str(info.get("industry") or "NSE Listed").strip()
    currency = str(info.get("currency") or "INR").strip()

    parsed_news = _parse_yf_news(raw_news, limit=5)

    metrics: Dict[str, Any] = {
        "ltp": ltp,
        "prev_close": prev_close,
        "ret_1d": ret_1d,
        "ret_1w": ret_1w,
        "ret_4w": ret_4w,
        "ret_3m": ret_3m,
        "ret_1y": ret_1y,
        "bench_ret_4w": bench_ret_4w,
        "bench_ret_3m": bench_ret_3m,
        "bench_ret_1y": bench_ret_1y,
        "alpha_4w": alpha_4w,
        "alpha_3m": alpha_3m,
        "sma_20": sma_20,
        "sma_50": sma_50,
        "sma_200": sma_200,
        "vol_30d": vol_30d,
        "atr_14": atr_14,
        "atr_14_pct": atr_14_pct,
        "beta": beta,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "dist_from_52w_high_pct": dist_from_52w_high_pct,
        "latest_vol": latest_vol,
        "avg_vol_20d": avg_vol_20d,
        "vol_ratio": vol_ratio,
        "trailing_pe": trailing_pe,
        "forward_pe": forward_pe,
        "pb_ratio": pb_ratio,
        "market_cap": market_cap,
        "dividend_yield_pct": dividend_yield_pct,
        "roe_pct": roe_pct,
        "rev_growth_pct": rev_growth_pct,
        "debt_to_equity": debt_to_equity,
    }

    ledger = _build_evidence_ledger(symbol, company_name, sector, metrics, parsed_news)

    return MarketSnapshot(
        ticker=symbol,
        company_name=company_name,
        sector=sector,
        industry=industry,
        currency=currency,
        fetched_at_ist=datetime.now().strftime("%Y-%m-%d %H:%M"),
        history=history,
        benchmark_history=bench_history,
        metrics=metrics,
        yfinance_news=parsed_news,
        evidence_ledger=ledger,
    )


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val:+.2f}%" if val is not None else "N/A"


def _fmt_num(val: Optional[float], suffix: str = "") -> str:
    return f"{val:,.2f}{suffix}" if val is not None else "N/A"


def _build_evidence_ledger(
    symbol: str,
    company_name: str,
    sector: str,
    m: Dict[str, Any],
    parsed_news: List[Dict[str, str]],
) -> List[EvidenceItem]:
    """Construct an immutable, citation-tagged Evidence Ledger from yfinance metrics & news."""
    items: List[EvidenceItem] = [
        EvidenceItem(
            evidence_id="YF-LTP",
            source_type="yfinance_metric",
            label=f"Latest Trading Price ({symbol})",
            value_or_snippet=f"₹{m['ltp']:,.2f} (1D change: {_fmt_pct(m['ret_1d'])})",
        ),
        EvidenceItem(
            evidence_id="YF-4W-ALPHA",
            source_type="yfinance_metric",
            label=f"4-Week (20D) Return vs {BENCHMARK_NAME}",
            value_or_snippet=(
                f"{symbol}: {_fmt_pct(m['ret_4w'])} vs {BENCHMARK_NAME}: {_fmt_pct(m['bench_ret_4w'])} "
                f"(4W Alpha: {_fmt_pct(m['alpha_4w'])})"
            ),
        ),
        EvidenceItem(
            evidence_id="YF-3M-1Y",
            source_type="yfinance_metric",
            label=f"3-Month & 1-Year Momentum vs {BENCHMARK_NAME}",
            value_or_snippet=(
                f"3M: {_fmt_pct(m['ret_3m'])} vs Nifty {_fmt_pct(m['bench_ret_3m'])} "
                f"(3M Alpha: {_fmt_pct(m['alpha_3m'])}); 1Y: {_fmt_pct(m['ret_1y'])} "
                f"vs Nifty {_fmt_pct(m['bench_ret_1y'])}"
            ),
        ),
        EvidenceItem(
            evidence_id="YF-TREND-SMA",
            source_type="yfinance_metric",
            label="Moving Averages (20D / 50D / 200D SMA)",
            value_or_snippet=(
                f"LTP ₹{m['ltp']:,.2f} | 20D SMA: ₹{_fmt_num(m['sma_20'])} | "
                f"50D SMA: ₹{_fmt_num(m['sma_50'])} | 200D SMA: ₹{_fmt_num(m['sma_200'])}"
            ),
        ),
        EvidenceItem(
            evidence_id="YF-52W-RANGE",
            source_type="yfinance_metric",
            label="52-Week High / Low & Drawdown",
            value_or_snippet=(
                f"52W Low: ₹{_fmt_num(m['low_52w'])} | 52W High: ₹{_fmt_num(m['high_52w'])} | "
                f"Distance from 52W High: {_fmt_pct(m['dist_from_52w_high_pct'])}"
            ),
        ),
        EvidenceItem(
            evidence_id="YF-VOL-BETA",
            source_type="yfinance_metric",
            label="Volatility, 14D ATR & Beta vs Nifty 50",
            value_or_snippet=(
                f"30D Annualized Volatility: {_fmt_num(m['vol_30d'], '%')} | "
                f"14D ATR: ₹{_fmt_num(m['atr_14'])} ({_fmt_num(m['atr_14_pct'], '%')}) | "
                f"90D Beta vs Nifty 50: {_fmt_num(m['beta'])}"
            ),
        ),
        EvidenceItem(
            evidence_id="YF-VOLUME",
            source_type="yfinance_metric",
            label="Trading Volume vs 20D Average",
            value_or_snippet=(
                f"Latest Volume: {m['latest_vol']:,.0f} | 20D Avg: {m['avg_vol_20d']:,.0f} | "
                f"Volume Ratio: {_fmt_num(m['vol_ratio'], 'x')}"
                if m["latest_vol"] is not None and m["avg_vol_20d"] is not None
                else "Volume data unavailable"
            ),
        ),
        EvidenceItem(
            evidence_id="YF-VALUATION",
            source_type="yfinance_metric",
            label="Valuation & Market Cap",
            value_or_snippet=(
                f"{company_name} ({sector}) | Market Cap: {format_inr_crores(m['market_cap'])} | "
                f"Trailing P/E: {_fmt_num(m['trailing_pe'])} | Forward P/E: {_fmt_num(m['forward_pe'])} | "
                f"P/B: {_fmt_num(m['pb_ratio'])}"
            ),
        ),
        EvidenceItem(
            evidence_id="YF-FUNDAMENTALS",
            source_type="yfinance_metric",
            label="Profitability, Growth & Leverage",
            value_or_snippet=(
                f"Revenue Growth (YoY): {_fmt_pct(m['rev_growth_pct'])} | "
                f"ROE: {_fmt_num(m['roe_pct'], '%')} | "
                f"Debt/Equity: {_fmt_num(m['debt_to_equity'])} | "
                f"Dividend Yield: {_fmt_num(m['dividend_yield_pct'], '%')}"
            ),
        ),
    ]

    for idx, news in enumerate(parsed_news, start=1):
        snippet = f"[{news['date']} | {news['publisher']}] {news['title']}"
        if news["summary"]:
            snippet += f" — {news['summary']}"
        items.append(
            EvidenceItem(
                evidence_id=f"YF-NEWS-{idx}",
                source_type="yfinance_news",
                label=f"Yahoo Finance Headline #{idx}",
                value_or_snippet=snippet,
            )
        )

    return items


def append_validated_user_news_to_ledger(
    ledger: List[EvidenceItem],
    raw_news_text: str,
    sanitized_summary: Optional[str],
) -> List[EvidenceItem]:
    """Return a new Evidence Ledger including the validated user news snippet."""
    cleaned = " ".join(raw_news_text.strip().split())
    if not cleaned:
        return list(ledger)
    excerpt = cleaned[:420] + ("..." if len(cleaned) > 420 else "")
    summary_part = f" (Verified summary: {sanitized_summary})" if sanitized_summary else ""
    new_item = EvidenceItem(
        evidence_id="USER-NEWS-1",
        source_type="validated_user_news",
        label="User-Submitted News (Passed Security Filter)",
        value_or_snippet=f"\"{excerpt}\"{summary_part}",
    )
    return list(ledger) + [new_item]
