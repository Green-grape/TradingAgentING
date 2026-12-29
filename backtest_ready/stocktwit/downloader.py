import json
import logging
import time
from pathlib import Path
from datetime import datetime, timezone
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError, URLError
import random

TARGET_TICKERS = [
    "XOM",
    "SCCO",
    "GE",
    "ADP",
    "UBER",
    "TSLA",
    "NKE",
    "MCD",
    "AMZN",
    "WMT",
    "KO",
    "PG",
    "UNH",
    "LLY",
    "JPM",
    "BRK.A",
    "PGR",
    "MSFT",
    "AAPL",
    "NVDA",
    "TMUS",
    "GOOGL",
    "NEE",
    "WELL",
    "CBRE",
]

OUTPUT_DIR = Path("stocktwits_data")
MAX_PAGES = None  # None이면 API가 허용하는 끝까지
MIN_DELAY = 2.0
MAX_DELAY = 5.0
CYCLE_DELAY = 300  # 미완료 종목을 다시 시도하기 전 대기시간 (초)
LOG_PATH = OUTPUT_DIR / "downloader.log"
logger = logging.getLogger("stocktwits_downloader")


def random_delay():
    delay = random.uniform(MIN_DELAY, MAX_DELAY)
    logger.info("Sleeping %.2fs...", delay)
    time.sleep(delay)


_UA = "tradingagents/0.2 (+https://github.com/TauricResearch/TradingAgents)"

MAX_RETRIES = 5
MAX_403_RETRIES = 3

# 403 발생 시 재시도 대기시간 (초)
COOLDOWN_403 = [60, 120, 240]


def fetch_page(ticker, cursor=None):
    base_url = "https://api.stocktwits.com/api/2/" f"streams/symbol/{ticker}.json"

    params = {"max": cursor} if cursor is not None else {}
    url = base_url + ("?" + urlencode(params) if params else "")

    retries_403 = 0
    retries_other = 0

    while True:
        req = Request(
            url,
            headers={
                "User-Agent": _UA,
                "Accept": "application/json",
            },
        )

        try:
            with urlopen(req, timeout=20) as resp:
                return json.load(resp)

        except HTTPError as e:
            logger.warning("[%s] HTTP %s %s", ticker, e.code, e.reason)

            # 403: 잠시 대기 후 동일 커서 재시도
            if e.code == 403:
                if retries_403 >= MAX_403_RETRIES:
                    logger.warning(
                        f"[{ticker}] 403 persists after "
                        f"{MAX_403_RETRIES} retries. Stopping."
                    )
                    return None

                base_delay = COOLDOWN_403[retries_403]
                delay = base_delay * random.uniform(0.9, 1.1)

                retries_403 += 1

                logger.warning(
                    f"[{ticker}] 403 cooldown "
                    f"({retries_403}/{MAX_403_RETRIES}) "
                    f"{delay:.1f}s"
                )

                time.sleep(delay)
                continue

            # 429 및 서버 오류: 지수 백오프
            if e.code in (429, 500, 502, 503, 504):
                if retries_other >= MAX_RETRIES:
                    return None

                delay = min(300, 5 * (2**retries_other))

                retry_after = e.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    delay = max(delay, int(retry_after))

                delay *= random.uniform(0.9, 1.1)
                retries_other += 1

                logger.warning(f"[{ticker}] Retrying in {delay:.1f}s")
                time.sleep(delay)
                continue

            return None

        except (URLError, OSError, ValueError) as e:
            logger.warning(f"[{ticker}] Request error: {e}")

            if retries_other >= MAX_RETRIES:
                return None

            delay = min(120, 5 * (2**retries_other))
            delay *= random.uniform(0.9, 1.1)
            retries_other += 1

            time.sleep(delay)


def save_page(path, payload):
    temp_path = path.with_suffix(".json.tmp")

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    temp_path.replace(path)


def collect_ticker(ticker):
    ticker_dir = OUTPUT_DIR / ticker
    ticker_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(ticker_dir.glob("page_*.json"))

    cursor = None
    page = 1

    # 기존 파일에서 마지막 커서 복원
    if existing:
        last_file = existing[-1]

        with open(last_file, encoding="utf-8") as f:
            last = json.load(f)

        last_response = last["response"]
        last_cursor = last_response.get("cursor") or {}
        last_messages = last_response.get("messages") or []

        if not last_messages or last_cursor.get("more") is False:
            logger.info(f"[{ticker}] Already complete.")
            return True

        cursor = last_cursor.get("max")

        if cursor is None or str(cursor) == str(last.get("request_cursor")):
            logger.warning(f"[{ticker}] No valid next cursor.")
            return False

        page = int(last_file.stem.split("_")[-1]) + 1

        logger.info(f"[{ticker}] Resuming from page {page}")

    logger.info("Collecting %s", ticker)

    seen_cursors = set()

    while MAX_PAGES is None or page <= MAX_PAGES:
        data = fetch_page(ticker, cursor)

        if data is None:
            logger.warning(f"[{ticker}] Request failed. Stopping for this cycle.")
            return False

        messages = data.get("messages") or []
        cursor_info = data.get("cursor") or {}

        # 요청 1회당 JSON 파일 1개 즉시 저장
        payload = {
            "ticker": ticker,
            "page": page,
            "request_cursor": cursor,
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "response": data,
        }

        output_path = ticker_dir / f"page_{page:05d}.json"
        save_page(output_path, payload)

        logger.info(
            f"[{ticker}] Page {page} saved | "
            f"Messages: {len(messages)} | "
            f"Oldest: {messages[-1].get('created_at') if messages else None}"
        )

        if not messages:
            logger.info(f"[{ticker}] No more messages.")
            return True

        if cursor_info.get("more") is False:
            logger.info(f"[{ticker}] API reports no more pages.")
            return True

        next_cursor = cursor_info.get("max")

        if next_cursor is None:
            logger.warning(f"[{ticker}] No next cursor.")
            return False

        if str(next_cursor) == str(cursor):
            logger.warning(f"[{ticker}] Cursor unchanged.")
            return False

        if str(next_cursor) in seen_cursors:
            logger.warning(f"[{ticker}] Cursor loop detected.")
            return False

        seen_cursors.add(str(next_cursor))
        cursor = next_cursor

        page += 1
        random_delay()

    logger.info("[%s] Page limit reached for this cycle.", ticker)
    return False


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOG_PATH, encoding="utf-8"),
        ],
        force=True,
    )
    pending = list(TARGET_TICKERS)
    cycle = 0
    while pending:
        cycle += 1
        logger.info("Cycle %s started: %s ticker(s) pending.", cycle, len(pending))
        remaining = []
        for i, ticker in enumerate(pending, 1):
            logger.info("[%s/%s] %s", i, len(pending), ticker)
            if not collect_ticker(ticker):
                remaining.append(ticker)
            if i < len(pending):
                random_delay()
        pending = remaining
        if pending:
            logger.info(
                "Cycle %s finished. Retrying %s after %ss.",
                cycle,
                ", ".join(pending),
                CYCLE_DELAY,
            )
            time.sleep(CYCLE_DELAY)
    logger.info("Collection finished: all tickers complete.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Interrupted. Saved pages are preserved.")
