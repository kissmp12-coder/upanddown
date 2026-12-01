#!/usr/bin/env python3
"""
업앤다운 호재 수집기 (hojae.py)
===============================
금융감독원 전자공시(DART) OpenAPI에서 코스피 상장사의 공시를 모아
호재 / 악재 / 실적 / 기타로 분류해 저장합니다. 업앤다운(upanddown.py)이 이 데이터를 읽어 예측에 씁니다.

  - 처음 실행: 과거 약 2년 반 치 공시를 한 번에 받습니다 (5~10분).
  - 이후 실행: 최근 며칠 치만 받아 덧붙입니다 (몇 초).
  - 저장 위치: data/dart/YYYY-MM.csv (월별), docs/hojae.json (오늘의 공시)

실행
  DART_API_KEY=발급받은키 python hojae.py --data data/dart --out docs

키가 없으면 아무것도 하지 않고 정상 종료합니다 (업앤다운은 공시 없이 동작).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

KST = ZoneInfo("Asia/Seoul")
API_URL = "https://opendart.fss.or.kr/api/list.json"
BACKFILL_DAYS = 900        # 처음 실행 시 받아올 기간(달력 기준 일수) — 업앤다운 시세 기간보다 약간 길게
WINDOW_DAYS = 89           # 회사를 지정하지 않으면 한 번에 3개월까지만 조회 가능
OVERLAP_DAYS = 3           # 매일 실행 시 겹쳐서 다시 받는 기간 (늦게 올라온 공시 보완)
TYPES = ("B", "I")         # B: 주요사항보고, I: 거래소공시
COLUMNS = ["rcept_dt", "rcept_no", "stock_code", "corp_name", "report_nm", "ty", "rm"]

# ─────────────────────────── 공시 분류 규칙 ───────────────────────────
# (분류, 성격[+1 호재 / -1 악재 / 0 중립], 보고서명에 들어가는 단어들) — 위에서부터 먼저 맞는 규칙 적용
RULES = [
    ("계약해지",   -1, ["공급계약해지", "계약해지"]),
    ("공급계약",    1, ["판매공급계약체결", "공급계약체결"]),
    ("자사주소각",  1, ["주식소각결정", "자기주식소각"]),
    ("자사주매입",  1, ["자기주식취득결정", "자기주식취득신탁계약체결결정"]),
    ("자사주처분", -1, ["자기주식처분결정"]),
    ("유상증자",   -1, ["유무상증자결정", "유상증자결정"]),
    ("무상증자",    1, ["무상증자결정"]),
    ("사채발행",   -1, ["전환사채권발행결정", "신주인수권부사채권발행결정", "교환사채권발행결정"]),
    ("감자",       -1, ["감자결정"]),
    ("기술·특허",   1, ["기술도입", "기술이전", "제휴계약체결", "특허권취득"]),
    ("소송·위험",  -1, ["횡령", "배임", "소송등의제기", "회생절차", "파산", "영업정지", "부도발생",
                       "불성실공시", "관리종목", "상장적격성", "감사의견"]),
    ("실적",        0, ["잠정실적", "영업실적", "매출액또는손익구조"]),
    ("배당",        0, ["배당결정"]),
    ("해명",        0, ["조회공시", "풍문또는보도에대한해명"]),
]
POS_CATS = [c for c, t, _ in RULES if t > 0]
NEG_CATS = [c for c, t, _ in RULES if t < 0]

STATUS_MSG = {
    "010": "등록되지 않은 키입니다. GitHub Secrets의 DART_API_KEY 값을 확인하세요.",
    "011": "사용할 수 없는 키입니다. OpenDART에서 키 상태를 확인하세요.",
    "012": "접근할 수 없는 IP입니다.",
    "020": "하루 요청 한도를 넘었습니다. 내일 다시 시도됩니다.",
    "800": "DART 시스템 점검 중입니다.",
    "901": "키 보유기간이 만료되었습니다. OpenDART에서 키를 다시 신청하세요.",
}


def log(msg: str) -> None:
    print(f"[{datetime.now(KST):%H:%M:%S}] [호재] {msg}", flush=True)


def _norm(name: str) -> str:
    s = re.sub(r"^\s*(\[[^\]]*\]\s*)+", "", str(name))   # 앞의 [기재정정] 같은 꼬리표 제거
    return re.sub(r"[\sㆍ·・,()（）]", "", s)


def is_correction(name: str) -> bool:
    """[기재정정], [발행조건확정] 같은 꼬리표가 붙은 후속 공시 — 새 사건이 아니므로 지표에서 제외"""
    return bool(re.match(r"^\s*\[[^\]]*\]", str(name)))


def classify(name: str) -> tuple[str, int]:
    s = _norm(name)
    for cat, tone, words in RULES:
        if any(w in s for w in words):
            return cat, tone
    return "기타", 0


# ─────────────────────────── 저장소 ───────────────────────────
def _state_path(data_dir: Path) -> Path:
    return data_dir / "_state.json"


def read_state(data_dir: Path) -> dict:
    try:
        return json.loads(_state_path(data_dir).read_text(encoding="utf-8"))
    except Exception:
        return {}


def read_raw(data_dir: Path) -> pd.DataFrame:
    files = sorted(data_dir.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9].csv"))
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files], ignore_index=True)
    return df.reindex(columns=COLUMNS).fillna("")


def save_rows(data_dir: Path, rows: list[dict]) -> int:
    """새 공시를 월별 CSV에 합쳐 저장. 새로 추가된 건수 반환"""
    if not rows:
        return 0
    new = pd.DataFrame(rows).reindex(columns=COLUMNS).fillna("").astype(str)
    new = new[new["rcept_no"] != ""]
    added = 0
    for month, part in new.groupby(new["rcept_dt"].str[:6]):
        f = data_dir / f"{month[:4]}-{month[4:]}.csv"
        old = pd.read_csv(f, dtype=str, keep_default_na=False) if f.exists() else pd.DataFrame(columns=COLUMNS)
        merged = pd.concat([old.reindex(columns=COLUMNS), part], ignore_index=True)
        merged = merged.drop_duplicates("rcept_no", keep="last").sort_values(["rcept_dt", "rcept_no"])
        added += len(merged) - len(old)
        merged.to_csv(f, index=False, encoding="utf-8")
    return added


def load_disclosures(data_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    """업앤다운이 쓰는 함수: 분류가 붙은 공시 표와 수집 범위(state)를 돌려줌"""
    data_dir = Path(data_dir)
    state = read_state(data_dir)
    df = read_raw(data_dir)
    if df.empty or not state.get("start"):
        return pd.DataFrame(), {}
    df = df[(df["stock_code"].str.len() == 6) & ~df["rm"].str.contains("철")].copy()  # 철회 공시 제외
    df["date"] = pd.to_datetime(df["rcept_dt"], format="%Y%m%d", errors="coerce")
    df = df[df["date"].notna()]
    df["corr"] = df["report_nm"].map(is_correction)
    cls = df["report_nm"].map(classify)
    df["category"] = cls.str[0]
    df["tone"] = cls.str[1].astype(int)
    return df.reset_index(drop=True), state


# ─────────────────────────── DART 수집 ───────────────────────────
class DartError(RuntimeError):
    pass


def fetch_list(key: str, bgn: date, end: date, ty: str) -> list[dict]:
    import requests

    rows, page = [], 1
    while True:
        params = {
            "crtfc_key": key, "bgn_de": bgn.strftime("%Y%m%d"), "end_de": end.strftime("%Y%m%d"),
            "corp_cls": "Y", "pblntf_ty": ty, "last_reprt_at": "N",
            "page_no": page, "page_count": 100,
        }
        js = None
        for attempt in range(4):
            try:
                r = requests.get(API_URL, params=params, timeout=20)
                js = r.json()
                break
            except Exception as e:
                if attempt == 3:
                    raise DartError(f"DART 연결 실패: {e}")
                time.sleep(2 + attempt * 3)
        status = str(js.get("status", ""))
        if status == "013":                      # 조회된 데이터 없음
            return rows
        if status != "000":
            raise DartError(f"DART 오류 {status}: {STATUS_MSG.get(status, js.get('message', ''))}")
        for it in js.get("list", []):
            rows.append({
                "rcept_dt": it.get("rcept_dt", ""), "rcept_no": it.get("rcept_no", ""),
                "stock_code": (it.get("stock_code") or "").strip(), "corp_name": it.get("corp_name", ""),
                "report_nm": (it.get("report_nm") or "").strip(), "ty": ty, "rm": it.get("rm", "") or "",
            })
        total_page = int(js.get("total_page") or 1)
        if page >= total_page:
            return rows
        page += 1
        time.sleep(0.15)


def collect(key: str, data_dir: Path, today: date) -> dict:
    data_dir.mkdir(parents=True, exist_ok=True)
    state = read_state(data_dir)
    if state.get("start") and state.get("until"):
        start = date.fromisoformat(state["start"])
        frm = max(start, date.fromisoformat(state["until"]) - timedelta(days=OVERLAP_DAYS))
    else:
        start = frm = today - timedelta(days=BACKFILL_DAYS)
        log(f"처음 실행: {start} 부터 과거 공시를 받습니다 (5~10분 걸릴 수 있어요)")

    cur = frm
    while cur <= today:
        end = min(cur + timedelta(days=WINDOW_DAYS - 1), today)
        rows = []
        for ty in TYPES:
            rows += fetch_list(key, cur, end, ty)
        added = save_rows(data_dir, rows)
        state = {"start": start.isoformat(), "until": end.isoformat(),
                 "updated_at": datetime.now(KST).isoformat(timespec="minutes")}
        _state_path(data_dir).write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"  {cur} ~ {end}: {len(rows)}건 수신, 새로 추가 {added}건")
        cur = end + timedelta(days=1)
    return state


# ─────────────────────────── 오늘의 공시 (화면용) ───────────────────────────
def write_today_json(df: pd.DataFrame, state: dict, out_dir: Path, demo: bool = False,
                     names: dict | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"enabled": True, "demo": demo, "updated_at": datetime.now(KST).isoformat(timespec="minutes"),
           "coverage_start": state.get("start"), "date": None, "items": [], "counts": {}}
    if df is not None and len(df):
        d = df[~df["corr"]]
        last = d["date"].max()
        today = d[(d["date"] == last) & ((d["tone"] != 0) | (d["category"] == "실적"))].copy()
        today["order"] = today["tone"].map({1: 0, -1: 1, 0: 2})
        today = today.sort_values(["order", "category", "corp_name"])
        res["date"] = last.strftime("%Y-%m-%d")
        res["counts"] = {"pos": int((today["tone"] > 0).sum()), "neg": int((today["tone"] < 0).sum()),
                         "earn": int((today["category"] == "실적").sum()),
                         "all": int((d["date"] == last).sum())}
        for r in today.itertuples():
            nm = (names or {}).get(r.stock_code) or r.corp_name
            res["items"].append({
                "code": r.stock_code, "name": nm, "category": r.category, "tone": int(r.tone),
                "title": re.sub(r"\s+", " ", r.report_nm),
                "url": f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={r.rcept_no}",
            })
    (out_dir / "hojae.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def write_disabled_json(out_dir: Path, reason: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prev = {}
    try:
        prev = json.loads((out_dir / "hojae.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    if prev.get("enabled"):
        prev["warning"] = reason        # 예전 데이터는 남겨 두고 경고만 표시
        res = prev
    else:
        res = {"enabled": False, "reason": reason}
    (out_dir / "hojae.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


# ─────────────────────────── 가상 데이터 (업앤다운 --demo 용) ───────────────────────────
def make_demo(px: pd.DataFrame, seed: int = 11) -> tuple[pd.DataFrame, dict]:
    """가상 시세에 맞춰 가상 공시를 만듭니다. 일부러 '공급계약 → 다음날 상승' 경향을 심어 학습이 되는지 확인용."""
    rng = np.random.default_rng(seed)
    p = px.sort_values(["code", "date"]).copy()
    p["next_ret"] = p.groupby("code")["close"].shift(-1) / p["close"] - 1
    samples = [("공급계약", "단일판매ㆍ공급계약체결", 0.004, 0.75),
               ("자사주매입", "자기주식취득결정", 0.0012, 0.65),
               ("유상증자", "유상증자결정", 0.0008, 0.30),
               ("사채발행", "전환사채권발행결정", 0.0010, 0.35),
               ("실적", "연결재무제표기준영업(잠정)실적(공정공시)", 0.004, 0.50),
               ("해명", "조회공시요구(풍문또는보도)에대한답변(미확정)", 0.001, 0.45),
               ("기타", "투자판단관련주요경영사항", 0.003, 0.50)]
    rows, n = [], 0
    for cat, title, rate, up_share in samples:
        pick = p[rng.random(len(p)) < rate]
        if up_share != 0.5:     # 다음날 오른 날/내린 날 비율을 조절해 '효과'를 심음
            up = pick[pick["next_ret"] > 0]
            dn = pick[pick["next_ret"] <= 0]
            k = len(pick)
            pick = pd.concat([up.sample(min(len(up), int(k * up_share)), random_state=1),
                              dn.sample(min(len(dn), int(k * (1 - up_share))), random_state=1)])
        for r in pick.itertuples():
            n += 1
            rows.append({"rcept_dt": r.date.strftime("%Y%m%d"), "rcept_no": f"{r.date:%Y%m%d}{n:06d}",
                         "stock_code": r.code, "corp_name": r.code, "report_nm": title,
                         "ty": "I", "rm": "유"})
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["rcept_dt"], format="%Y%m%d")
    df["corr"] = False
    cls = df["report_nm"].map(classify)
    df["category"], df["tone"] = cls.str[0], cls.str[1].astype(int)
    state = {"start": p["date"].min().strftime("%Y-%m-%d"), "until": p["date"].max().strftime("%Y-%m-%d")}
    return df, state


# ─────────────────────────── 메인 ───────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description="업앤다운 호재 수집기 (DART 공시)")
    ap.add_argument("--data", default="data/dart", help="공시 저장 폴더")
    ap.add_argument("--out", default="docs", help="hojae.json 저장 폴더")
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data), Path(args.out)

    key = os.environ.get("DART_API_KEY", "").strip()
    if not key:
        log("DART_API_KEY가 없어 공시 수집을 건너뜁니다. (README의 'DART 키 등록' 참고)")
        write_disabled_json(out_dir, "DART 키가 등록되지 않았어요")
        return 0

    today = datetime.now(KST).date()
    try:
        state = collect(key, data_dir, today)
    except Exception as e:   # 공시 수집이 실패해도 업앤다운 예측은 계속되도록
        log(str(e))
        log("공시 수집에 실패했지만, 업앤다운은 이전까지 모은 공시로 계속 진행합니다.")
        state = read_state(data_dir)
        if not state.get("start"):
            write_disabled_json(out_dir, str(e))
            return 0

    df, state = load_disclosures(data_dir)
    res = write_today_json(df, state, out_dir)
    log(f"저장된 공시 {len(df):,}건 ({state.get('start')} ~ {state.get('until')}), "
        f"{res['date']} 호재 {res['counts'].get('pos', 0)}건 · 악재 {res['counts'].get('neg', 0)}건")
    return 0


if __name__ == "__main__":
    sys.exit(main())
