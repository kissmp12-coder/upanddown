"""
업앤다운 비교 실험 (research 브랜치 전용 — 실제 앱에는 영향 없음)

새 정보(수급 · 밤사이 해외시장 · 공시 원문)와 매매 방식(목표 %, 못 닿을 때 정리 시점)을
서로 다른 두 기간(최근 120거래일 / 그 이전 120거래일)으로 검증해 표로 남깁니다.
"""
from __future__ import annotations

import io
import json
import re
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hojae as hj          # noqa: E402
import upanddown as u       # noqa: E402

OUT = ROOT / "research" / "out"
CACHE = ROOT / "research" / "cache"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
H = dict(u.HEADERS)
COST = u.COST
PERIOD = 120
GAP = 2  # 학습·검증 사이 비우는 거래일 (라벨이 이틀 뒤 가격을 쓰므로)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


_local = threading.local()


def sess():
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update(H)
        _local.s = s
    return s


def get_json(url, params=None, tries=3):
    for i in range(tries):
        try:
            r = sess().get(url, params=params, timeout=20)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(1 + i * 2)
    return None


def num(s):
    if s is None:
        return np.nan
    s = str(s).replace(",", "").replace("%", "").replace("+", "").strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


# ─────────────────────────── 1) 외국인·기관 수급 ───────────────────────────
def fetch_flows_one(code: str, start: pd.Timestamp) -> list[dict]:
    rows, bizdate = [], None
    for _ in range(80):
        params = {"pageSize": 60}
        if bizdate:
            params["bizdate"] = bizdate
        js = get_json(f"https://m.stock.naver.com/api/stock/{code}/trend", params)
        if not js:
            break
        for it in js:
            rows.append({"code": code, "date": it.get("bizdate"),
                         "frgn": num(it.get("foreignerPureBuyQuant")),
                         "organ": num(it.get("organPureBuyQuant")),
                         "indiv": num(it.get("individualPureBuyQuant")),
                         "hold": num(it.get("foreignerHoldRatio"))})
        last = min(it["bizdate"] for it in js)
        if pd.Timestamp(last) <= start or last == bizdate:
            break
        bizdate = last
    return rows


def load_flows(codes: list[str], start: pd.Timestamp) -> pd.DataFrame:
    f = CACHE / "flows.csv.gz"
    cached = pd.DataFrame()
    if f.exists():
        cached = pd.read_csv(f, dtype={"code": str, "date": str})
        age = (time.time() - f.stat().st_mtime) / 3600
        meta = CACHE / "flows_meta.json"
        fetched_at = json.loads(meta.read_text())["fetched_at"] if meta.exists() else ""
        if fetched_at[:10] != datetime.now().strftime("%Y-%m-%d"):
            log(f"수급 캐시가 오래됨({fetched_at}) → 새로 받음")
            cached = pd.DataFrame()
    have = set(cached["code"]) if len(cached) else set()
    need = [c for c in codes if c not in have]
    log(f"수급: 캐시 {len(have)}종목, 새로 받을 {len(need)}종목")
    rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_flows_one, c, start): c for c in need}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                rows += fu.result()
            except Exception:
                pass
            if i % 50 == 0:
                log(f"  수급 {i}/{len(need)}")
    new = pd.DataFrame(rows)
    allf = pd.concat([cached, new], ignore_index=True) if len(new) else cached
    if len(new):
        allf = allf.drop_duplicates(["code", "date"])
        allf.to_csv(f, index=False, compression="gzip")
        (CACHE / "flows_meta.json").write_text(json.dumps({"fetched_at": datetime.now().isoformat()}))
    allf["date"] = pd.to_datetime(allf["date"], format="%Y%m%d")
    return allf


def flow_features(px: pd.DataFrame, fl: pd.DataFrame) -> pd.DataFrame:
    d = px[["code", "date", "volume"]].merge(fl, on=["code", "date"], how="left")
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)
    v20 = g["volume"].rolling(20, min_periods=10).mean().reset_index(level=0, drop=True).replace(0, np.nan)
    out = d[["code", "date"]].copy()
    for k in ("frgn", "organ", "indiv"):
        s = d[k]
        out[f"{k}1"] = s / v20
        for n in (5, 20):
            out[f"{k}{n}"] = g[k].rolling(n, min_periods=max(2, n // 2)).sum().reset_index(level=0, drop=True) / v20
    out["hold"] = d["hold"]
    out["hold_chg5"] = d["hold"] - g["hold"].shift(5)
    out["hold_chg20"] = d["hold"] - g["hold"].shift(20)
    out["both_buy"] = ((d["frgn"] > 0) & (d["organ"] > 0)).astype(float).where(d["frgn"].notna())
    by = out.groupby("date")
    for k in ("frgn1", "organ1", "frgn5", "organ5"):
        out[f"rk_{k}"] = by[k].rank(pct=True)
    return out


FLOW_FEATS = ["frgn1", "frgn5", "frgn20", "organ1", "organ5", "organ20", "indiv1", "indiv5",
              "hold", "hold_chg5", "hold_chg20", "both_buy", "rk_frgn1", "rk_organ1", "rk_frgn5", "rk_organ5"]


# ─────────────────────────── 2) 밤사이 해외 시장 ───────────────────────────
def fetch_world_day(symbol: str, start: pd.Timestamp) -> pd.Series:
    vals = {}
    for page in range(1, 120):
        js = get_json("https://finance.naver.com/world/worldDayListJson.naver",
                      {"symbol": symbol, "fdtc": 0, "page": page})
        if not js:
            break
        for it in js:
            vals[it["xymd"]] = float(it["clos"])
        if min(it["xymd"] for it in js) < start.strftime("%Y%m%d"):
            break
    s = pd.Series(vals)
    s.index = pd.to_datetime(s.index, format="%Y%m%d")
    return s.sort_index()


def fetch_api_prices(url: str, start: pd.Timestamp) -> pd.Series:
    vals = {}
    for page in range(1, 200):
        js = get_json(url, {"page": page, "pageSize": 60})
        if not js:
            break
        for it in js:
            vals[str(it["localTradedAt"])[:10]] = num(it.get("closePrice"))
        if min(str(it["localTradedAt"])[:10] for it in js) < start.strftime("%Y-%m-%d"):
            break
    s = pd.Series(vals)
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def load_overseas(start: pd.Timestamp) -> dict[str, pd.Series]:
    f = CACHE / "overseas.json"
    if f.exists():
        raw = json.loads(f.read_text())
        if raw.get("day") == datetime.now().strftime("%Y-%m-%d"):
            return {k: pd.Series(v["v"], index=pd.to_datetime(v["i"])) for k, v in raw["data"].items()}
    data = {
        "ixic": fetch_world_day("NAS@IXIC", start),
        "sox": fetch_world_day("NAS@SOX", start),
        "spx": fetch_world_day("SPI@SPX", start),
        "ewy": fetch_api_prices("https://api.stock.naver.com/stock/EWY/price", start),
        "usdkrw": fetch_api_prices("https://api.stock.naver.com/marketindex/exchange/FX_USDKRW/prices", start),
    }
    for k, s in data.items():
        log(f"해외 {k}: {len(s)}일 ({s.index.min().date() if len(s) else '-'} ~ {s.index.max().date() if len(s) else '-'})")
    f.write_text(json.dumps({"day": datetime.now().strftime("%Y-%m-%d"),
                             "data": {k: {"i": [d.strftime("%Y-%m-%d") for d in s.index], "v": s.tolist()}
                                      for k, s in data.items()}}))
    return data


def overnight_features(kr_dates: np.ndarray, ov: dict[str, pd.Series]) -> pd.DataFrame:
    """한국 거래일 D의 장 마감 후 ~ 다음 거래일 N 장 시작 전 사이에 끝난 미국 거래(미국 날짜 D ≤ u < N)의 수익률"""
    kd = pd.DatetimeIndex(np.sort(pd.unique(kr_dates)))
    nxt = kd[1:].append(pd.DatetimeIndex([kd[-1] + pd.Timedelta(days=1)]))
    out = pd.DataFrame({"date": kd})
    for k in ("ixic", "sox", "spx", "ewy"):
        s = ov.get(k)
        if s is None or not len(s):
            out[f"on_{k}"] = np.nan
            continue
        idx_n = s.index.searchsorted(nxt, side="left") - 1
        idx_d = s.index.searchsorted(kd, side="left") - 1
        a = np.where(idx_n >= 0, s.values[np.clip(idx_n, 0, None)], np.nan)
        b = np.where(idx_d >= 0, s.values[np.clip(idx_d, 0, None)], np.nan)
        out[f"on_{k}"] = a / b - 1
        # 같은 날짜 기준 '전날 밤' 수익률(저녁에도 알 수 있는 값)
        out[f"pn_{k}"] = pd.Series(b).pct_change().values
    out["on_ewy_rel"] = out["on_ewy"] - out["on_spx"]
    fx = ov.get("usdkrw")
    if fx is not None and len(fx):
        fx_r = fx.pct_change()
        out["fx_r1"] = fx_r.reindex(kd, method="ffill").values
    return out


ON_FEATS = ["on_ixic", "on_sox", "on_spx", "on_ewy", "on_ewy_rel", "fx_r1"]


# ─────────────────────────── 3) 공시 원문 (계약 규모 · 실적 증감) ───────────────────────────
def parse_doc(kind: str, text: str) -> dict:
    t = re.sub(r"<[^>]+>", " ", text)
    t = re.sub(r"\s+", " ", t)
    out = {}
    if kind == "contract":
        m = re.search(r"매출액\s*대비\s*\(\s*%\s*\)\s*([\-\d.,]+)", t)
        out["ratio"] = num(m.group(1)) if m else np.nan
    elif kind == "earn":     # 영업(잠정)실적: 당기 전기 전기대비% 흑적 전년동기 전년동기대비% 흑적
        for item, key in (("매출액", "sales"), ("영업이익", "op")):
            m = re.search(item + r"\S*\s+당해실적\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", t)
            if m:
                out[f"{key}_yoy"] = num(m.group(6))
                out[f"{key}_turn"] = 1 if "흑자" in m.group(7) else (-1 if "적자" in m.group(7) else 0)
    elif kind == "earn2":    # 매출액또는손익구조 변경: 당해 직전 증감금액 증감비율 흑적
        for item, key in (("매출액", "sales"), ("영업이익", "op")):
            m = re.search(item + r"\s+([\-\d,]+)\s+([\-\d,]+)\s+([\-\d,]+)\s+([\-\d.]+)\s+(\S+)", t)
            if m:
                out[f"{key}_yoy"] = num(m.group(4))
                out[f"{key}_turn"] = 1 if "흑자" in m.group(5) else (-1 if "적자" in m.group(5) else 0)
    return out


def fetch_doc(key: str, rcept_no: str) -> str | None:
    for i in range(3):
        try:
            r = sess().get("https://opendart.fss.or.kr/api/document.xml",
                           params={"crtfc_key": key, "rcept_no": rcept_no}, timeout=30)
            z = zipfile.ZipFile(io.BytesIO(r.content))
            raw = z.read(z.namelist()[0])
            for enc in ("utf-8", "euc-kr", "cp949"):
                try:
                    return raw.decode(enc)
                except UnicodeDecodeError:
                    continue
        except zipfile.BadZipFile:
            txt = r.text[:200]
            if "020" in txt:   # 한도 초과
                return None
        except Exception:
            pass
        time.sleep(1 + i * 2)
    return None


def load_doc_details(dart: pd.DataFrame, codes: set[str], key: str) -> pd.DataFrame:
    f = CACHE / "dart_detail.csv"
    cached = pd.read_csv(f, dtype={"rcept_no": str}) if f.exists() else pd.DataFrame(columns=["rcept_no"])
    d = dart[~dart["corr"] & dart["stock_code"].isin(codes)].copy()
    nm = d["report_nm"].map(hj._norm)
    d["kind"] = np.where(nm.str.contains("공급계약체결") & ~nm.str.contains("해지"), "contract",
                np.where(nm.str.contains("잠정실적") | nm.str.contains("영업실적"), "earn",
                np.where(nm.str.contains("매출액또는손익구조"), "earn2", "")))
    d = d[d["kind"] != ""]
    todo = d[~d["rcept_no"].isin(set(cached["rcept_no"]))]
    log(f"공시 원문: 대상 {len(d)}건, 캐시 {len(d) - len(todo)}건, 새로 받을 {len(todo)}건")
    rows = []
    if key and len(todo):
        def work(r):
            txt = fetch_doc(key, r.rcept_no)
            res = {"rcept_no": r.rcept_no, "kind": r.kind, "ok": txt is not None}
            if txt:
                res.update(parse_doc(r.kind, txt))
            time.sleep(0.05)
            return res
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(work, r) for r in todo.itertuples()]
            for i, fu in enumerate(as_completed(futs), 1):
                try:
                    rows.append(fu.result())
                except Exception:
                    pass
                if i % 500 == 0:
                    log(f"  공시 원문 {i}/{len(todo)}")
                    pd.concat([cached, pd.DataFrame(rows)], ignore_index=True).to_csv(f, index=False)
        cached = pd.concat([cached, pd.DataFrame(rows)], ignore_index=True)
        cached.to_csv(f, index=False)
    det = d.merge(cached.drop(columns=["kind"], errors="ignore"), on="rcept_no", how="left")
    ok = det["ok"] if "ok" in det else pd.Series(False, index=det.index)
    log(f"  원문 파싱: 계약 비율 {det.get('ratio', pd.Series()).notna().sum()}건, "
        f"영업이익 증감 {det.get('op_yoy', pd.Series()).notna().sum()}건 (수신 성공 {int(ok.fillna(False).sum())})")
    return det


def doc_features(det: pd.DataFrame, trade_dates) -> pd.DataFrame:
    td = np.sort(pd.to_datetime(pd.Series(trade_dates)).unique())
    idx = np.searchsorted(td, det["date"].values, side="left")
    ok = idx < len(td)
    d = det[ok].copy()
    d["date"] = td[idx[ok]]
    d["code"] = d["stock_code"]
    for c in ("ratio", "op_yoy", "sales_yoy", "op_turn"):
        if c not in d:
            d[c] = np.nan
    agg = d.groupby(["code", "date"]).agg(
        dd_contract_ratio=("ratio", "max"),
        dd_op_yoy=("op_yoy", "max"),
        dd_sales_yoy=("sales_yoy", "max"),
        dd_op_turn=("op_turn", "max"),
    ).reset_index()
    agg["dd_contract_ratio"] = agg["dd_contract_ratio"].clip(upper=500)
    agg["dd_op_yoy"] = agg["dd_op_yoy"].clip(-500, 1000)
    agg["dd_sales_yoy"] = agg["dd_sales_yoy"].clip(-100, 1000)
    return agg


DOC_FEATS = ["dd_contract_ratio", "dd_op_yoy", "dd_sales_yoy", "dd_op_turn"]


# ─────────────────────────── 라벨 (매매 방식) ───────────────────────────
def forward_bars(px: pd.DataFrame) -> pd.DataFrame:
    p = px.sort_values(["code", "date"])
    g = p.groupby("code", sort=False)
    return pd.DataFrame({
        "code": p["code"], "date": p["date"], "c0": p["close"],
        "o1": g["open"].shift(-1), "h1": g["high"].shift(-1), "l1": g["low"].shift(-1),
        "c1": g["close"].shift(-1), "v1": g["volume"].shift(-1),
        "o2": g["open"].shift(-2), "v2": g["volume"].shift(-2),
    })


def make_labels(df: pd.DataFrame, target: float, mode: str, stop: float | None = None):
    """mode A: 못 닿으면 모레 시가 / B: 못 닿으면 당일 종가(조건부지정가) / C: 목표 없이 시가→종가"""
    o1, h1, l1, c1, o2 = df["o1"], df["h1"], df["l1"], df["c1"], df["o2"]
    ok = (o1.notna() & c1.notna() & (df["v1"] > 0) & ((o1 / df["c0"] - 1).abs() <= 0.31))
    if mode == "A":
        ok &= o2.notna() & (df["v2"] > 0)
        miss = o2 / o1 - 1
    else:
        miss = c1 / o1 - 1
    ok &= miss.abs() <= 0.31
    if mode == "C":
        y = (c1 / o1 - 1 > COST).astype(float)
        ret = c1 / o1 - 1 - COST
        return y.where(ok), ret.where(ok), ret.where(ok)
    hit = h1 >= o1 * (1 + target)
    if stop is not None:   # 손절: 같은 날 둘 다 닿으면 손절이 먼저라고 '보수적으로' 가정
        stopped = l1 <= o1 * (1 - stop)
        hit = hit & ~stopped
        miss = miss.where(~stopped, -stop)
    y = hit.astype(float).where(ok)
    missr = miss.where(ok & ~hit)
    ret = np.where(hit, target, miss) - COST
    return y, missr, pd.Series(ret, index=df.index).where(ok)


def make_swing_labels(px: pd.DataFrame, df: pd.DataFrame, target: float, horizon: int):
    """내일 시가 매수 → horizon 거래일 안에 +target 닿으면 매도, 못 닿으면 마지막 날 종가 매도"""
    p = px.sort_values(["code", "date"])
    g = p.groupby("code", sort=False)
    o1 = g["open"].shift(-1)
    hs = pd.concat([g["high"].shift(-k) for k in range(1, horizon + 1)], axis=1)
    vs = pd.concat([g["volume"].shift(-k) for k in range(1, horizon + 1)], axis=1)
    cH = g["close"].shift(-horizon)
    hit_mat = hs.values >= (o1.values * (1 + target))[:, None]
    hit = hit_mat.any(axis=1)
    first = np.where(hit, hit_mat.argmax(axis=1) + 1, horizon)
    ok = np.array((o1.notna() & cH.notna() & (vs > 0).all(axis=1)
                   & ((o1 / p["close"] - 1).abs() <= 0.31)).to_numpy(), dtype=bool, copy=True)
    miss = np.array((cH / o1 - 1).to_numpy(), dtype=float, copy=True)
    ok = ok & (np.abs(np.nan_to_num(miss, nan=9.0)) <= 0.6)
    lab = pd.DataFrame({"code": p["code"].values, "date": p["date"].values,
                        "y": np.where(ok, hit.astype(float), np.nan),
                        "miss_ret": np.where(ok & ~hit, miss, np.nan),
                        "ret": np.where(ok, np.where(hit, target, miss) - COST, np.nan),
                        "hold_days": np.where(ok, first, np.nan)})
    m = df[["code", "date"]].merge(lab, on=["code", "date"], how="left")
    return m["y"].values, m["miss_ret"].values, m["ret"].values, m["hold_days"].values


# ─────────────────────────── 모델·평가 ───────────────────────────
def usable(tr, feats):
    """학습 구간에 값이 하나도 없는 지표는 제외 (모델 오류 방지)"""
    return [f for f in feats if tr[f].notna().sum() > 50 and tr[f].nunique(dropna=True) > 1]


def fit_predict(tr, te, feats):
    feats = usable(tr, feats)
    clf = u.make_model().fit(tr[feats], tr["y"])
    m = tr[tr["y"] == 0]
    reg = u.make_reg().fit(m[feats], m["miss_ret"].clip(-0.1, 0.1))
    p = clf.predict_proba(te[feats])[:, 1]
    mm = reg.predict(te[feats])
    return p, mm


def evaluate(te: pd.DataFrame, target: float, mode: str) -> dict:
    from sklearn.metrics import roc_auc_score

    t = te.copy()
    if mode == "C":
        t["ev"] = t["mm"]
    else:
        t["ev"] = t["p"] * (target - COST) + (1 - t["p"]) * (t["mm"] - COST)
    t = t.sort_values(["date", "ev"], ascending=[True, False])
    res = {"days": int(t["date"].nunique()), "all_hit": float(t["y"].mean()), "all_ret": float(t["ret"].mean())}
    if "hold_days" in t:
        res["hold_days10"] = float(t.groupby("date").head(10)["hold_days"].mean())
    try:
        res["auc"] = float(roc_auc_score(t["y"], t["p"]))
    except ValueError:
        res["auc"] = np.nan
    for n in (3, 5, 10):
        top = t.groupby("date").head(n)
        res[f"top{n}_hit"] = float(top["y"].mean())
        res[f"top{n}_ret"] = float(top["ret"].mean())
        res[f"top{n}_se"] = float(top["ret"].std() / np.sqrt(len(top)))
        res[f"top{n}_pred"] = float(top["p"].mean())
    top10 = t.groupby("date").head(10)
    pos = top10[top10["ev"] > 0]
    res["pos_n_day"] = len(pos) / max(1, res["days"])
    res["pos_ret"] = float(pos["ret"].mean()) if len(pos) >= 30 else np.nan
    cool = t[t["r1"] <= 0.10].groupby("date").head(10)
    res["cool10_ret"] = float(cool["ret"].mean())
    res["cool10_hit"] = float(cool["y"].mean())
    # 시장 필터: 전날 밤 EWY가 하락한 날은 쉬기 (아침 모델에서만 의미)
    if "on_ewy" in t:
        gd = top10[top10["on_ewy"] > 0]
        res["ewyup10_ret"] = float(gd["ret"].mean()) if len(gd) >= 30 else np.nan
        res["ewyup_days"] = int(gd["date"].nunique())
    return res


def main():
    key = __import__("os").environ.get("DART_API_KEY", "").strip()
    # 데이터
    names = u.get_kospi_list()
    px = u.fetch_all(names["code"].tolist(), u.HISTORY_DAYS, 8)
    dart, dstate = hj.load_disclosures(ROOT / "data" / "dart")
    feat = u.build_features(px, dart)
    feat = feat[feat["date"] >= pd.Timestamp(dstate["start"]) + pd.Timedelta(days=7)]
    codes = sorted(feat["code"].unique())
    start = feat["date"].min() - pd.Timedelta(days=60)
    log(f"가격·공시 지표 완료: {len(feat):,}행, {len(codes)}종목, {feat['date'].min().date()} ~ {feat['date'].max().date()}")

    fl = load_flows(codes, start)
    ff = flow_features(px[px["code"].isin(codes)], fl)
    ov = load_overseas(start)
    on = overnight_features(px["date"].values, ov)
    det = load_doc_details(dart, set(codes), key)
    df_doc = doc_features(det, px["date"].values)

    df = (feat.merge(ff, on=["code", "date"], how="left")
              .merge(on, on="date", how="left")
              .merge(df_doc, on=["code", "date"], how="left")
              .merge(forward_bars(px), on=["code", "date"], how="left"))
    for c in DOC_FEATS:
        df[c] = df[c].fillna(0.0) if c in ("dd_contract_ratio", "dd_op_turn") else df[c]
    cov = {c: round(float(df[c].notna().mean()) * 100, 1) for c in FLOW_FEATS[:2] + ON_FEATS[:4]}
    log(f"합친 데이터 {len(df):,}행, 채움 비율(%) {cov}")

    base, dtitle = list(u.FEATURES), list(u.DART_FEATURES)
    fsets = {
        "F0 시세만": base,
        "F1 +공시제목(현재)": base + dtitle,
        "F2 +공시원문": base + dtitle + DOC_FEATS,
        "F3 +수급": base + dtitle + FLOW_FEATS,
        "F4 +해외(아침예측)": base + dtitle + ON_FEATS,
        "F5 전부": base + dtitle + DOC_FEATS + FLOW_FEATS + ON_FEATS,
    }
    strategies = {
        "A2 +2%·못닿으면 모레시가(현재)": (0.02, "A", None),
        "B2 +2%·못닿으면 당일종가": (0.02, "B", None),
        "B1.5 +1.5%·당일종가": (0.015, "B", None),
        "B3 +3%·당일종가": (0.03, "B", None),
        "B2S3 +2%·손절-3%·당일종가": (0.02, "B", 0.03),
        "C 시가매수→종가매도": (0.0, "C", None),
    }
    plan = [(f, "A2 +2%·못닿으면 모레시가(현재)") for f in fsets] + \
           [(f, "B2 +2%·못닿으면 당일종가") for f in fsets] + \
           [(f, s) for f in ("F1 +공시제목(현재)", "F5 전부") for s in strategies
            if s not in ("A2 +2%·못닿으면 모레시가(현재)", "B2 +2%·못닿으면 당일종가")]

    import os
    if os.environ.get("ROUND", "1") == "2":
        fsets["F6 +공시원문+수급(저녁가능)"] = base + dtitle + DOC_FEATS + FLOW_FEATS
        strategies.update({
            "S3d5 3일안에 +5%·못닿으면 3일째 종가": (0.05, "S", 3),
            "S5d5 5일안에 +5%·못닿으면 5일째 종가": (0.05, "S", 5),
            "S5d3 5일안에 +3%·못닿으면 5일째 종가": (0.03, "S", 5),
            "S5d8 5일안에 +8%·못닿으면 5일째 종가": (0.08, "S", 5),
        })
        plan = [("F6 +공시원문+수급(저녁가능)", "A2 +2%·못닿으면 모레시가(현재)"),
                ("F6 +공시원문+수급(저녁가능)", "B2 +2%·못닿으면 당일종가")]
        plan += [(f, s) for f in ("F1 +공시제목(현재)", "F6 +공시원문+수급(저녁가능)", "F5 전부")
                 for s in ("S3d5 3일안에 +5%·못닿으면 3일째 종가", "S5d5 5일안에 +5%·못닿으면 5일째 종가",
                           "S5d3 5일안에 +3%·못닿으면 5일째 종가", "S5d8 5일안에 +8%·못닿으면 5일째 종가")]

    dates = np.sort(df["date"].unique())
    periods = {"P1 최근": dates[-PERIOD - 2:-2], "P2 그전": dates[-2 * PERIOD - 2:-PERIOD - 2]}
    results = []
    for si, (fname, sname) in enumerate(plan, 1):
        target, mode, stop = strategies[sname]
        gap = GAP
        if mode == "S":
            y, missr, ret, hold = make_swing_labels(px, df, target, stop)
            d = df.assign(y=y, miss_ret=missr, ret=ret, hold_days=hold)
            gap = stop + 1
        else:
            y, missr, ret = make_labels(df, target, mode, stop)
            d = df.assign(y=y, miss_ret=missr if mode != "C" else ret, ret=ret)
        d = d[d["y"].notna()]
        feats = fsets[fname]
        for pname, pdates in periods.items():
            p0 = pdates[0]
            gap_cut = dates[max(0, np.searchsorted(dates, p0) - gap)]
            tr = d[d["date"] < gap_cut]
            te = d[d["date"].isin(pdates)].copy()
            if mode == "C":
                feats = usable(tr, fsets[fname])
                reg = u.make_reg().fit(tr[feats], tr["ret"].clip(-0.1, 0.1))
                te["mm"] = reg.predict(te[feats])
                te["p"] = u.make_model().fit(tr[feats], tr["y"]).predict_proba(te[feats])[:, 1]
            else:
                te["p"], te["mm"] = fit_predict(tr, te, feats)
            r = evaluate(te, target, mode)
            r.update({"features": fname, "strategy": sname, "period": pname,
                      "start": str(pd.Timestamp(pdates[0]).date()), "end": str(pd.Timestamp(pdates[-1]).date()),
                      "train_rows": len(tr)})
            results.append(r)
            log(f"[{si}/{len(plan)}] {fname} | {sname} | {pname}: TOP10 평균 {r['top10_ret']*100:+.2f}% "
                f"(도달 {r['top10_hit']*100:.1f}%), TOP5 {r['top5_ret']*100:+.2f}%, 전체 {r['all_ret']*100:+.2f}%, AUC {r['auc']:.3f}")
            pd.DataFrame(results).to_csv(OUT / ("results_round2.csv" if os.environ.get("ROUND") == "2" else "results.csv"), index=False)

    res = pd.DataFrame(results)
    if os.environ.get("ROUND", "1") != "2":
        res.to_csv(OUT / "results.csv", index=False)
    if os.environ.get("ROUND", "1") == "2":
        res.to_csv(OUT / "results_round2.csv", index=False)
    (OUT / "meta.json").write_text(json.dumps({
        "finished": datetime.now().isoformat(timespec="minutes"), "rows": len(df), "codes": len(codes),
        "coverage": cov, "periods": {k: [str(pd.Timestamp(v[0]).date()), str(pd.Timestamp(v[-1]).date())]
                                     for k, v in periods.items()},
        "doc_parsed": {"ratio": int(det.get("ratio", pd.Series()).notna().sum()),
                       "op_yoy": int(det.get("op_yoy", pd.Series()).notna().sum()), "total": len(det)},
        "minutes": round((time.time() - T0) / 60, 1)}, ensure_ascii=False, indent=1))
    log("완료")


if __name__ == "__main__":
    main()
