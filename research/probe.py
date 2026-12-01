"""실험용: 데이터 소스 응답 형식 확인 (결과는 research/out/probe/ 에 저장, 키는 저장하지 않음)"""
import io
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import requests

OUT = Path("research/out/probe")
OUT.mkdir(parents=True, exist_ok=True)
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36",
     "Referer": "https://finance.naver.com/"}
summary = []


def save(name, url, params=None, encoding=None, n=6000):
    try:
        r = requests.get(url, params=params, headers=H, timeout=20)
        if encoding:
            r.encoding = encoding
        txt = r.text
        (OUT / f"{name}.txt").write_text(f"STATUS {r.status_code}\nURL {r.url}\n\n{txt[:n]}", encoding="utf-8")
        summary.append({"name": name, "status": r.status_code, "len": len(txt)})
        return r
    except Exception as e:
        summary.append({"name": name, "error": str(e)})
        return None


# 1) 외국인·기관 수급
save("frgn_html_p1", "https://finance.naver.com/item/frgn.naver", {"code": "005930", "page": 1}, "euc-kr", 30000)
save("frgn_html_p30", "https://finance.naver.com/item/frgn.naver", {"code": "005930", "page": 30}, "euc-kr", 30000)
save("trend_api", "https://m.stock.naver.com/api/stock/005930/trend", {"pageSize": 60})
save("trend_api2", "https://m.stock.naver.com/api/stock/005930/trend", {"pageSize": 60, "bizdate": "20250102"})
save("investor_api", "https://m.stock.naver.com/api/stock/005930/investorTrend", {"pageSize": 20})

# 2) 해외 지수 / 환율 / EWY
for sym in ("NAS@IXIC", "NAS@SOX", "SPI@SPX"):
    save(f"worldday_{sym.replace('@','_')}", "https://finance.naver.com/world/worldDayListJson.naver",
         {"symbol": sym, "fdtc": 0, "page": 1})
    save(f"worldday_{sym.replace('@','_')}_p40", "https://finance.naver.com/world/worldDayListJson.naver",
         {"symbol": sym, "fdtc": 0, "page": 40})
for sym in (".IXIC", ".SOX", ".INX"):
    save(f"apiindex_{sym.strip('.')}", f"https://api.stock.naver.com/index/{sym}/price", {"page": 1, "pageSize": 60})
for sym in ("EWY", "EWY.K", "EWY.O"):
    save(f"apistock_{sym.replace('.','_')}", f"https://api.stock.naver.com/stock/{sym}/price", {"page": 1, "pageSize": 60})
save("fx_html_p1", "https://finance.naver.com/marketindex/exchangeDailyQuote.naver",
     {"marketindexCd": "FX_USDKRW", "page": 1}, "euc-kr", 8000)
save("fx_html_p60", "https://finance.naver.com/marketindex/exchangeDailyQuote.naver",
     {"marketindexCd": "FX_USDKRW", "page": 60}, "euc-kr", 8000)
save("fx_api", "https://api.stock.naver.com/marketindex/exchange/FX_USDKRW/prices", {"page": 1, "pageSize": 60})
save("fchart_ewy", "https://fchart.stock.naver.com/sise.nhn",
     {"symbol": "EWY", "timeframe": "day", "count": 10, "requestType": 0})

# 3) DART 원문
key = os.environ.get("DART_API_KEY", "").strip()
if key:
    import csv
    rows = []
    for f in sorted(Path("data/dart").glob("2026-1*.csv")):
        rows += list(csv.DictReader(open(f, encoding="utf-8")))
    picks = {}
    for r in reversed(rows):
        nm = r["report_nm"]
        if nm.startswith("["):
            continue
        for kind, word in (("contract", "공급계약체결"), ("earn", "잠정)실적"), ("earn2", "매출액또는손익구조")):
            if word in nm and kind not in picks:
                picks[kind] = r
    for kind, r in picks.items():
        try:
            resp = requests.get("https://opendart.fss.or.kr/api/document.xml",
                                params={"crtfc_key": key, "rcept_no": r["rcept_no"]}, timeout=30)
            info = {"kind": kind, "rcept_no": r["rcept_no"], "report_nm": r["report_nm"],
                    "status": resp.status_code, "ctype": resp.headers.get("content-type"), "bytes": len(resp.content)}
            try:
                z = zipfile.ZipFile(io.BytesIO(resp.content))
                info["files"] = z.namelist()
                for nm in z.namelist()[:2]:
                    raw = z.read(nm)
                    for enc in ("utf-8", "euc-kr", "cp949"):
                        try:
                            txt = raw.decode(enc)
                            break
                        except Exception:
                            continue
                    (OUT / f"dart_{kind}_{nm}.txt").write_text(txt[:40000], encoding="utf-8")
                    plain = re.sub(r"<[^>]+>", " ", txt)
                    plain = re.sub(r"\s+", " ", plain)
                    (OUT / f"dart_{kind}_{nm}_plain.txt").write_text(plain[:15000], encoding="utf-8")
            except zipfile.BadZipFile:
                (OUT / f"dart_{kind}_raw.txt").write_text(resp.text[:3000], encoding="utf-8")
            summary.append(info)
        except Exception as e:
            summary.append({"kind": kind, "error": str(e)})
        time.sleep(0.5)
else:
    summary.append({"dart": "no key"})

(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=1))
