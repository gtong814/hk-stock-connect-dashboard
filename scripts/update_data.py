import json
import os
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import yfinance as yf

# 備用名單（若無法連線抓取全量港股通時使用，可自由擴充或改讀 CSV）
FALLBACK_TICKERS = {
    "0700.HK": "騰訊控股", "9988.HK": "阿里巴巴-W", "3690.HK": "美團-W",
    "1810.HK": "小米集團-W", "0941.HK": "中國移動", "0883.HK": "中國海洋石油",
    "0939.HK": "建設銀行", "1398.HK": "工商銀行", "3988.HK": "中國銀行",
    "1211.HK": "比亞迪股份", "2318.HK": "中國平安", "0388.HK": "香港交易所",
    "0005.HK": "匯豐控股", "1299.HK": "友邦保險", "9618.HK": "京東集團-SW",
    "9999.HK": "網易-S", "0981.HK": "中芯國際", "2020.HK": "安踏體育",
    "1088.HK": "中國神華", "2899.HK": "紫金礦業", "9868.HK": "小鵬汽車-W",
    "2015.HK": "理想汽車-W", "1024.HK": "快手-W", "0857.HK": "中國石油股份",
    "6160.HK": "百濟神州", "2269.HK": "藥明生物", "9926.HK": "康方生物",
    "9992.HK": "泡泡瑪特", "1833.HK": "平安好醫生", "0268.HK": "金蝶國際",
}

def get_ggt_tickers(limit=None):
    """透過 akshare 抓取最新港股通名單，轉為 Yahoo Finance 格式 (XXXX.HK)"""
    try:
        import akshare as ak
        df = ak.stock_hk_ggt_components_em()
        tickers = {}
        for _, row in df.iterrows():
            code = str(row["代码"]).strip()
            name = str(row["名称"]).strip()
            yf_code = f"{int(code):04d}.HK"
            tickers[yf_code] = name
        if len(tickers) > 50:
            print(f"成功抓取 {len(tickers)} 隻港股通股票")
            items = list(tickers.items())
            return dict(items[:limit]) if limit else tickers
    except Exception as e:
        print(f"自動抓取港股通名單失敗 ({e})，改用預設名單")
    return FALLBACK_TICKERS

def calc_sata_weekly(close_w, mrs_w, idx=-1):
    """計算週線 SATA (0-10)"""
    sma10 = close_w.rolling(10).mean()
    sma30 = close_w.rolling(30).mean()
    sma40 = close_w.rolling(40).mean()
    high52 = close_w.rolling(52).max()
    low52 = close_w.rolling(52).min()

    c = close_w.iloc[idx]
    s10, s30, s40 = sma10.iloc[idx], sma30.iloc[idx], sma40.iloc[idx]
    if pd.isna([c, s10, s30, s40, mrs_w.iloc[idx]]).any():
        return None

    score = 0
    score += int(c > s10)
    score += int(c > s30)
    score += int(c > s40)
    score += int(s10 > s30)
    score += int(s30 > sma30.iloc[idx - 4])        # 30W 均線向上
    score += int(s10 > sma10.iloc[idx - 2])        # 10W 均線向上
    score += int(mrs_w.iloc[idx] > 0)              # 跑贏恆指
    score += int(mrs_w.iloc[idx] > mrs_w.iloc[idx - 1])  # RS 走強
    score += int(c >= high52.iloc[idx] * 0.75)     # 距 52W 高點 25% 內
    score += int(c >= low52.iloc[idx] * 1.30)      # 離 52W 低點 30% 以上
    return score

def calc_sata_daily(close_d, mrs_d, idx=-1):
    """計算日線 SATA (0-10)"""
    sma20 = close_d.rolling(20).mean()
    sma50 = close_d.rolling(50).mean()
    sma150 = close_d.rolling(150).mean()
    sma200 = close_d.rolling(200).mean()
    high252 = close_d.rolling(252).max()

    c = close_d.iloc[idx]
    s20, s50, s150, s200 = sma20.iloc[idx], sma50.iloc[idx], sma150.iloc[idx], sma200.iloc[idx]
    if pd.isna([c, s20, s50, s150, s200, mrs_d.iloc[idx]]).any():
        return None

    score = 0
    score += int(c > s20)
    score += int(c > s50)
    score += int(c > s150)
    score += int(c > s200)
    score += int(s50 > s150)
    score += int(s150 > s200)
    score += int(s50 > sma50.iloc[idx - 5])
    score += int(s200 > sma200.iloc[idx - 20])
    score += int(mrs_d.iloc[idx] > 0)
    score += int(c >= high252.iloc[idx] * 0.80)
    return score

def detect_stage(close_w, mrs_w):
    """判斷 Stan Weinstein Stage"""
    sma10 = close_w.rolling(10).mean()
    sma30 = close_w.rolling(30).mean()
    c = close_w.iloc[-1]
    s10 = sma10.iloc[-1]
    s30 = sma30.iloc[-1]
    s30_prev = sma30.iloc[-5]
    slope = (s30 - s30_prev) / s30_prev

    if c > s30 and slope > 0.003:
        return "2" if (c > s10 and mrs_w.iloc[-1] > 0) else "2B"
    elif c < s30 and slope < -0.003:
        return "4" if (c < s10 and mrs_w.iloc[-1] < 0) else "4-"
    else:
        return "1/3"

def main():
    # 若想全量跑 500+ 隻，把 limit=None；首次測試可先設 limit=100 加速
    tickers_map = get_ggt_tickers(limit=None)
    all_symbols = list(tickers_map.keys()) + ["^HSI"]

    print(f"開始下載 {len(all_symbols)} 筆歷史數據...")
    raw = yf.download(
        all_symbols,
        period="2y",
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    hsi_d = closes["^HSI"].dropna()
    hsi_w = hsi_d.resample("W-FRI").last()

    results = []
    for sym, name in tickers_map.items():
        if sym not in closes.columns:
            continue
        s_d = closes[sym].dropna()
        if len(s_d) < 260:
            continue

        # 對齊恆指日期
        df_d = pd.DataFrame({"s": s_d, "b": hsi_d}).dropna()
        if len(df_d) < 260:
            continue

        s_w = df_d["s"].resample("W-FRI").last().dropna()
        b_w = df_d["b"].resample("W-FRI").last().dropna()
        df_w = pd.DataFrame({"s": s_w, "b": b_w}).dropna()
        if len(df_w) < 60:
            continue

        # 計算 Mansfield RS (週線 52 週 / 日線 200 日)
        rs_w = df_w["s"] / df_w["b"]
        mrs_w = ((rs_w / rs_w.rolling(52).mean()) - 1) * 100

        rs_d = df_d["s"] / df_d["b"]
        mrs_d = ((rs_d / rs_d.rolling(200).mean()) - 1) * 100

        sata_w_now = calc_sata_weekly(df_w["s"], mrs_w, -1)
        sata_w_prev = calc_sata_weekly(df_w["s"], mrs_w, -2)
        sata_d_now = calc_sata_daily(df_d["s"], mrs_d, -1)
        sata_d_prev = calc_sata_daily(df_d["s"], mrs_d, -2)

        if None in (sata_w_now, sata_w_prev, sata_d_now, sata_d_prev):
            continue

        price = float(df_d["s"].iloc[-1])
        prev_price = float(df_d["s"].iloc[-2])
        pct_chg_d = ((price / prev_price) - 1) * 100
        mrs_w_now = float(mrs_w.iloc[-1])
        mrs_w_chg = float(mrs_w.iloc[-1] - mrs_w.iloc[-2])

        results.append({
            "ticker": sym,
            "name": name,
            "price": round(price, 2),
            "pct_chg_d": round(pct_chg_d, 2),
            "stage": detect_stage(df_w["s"], mrs_w),
            "sata_w": int(sata_w_now),
            "score_chg_w": int(sata_w_now - sata_w_prev),
            "sata_d": int(sata_d_now),
            "score_chg_d": int(sata_d_now - sata_d_prev),
            "mansfield_rs_w": round(mrs_w_now, 2),
            "rs_chg_w": round(mrs_w_chg, 2),
        })

    if not results:
        raise RuntimeError("沒有計算出有效數據，請檢查網路或 yfinance 狀態")

    # 計算全市場 Mansfield RS 百分位與 Comp. Rating
    res_df = pd.DataFrame(results)
    rs_pct = res_df["mansfield_rs_w"].rank(pct=True) * 100
    res_df["comp_rating"] = (
        0.40 * (res_df["sata_w"] * 10)
        + 0.25 * (res_df["sata_d"] * 10)
        + 0.35 * rs_pct
    ).round(2)

    # 依 Comp. Rating 產生 Rank，預設依 SATA(W) 降冪輸出
    res_df["rank"] = res_df["comp_rating"].rank(ascending=False, method="min").astype(int)
    res_df = res_df.sort_values(by=["sata_w", "comp_rating"], ascending=[False, False])

    hkt = timezone(timedelta(hours=8))
    output = {
        "updated_at": datetime.now(hkt).strftime("%Y-%m-%d %H:%M HKT"),
        "benchmark": "^HSI (恆生指數)",
        "total": len(res_df),
        "stocks": res_df.to_dict(orient="records"),
    }

    os.makedirs("docs", exist_ok=True)
    with open("docs/data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"成功寫入 docs/data.json，共 {len(res_df)} 隻股票")

if __name__ == "__main__":
    main()
