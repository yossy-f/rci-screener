"""日本株 週足RCIスクリーナー

準備:  pip install yfinance pandas xlrd openpyxl
       JPXの「東証上場銘柄一覧」(data_j.xls) を同じフォルダに置く
実行:  python rci_screener.py                  (メニューで条件を切り替え)
       python rci_screener.py --codes 7203 6758 (指定銘柄だけ)
"""
import argparse
import datetime as dt
import time
from pathlib import Path

import pandas as pd

# ===== 条件のしきい値(自由に変更できます) =====
BOTTOM_LINE = -80    # 1: 前週の9週RCIがこれ以下で、今週上昇
TREND_LINE = 50      # 2: 26週RCIがこれ以上
DIP_LINE = -50       # 2: 9週RCIがこれ以下

MODES = {"1": "底打ち狙い", "2": "押し目買い", "3": "トレンド転換"}
JST = dt.timezone(dt.timedelta(hours=9))


def rci(close: pd.Series, n: int) -> float:
    """直近n本のRCI(日付順位と価格順位の順位相関)"""
    price = close.iloc[-n:].rank().to_numpy()   # 同値は平均順位
    d2 = sum((i + 1 - p) ** 2 for i, p in enumerate(price))
    return (1 - 6 * d2 / (n * (n * n - 1))) * 100


def to_weekly(daily: pd.DataFrame, include_current: bool) -> pd.DataFrame:
    w = daily.resample("W-FRI").agg({"Close": "last", "Volume": "sum"}).dropna(subset=["Close"])
    now = dt.datetime.now(JST)
    # 週の途中(金曜16時より前)の足は除く
    if not include_current and len(w):
        end = dt.datetime.combine(w.index[-1].date(), dt.time(16), JST)
        if now < end:
            w = w.iloc[:-1]
    return w


def load_universe(args) -> pd.DataFrame:
    if args.codes:
        return pd.DataFrame({"code": args.codes, "name": "", "market": ""})
    path = Path(args.list)
    if not path.exists():
        raise SystemExit(f"{path} がありません。JPXの銘柄一覧を置くか、--codes で指定してください。")
    df = pd.read_excel(path, dtype={"コード": str})
    df = df[df["市場・商品区分"].str.contains("内国株式")]
    if args.market:
        df = df[df["市場・商品区分"].str.contains(args.market)]
    return df.rename(columns={"コード": "code", "銘柄名": "name", "市場・商品区分": "market"})[
        ["code", "name", "market"]]


def analyze(universe: pd.DataFrame, args) -> pd.DataFrame:
    import yfinance as yf

    rows, items = [], universe.to_dict("records")
    for start in range(0, len(items), 100):
        batch = items[start:start + 100]
        tickers = [f"{s['code']}.T" for s in batch]
        print(f"取得中 {start + len(batch)}/{len(items)}", flush=True)
        data = yf.download(tickers, period="2y", interval="1d", group_by="ticker",
                           auto_adjust=False, progress=False, threads=True)
        for s, t in zip(batch, tickers):
            try:
                daily = data[t] if isinstance(data.columns, pd.MultiIndex) else data
                daily = daily.dropna(subset=["Close"])
                if daily.empty:   # 同時取得の衝突などで取れなかった銘柄は1つずつやり直す
                    one = yf.download(t, period="2y", interval="1d", auto_adjust=False,
                                      progress=False, threads=False)
                    if isinstance(one.columns, pd.MultiIndex):
                        one.columns = one.columns.get_level_values(0)
                    daily = one.dropna(subset=["Close"]) if "Close" in one else one
                    time.sleep(0.3)
                w = to_weekly(daily, args.include_current)
                if len(w) < 27:
                    continue
                c, prev = w["Close"], w["Close"].iloc[:-1]
                volume = w["Volume"].iloc[-13:].mean()
                if volume < args.min_volume:
                    continue
                rows.append({
                    "コード": s["code"], "銘柄名": s["name"], "市場": s["market"],
                    "週": w.index[-1].date(), "終値": round(float(c.iloc[-1]), 1),
                    "RCI9": rci(c, 9), "RCI9前週": rci(prev, 9), "RCI13": rci(c, 13),
                    "RCI26": rci(c, 26), "RCI26前週": rci(prev, 26),
                    "MA52": float(c.iloc[-52:].mean()) if len(c) >= 52 else float("nan"),
                    "平均週出来高": int(volume),
                })
            except KeyError:
                continue
        time.sleep(1)   # アクセス集中を避ける
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    # 売買停止などで最新の週がない銘柄は除く
    return df[df["週"] == df["週"].max()]


def screen(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "1":
        hit = (df["RCI9前週"] <= BOTTOM_LINE) & (df["RCI9"] > df["RCI9前週"])
    elif mode == "2":
        hit = ((df["RCI26"] >= TREND_LINE) & (df["RCI9"] <= DIP_LINE)
               & (df["RCI9"] > df["RCI9前週"]) & (df["終値"] > df["MA52"]))
    else:
        hit = ((df["RCI9前週"] <= df["RCI26前週"]) & (df["RCI9"] > df["RCI26"])
               & (df["RCI9"] <= 0) & (df["RCI26"] <= 0))
    order = {"1": ("RCI9前週", True), "2": ("RCI9", True), "3": ("RCI26", False)}[mode]
    return df[hit].sort_values(order[0], ascending=order[1]).round(1)


MCAP_CACHE = {}


def market_cap(code: str) -> float:
    """時価総額(億円)。取得できなければ欠損値"""
    if code not in MCAP_CACHE:
        import yfinance as yf
        try:
            MCAP_CACHE[code] = yf.Ticker(f"{code}.T").fast_info["marketCap"] / 1e8
        except Exception:
            MCAP_CACHE[code] = float("nan")
        time.sleep(0.2)
    return MCAP_CACHE[code]


def show(df: pd.DataFrame, mode: str, min_mcap: float = 0):
    result = screen(df, mode)
    if min_mcap and len(result):
        print(f"時価総額を確認中({len(result)}件)")
        caps = pd.to_numeric(result["コード"].map(market_cap), errors="coerce")
        result = result.assign(時価総額億円=caps.round())
        if caps.isna().any():
            print(f"時価総額を取得できず除外: {int(caps.isna().sum())}件")
        result = result[caps >= min_mcap]
    print(f"\n【{MODES[mode]}】{len(result)}件 (基準週: {df['週'].max()})")
    if len(result):
        cols = ["コード", "銘柄名", "終値", "MA52", "RCI9前週", "RCI9", "RCI13", "RCI26"]
        if min_mcap:
            cols.append("時価総額億円")
        print(result[cols].head(30).to_string(index=False))
        out = f"rci_{MODES[mode]}_{df['週'].max()}.csv"
        result.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"全件を {out} に保存しました")


def main():
    p = argparse.ArgumentParser(description="日本株 週足RCIスクリーナー")
    p.add_argument("--mode", choices=["1", "2", "3", "all"], help="省略するとメニュー表示")
    p.add_argument("--list", default="data_j.xls", help="JPX銘柄一覧ファイル")
    p.add_argument("--codes", nargs="+", help="銘柄コードを直接指定")
    p.add_argument("--market", help="プライム / スタンダード / グロース")
    p.add_argument("--min-volume", type=int, default=0, help="直近13週の平均週出来高の下限(株)")
    p.add_argument("--min-mcap", type=float, default=0, help="時価総額の下限(億円)")
    p.add_argument("--web", action="store_true", help="Webページ用の rci_all.csv を出力")
    p.add_argument("--include-current", action="store_true", help="形成中の今週の足も使う")
    args = p.parse_args()

    df = analyze(load_universe(args), args)
    if df.empty:
        raise SystemExit("データを取得できませんでした。")

    if args.web:
        codes = pd.concat([screen(df, m)["コード"] for m in MODES]).unique()
        print(f"時価総額を確認中({len(codes)}件)", flush=True)
        caps = {c: market_cap(c) for c in codes}
        df.assign(時価総額億円=df["コード"].map(caps)).to_csv(
            "rci_all.csv", index=False, encoding="utf-8-sig")
        print("rci_all.csv を保存しました。Webページに読み込んでください。")
        return

    if args.mode:
        for m in MODES if args.mode == "all" else [args.mode]:
            show(df, m, args.min_mcap)
        return
    while True:
        print("\n" + "  ".join(f"{k}:{v}" for k, v in MODES.items()) + "  q:終了")
        m = input("条件を選んでください > ").strip()
        if m == "q":
            break
        if m in MODES:
            show(df, m, args.min_mcap)


if __name__ == "__main__":
    main()
