import io
import math
import os
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from PIL import Image, ImageDraw, ImageFont

# --- KONFIGURATION ---
TARGET_PLZ = "5507"  # Deine Schweizer PLZ (5507 = Mellingen)
OUTPUT_FILE = "docs/wetter.png"
STAC_URL = "https://data.geo." + "admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-local-forecasting"


# Spectra 6 E-Ink Farbpalette
C_WHITE = "#FFFFFF"
C_BLACK = "#000000"
C_RED = "#E00000"
C_BLUE = "#0000E0"
C_YELLOW = "#E5B800"
C_GREEN = "#00A000"

# Vollständige MeteoSchweiz Symbol-Codes (1-42) -> (Text, Icon-Typ)
SYMBOL_INFO = {
    1: ("Sonnig", "sun"),
    2: ("Leicht bewölkt", "partly"),
    3: ("Wolkig", "partly"),
    4: ("Stark bewölkt", "cloud"),
    5: ("Bedeckt", "cloud"),
    6: ("Regenschauer", "rain"),
    7: ("Schneeregen", "sleet"),
    8: ("Schneeschauer", "snow"),
    9: ("Regenschauer", "rain"),
    10: ("Schneeregen", "sleet"),
    11: ("Schneeschauer", "snow"),
    12: ("Gewitter", "storm"),
    13: ("Gewitter/Regen", "storm"),
    14: ("Regen", "rain"),
    15: ("Schneeregen", "sleet"),
    16: ("Schnee", "snow"),
    17: ("Regen", "rain"),
    18: ("Schneeregen", "sleet"),
    19: ("Schnee", "snow"),
    20: ("Starker Regen", "rain"),
    21: ("Starker Schneeregen", "sleet"),
    22: ("Starker Schnee", "snow"),
    23: ("Gewitter", "storm"),
    24: ("Starkes Gewitter", "storm"),
    25: ("Gewitter/Schauer", "storm"),
    26: ("Hochnebel", "fog"),
    27: ("Hochnebel", "fog"),
    28: ("Nebel", "fog"),
    29: ("Regenschauer", "rain"),
    30: ("Schneeschauer", "snow"),
    31: ("Schneeregen", "sleet"),
    32: ("Schauer", "rain"),
    33: ("Regen", "rain"),
    34: ("Schnee", "snow"),
    35: ("Wechselhaft", "partly"),
    36: ("Gewitter", "storm"),
    37: ("Gewitter/Schnee", "storm"),
    38: ("Gewitter/Regen", "storm"),
    39: ("Gewitter/Schnee", "storm"),
    40: ("Starkes Gewitter", "storm"),
    41: ("Starkes Gewitter", "storm"),
    42: ("Gewitter/Schnee", "storm"),
}

WOCHENTAGE = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]

def draw_weather_icon(draw, x, y, icon_type):
    """Zeichnet klare Vektor-Wetter-Icons optimiert für Spectra 6 E-Ink."""
    def sun(cx, cy, r):
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=C_YELLOW, outline=C_BLACK, width=2)
        for angle in range(0, 360, 45):
            rad = math.radians(angle)
            x1, y1 = cx + math.cos(rad) * (r + 3), cy + math.sin(rad) * (r + 3)
            x2, y2 = cx + math.cos(rad) * (r + 7), cy + math.sin(rad) * (r + 7)
            draw.line([(x1, y1), (x2, y2)], fill=C_YELLOW, width=2)

    def cloud(cx, cy, fill_col=C_WHITE):
        draw.ellipse([cx - 14, cy - 6, cx + 2, cy + 8], fill=fill_col, outline=C_BLACK, width=2)
        draw.ellipse([cx - 6, cy - 12, cx + 12, cy + 6], fill=fill_col, outline=C_BLACK, width=2)
        draw.ellipse([cx + 4, cy - 5, cx + 18, cy + 8], fill=fill_col, outline=C_BLACK, width=2)
        draw.rectangle([cx - 10, cy + 1, cx + 14, cy + 8], fill=fill_col)
        draw.line([(cx - 10, cy + 8), (cx + 14, cy + 8)], fill=C_BLACK, width=2)

    if icon_type == "sun":
        sun(x + 22, y + 20, 10)
    elif icon_type == "partly":
        sun(x + 14, y + 14, 8)
        cloud(x + 22, y + 22)
    elif icon_type == "cloud":
        cloud(x + 20, y + 20)
    elif icon_type == "fog":
        for i, dy in enumerate([10, 18, 26, 34]):
            offset = 4 if i % 2 == 1 else 0
            draw.line([(x + 4 + offset, y + dy), (x + 36 + offset, y + dy)], fill=C_BLACK, width=3)
    elif icon_type == "rain":
        cloud(x + 20, y + 14)
        for dx in [12, 20, 28]:
            draw.line([(x + dx, y + 26), (x + dx - 3, y + 35)], fill=C_BLUE, width=3)
    elif icon_type == "snow":
        cloud(x + 20, y + 14)
        for dx in [12, 20, 28]:
            draw.ellipse([x + dx - 2, y + 27, x + dx + 2, y + 31], fill=C_BLUE)
            draw.ellipse([x + dx - 4, y + 33, x + dx, y + 37], fill=C_BLUE)
    elif icon_type == "sleet":
        cloud(x + 20, y + 14)
        draw.line([(x + 13, y + 26), (x + 10, y + 35)], fill=C_BLUE, width=3)
        draw.ellipse([x + 20, y + 28, x + 25, y + 33], fill=C_BLUE)
        draw.line([(x + 30, y + 26), (x + 27, y + 35)], fill=C_BLUE, width=3)
    elif icon_type == "storm":
        cloud(x + 20, y + 14)
        draw.polygon([(x + 21, y + 22), (x + 15, y + 31), (x + 20, y + 31), (x + 17, y + 40), (x + 26, y + 29), (x + 21, y + 29)], fill=C_RED)

def get_latest_assets():
    col = requests.get(STAC_URL, timeout=30).json()
    col_assets = col.get("assets", {})
    items = requests.get(f"{STAC_URL}/items?limit=5", timeout=30).json().get("features", [])
    valid_items = [i for i in items if i.get("assets")]
    valid_items.sort(key=lambda x: x["id"], reverse=True)
    return col_assets, valid_items[0]["assets"]

def find_asset_url(assets_dict, keyword):
    matches = [v["href"] for k, v in assets_dict.items() if keyword in k]
    matches.sort()
    return matches[-1] if matches else None

def load_csv(url):
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return pd.read_csv(io.BytesIO(r.content), sep=";", encoding="latin1")

def main():
    os.makedirs("docs", exist_ok=True)
    col_assets, item_assets = get_latest_assets()

    meta_url = find_asset_url(col_assets, "meta_point.csv") or find_asset_url(item_assets, "meta_point.csv")
    df_meta = load_csv(meta_url)
    df_meta["postal_code"] = df_meta["postal_code"].astype(str).str.replace(".0", "", regex=False).str.strip()
    match = df_meta[(df_meta["point_type_id"] == 2) & (df_meta["postal_code"] == TARGET_PLZ)]
    
    if match.empty:
        raise ValueError(f"PLZ {TARGET_PLZ} nicht gefunden.")
    
    point_id = match.iloc[0]["point_id"]
    place_name = str(match.iloc[0]["point_name"])

    df_t = load_csv(find_asset_url(item_assets, "tre200h0"))
    df_t = df_t[(df_t["point_type_id"] == 2) & (df_t["point_id"] == point_id)].copy()
    
    df_p = load_csv(find_asset_url(item_assets, "rre150h0"))
    df_p = df_p[(df_p["point_type_id"] == 2) & (df_p["point_id"] == point_id)].copy()

    tz_ch = ZoneInfo("Europe/Zurich")
    now_ch = datetime.now(tz_ch)
    
    df_t["dt"] = pd.to_datetime(df_t["Date"].astype(str), format="%Y%m%d%H%M", utc=True).dt.tz_convert(tz_ch)
    df_p["dt"] = pd.to_datetime(df_p["Date"].astype(str), format="%Y%m%d%H%M", utc=True).dt.tz_convert(tz_ch)

    df = pd.merge(df_t[["dt", "tre200h0"]], df_p[["dt", "rre150h0"]], on="dt")
    df_48h = df[df["dt"] >= now_ch.replace(minute=0, second=0, microsecond=0)].head(48)

    daily_cards = []
    sym_url = find_asset_url(item_assets, "jp2000d0")
    if sym_url:
        df_s = load_csv(sym_url)
        df_s = df_s[(df_s["point_type_id"] == 2) & (df_s["point_id"] == point_id)].copy()
        df_s["dt"] = pd.to_datetime(df_s["Date"].astype(str), format="%Y%m%d%H%M", utc=True).dt.tz_convert(tz_ch)
        
        df["date_only"] = df["dt"].dt.date
        for _, row in df_s.head(4).iterrows():
            d_date = row["dt"].date()
            day_slice = df[df["date_only"] == d_date]
            t_min = day_slice["tre200h0"].min() if not day_slice.empty else 0
            t_max = day_slice["tre200h0"].max() if not day_slice.empty else 0
            p_sum = day_slice["rre150h0"].sum() if not day_slice.empty else 0
            sym_code = int(row["jp2000d0"]) % 100
            desc, icon_type = SYMBOL_INFO.get(sym_code, ("Bewölkt", "partly"))
            wday = WOCHENTAGE[row["dt"].weekday()]
            daily_cards.append({
                "day": f"{wday} {row['dt'].strftime('%d.%m.')}",
                "desc": desc,
                "icon": icon_type,
                "tmin": t_min,
                "tmax": t_max,
                "rain": p_sum
            })

    # 48h-Diagramm
    fig, ax1 = plt.subplots(figsize=(7.6, 2.3), dpi=100)
    fig.patch.set_facecolor(C_WHITE)
    ax1.set_facecolor(C_WHITE)

    ax2 = ax1.twinx()
    ax2.bar(df_48h["dt"], df_48h["rre150h0"], width=0.03, color=C_BLUE, alpha=0.85)
    ax2.set_ylim(0, max(5, df_48h["rre150h0"].max() * 1.3))
    ax2.set_ylabel("Regen (mm)", color=C_BLUE, fontsize=10, fontweight="bold")
    ax2.tick_params(axis="y", colors=C_BLUE, labelsize=9)

    ax1.plot(df_48h["dt"], df_48h["tre200h0"], color=C_RED, linewidth=2.8)
    ax1.axhline(0, color=C_BLACK, linestyle="--", linewidth=1)
    ax1.set_ylabel("Temp (°C)", color=C_RED, fontsize=10, fontweight="bold")
    ax1.tick_params(axis="y", colors=C_RED, labelsize=9)

    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M\n%d.%m", tz=tz_ch))
    ax1.xaxis.set_major_locator(mdates.HourLocator(interval=6))
    ax1.tick_params(axis="x", colors=C_BLACK, labelsize=9)
    ax1.grid(True, axis="y", color=C_BLACK, linestyle=":", linewidth=0.7)
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)

    plt.tight_layout()
    chart_buf = io.BytesIO()
    plt.savefig(chart_buf, format="png", facecolor=C_WHITE)
    plt.close(fig)
    chart_img = Image.open(chart_buf).convert("RGB")

    # Gesamt-Canvas (800x480)
    canvas = Image.new("RGB", (800, 480), C_WHITE)
    draw = ImageDraw.Draw(canvas)

    try:
        f_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
        f_big = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 38)
        f_med = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        f_reg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
        f_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
    except OSError:
        f_title = f_big = f_med = f_reg = f_small = ImageFont.load_default()

    curr_temp = df_48h.iloc[0]["tre200h0"]
    draw.text((20, 15), f"{TARGET_PLZ} {place_name}", fill=C_BLACK, font=f_title)
    draw.text((20, 48), f"Stand: {now_ch.strftime('%d.%m.%Y %H:%M')} Uhr", fill=C_BLACK, font=f_reg)
    draw.text((610, 15), f"{curr_temp:.1f}°C", fill=C_RED, font=f_big)
    draw.line([(20, 75), (780, 75)], fill=C_BLACK, width=2)

    card_w = 182
    for idx, card in enumerate(daily_cards):
        x0 = 20 + idx * (card_w + 10)
        y0 = 85
        draw.rectangle([x0, y0, x0 + card_w, y0 + 115], outline=C_BLACK, width=2)
        draw.text((x0 + 10, y0 + 8), card["day"], fill=C_BLACK, font=f_med)
        draw.text((x0 + 10, y0 + 32), card["desc"], fill=C_BLACK, font=f_reg)
        draw_weather_icon(draw, x0 + card_w - 50, y0 + 6, card["icon"])
        draw.text((x0 + 10, y0 + 60), f"Max: {card['tmax']:.1f}°", fill=C_RED, font=f_med)
        draw.text((x0 + 10, y0 + 84), f"Min: {card['tmin']:.1f}° | {card['rain']:.1f}mm", fill=C_BLUE, font=f_reg)

    canvas.paste(chart_img, (20, 212))
    draw.text((20, 458), "Quelle: MeteoSchweiz (Open Data) | Automatisch generiert für reTerminal E1002", fill=C_BLACK, font=f_small)

    canvas.save(OUTPUT_FILE, format="PNG")
    print("Wetterbild erfolgreich erstellt:", OUTPUT_FILE)

if __name__ == "__main__":
    main()
