"""Data series the videos may chart. All come from FRED (Federal Reserve Bank of St. Louis), downloaded as CSV with
no API key. The model may only pick series from this list; the code checks every pick and drops any it can't load.
"""
import csv
import io

from common import fetch

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"

# id: (what it is, units, original source, first year roughly)
SERIES = {
    "CPIAUCNS": ("US consumer prices (CPI, all items)", "index 1982-84=100", "U.S. Bureau of Labor Statistics", 1913),
    "CPIAUCSL": ("US consumer prices (CPI, seasonally adjusted)", "index 1982-84=100", "U.S. Bureau of Labor Statistics", 1947),
    "PPIACO": ("US producer prices, all commodities", "index 1982=100", "U.S. Bureau of Labor Statistics", 1913),
    "INDPRO": ("US industrial production", "index 2017=100", "Federal Reserve Board", 1919),
    "GDPA": ("US GDP (annual, current dollars)", "billions of dollars", "U.S. Bureau of Economic Analysis", 1929),
    "GDPCA": ("US real GDP (annual, inflation-adjusted)", "billions of chained 2017 dollars", "U.S. Bureau of Economic Analysis", 1929),
    "A191RL1Q225SBEA": ("US real GDP growth (quarterly, annualized)", "percent", "U.S. Bureau of Economic Analysis", 1947),
    "UNRATE": ("US unemployment rate", "percent", "U.S. Bureau of Labor Statistics", 1948),
    "PAYEMS": ("US jobs (nonfarm payrolls)", "thousands of jobs", "U.S. Bureau of Labor Statistics", 1939),
    "FEDFUNDS": ("Federal funds interest rate", "percent", "Federal Reserve Board", 1954),
    "GS10": ("10-year US Treasury yield", "percent", "Federal Reserve Board", 1953),
    "MORTGAGE30US": ("30-year fixed mortgage rate", "percent", "Freddie Mac", 1971),
    "CSUSHPINSA": ("US home prices (Case-Shiller national index)", "index Jan 2000=100", "S&P Dow Jones Indices", 1987),
    "MSPUS": ("Median sale price of US houses", "dollars", "U.S. Census Bureau and HUD", 1963),
    "HOUST": ("US housing starts", "thousands of units per year", "U.S. Census Bureau", 1959),
    "GFDEGDQ188S": ("US federal debt as a share of GDP", "percent of GDP", "U.S. Office of Management and Budget", 1966),
    "B235RC1Q027SBEA": ("US customs duties collected (tariff revenue)", "billions of dollars, annual rate", "U.S. Bureau of Economic Analysis", 1947),
    "BOPGSTB": ("US trade balance, goods and services", "millions of dollars", "U.S. Census Bureau and BEA", 1992),
    "WTISPLC": ("Crude oil price (West Texas Intermediate)", "dollars per barrel", "Federal Reserve Bank of St. Louis", 1946),
    "GASREGW": ("US regular gasoline price", "dollars per gallon", "U.S. Energy Information Administration", 1990),
    "APU0000708111": ("US average price of a dozen eggs", "dollars", "U.S. Bureau of Labor Statistics", 1980),
    "M2SL": ("US money supply (M2)", "billions of dollars", "Federal Reserve Board", 1959),
    "UMCSENT": ("US consumer sentiment", "index 1966=100", "University of Michigan", 1952),
    "NASDAQCOM": ("NASDAQ Composite stock index", "index points", "NASDAQ OMX Group", 1971),
    "MEHOINUSA672N": ("US real median household income", "2023 dollars", "U.S. Census Bureau", 1984),
    "TOTALSL": ("US consumer credit outstanding", "billions of dollars", "Federal Reserve Board", 1943),
    "DRCCLACBS": ("Credit card delinquency rate", "percent", "Federal Reserve Board", 1991),
    "PCOPPUSDM": ("Global copper price", "dollars per metric ton", "International Monetary Fund", 1990),
    "PWHEAMTUSDM": ("Global wheat price", "dollars per metric ton", "International Monetary Fund", 1990),
    "DTWEXBGS": ("US dollar index (broad, trade-weighted)", "index Jan 2006=100", "Federal Reserve Board", 2006),
    "CBBTCUSD": ("Bitcoin price (Coinbase)", "dollars", "Coinbase", 2014),
}


def catalog_text():
    return "\n".join(f"{k}: {v[0]} ({v[1]}), from {v[3]}" for k, v in SERIES.items())


def load_series(sid):
    """[(YYYY-MM-DD, value)] from FRED, or None."""
    t = fetch(FRED_CSV, {"id": sid}, timeout=40)
    if not t or "," not in t:
        return None
    rows = []
    for r in csv.reader(io.StringIO(t)):
        if len(r) < 2 or not r[0][:4].isdigit():
            continue
        try:
            rows.append((r[0], float(r[1])))
        except ValueError:
            continue  # "." marks a missing value
    return rows or None


def yearly(rows, how="mean"):
    """Collapse to one value per year (the mean, or the last value)."""
    by = {}
    for d, v in rows:
        by.setdefault(int(d[:4]), []).append(v)
    return {y: (sum(v) / len(v) if how == "mean" else v[-1]) for y, v in sorted(by.items())}


def yoy(rows):
    """Percent change from a year earlier, for monthly or quarterly data."""
    idx = {d: v for d, v in rows}
    out = []
    for d, v in rows:
        prev = f"{int(d[:4]) - 1}{d[4:]}"
        if prev in idx and idx[prev]:
            out.append((d, (v / idx[prev] - 1) * 100))
    return out


def fmt(v, units):
    u = units.lower()
    if "percent" in u:
        return f"{v:.1f}%"
    if u.startswith("dollars"):
        return f"${v:,.2f}" if abs(v) < 100 else f"${v:,.0f}"
    if "billions" in u:
        return f"${v:,.0f} billion" if "dollar" in u else f"{v:,.0f} billion"
    if "millions of dollars" in u:
        return f"${v / 1000:,.1f} billion"
    if "thousands" in u:
        return f"{v / 1000:,.1f} million" if v >= 1000 else f"{v:,.0f} thousand"
    return f"{v:,.1f}"


def data_facts(sid, transform="level"):
    """Load a series and state a few checked facts from it (first, low, high, latest, and a few round years)."""
    rows = load_series(sid)
    if not rows:
        return None
    name, units, src, _ = SERIES[sid]
    if transform == "yoy":
        rows = yoy(rows)
        name, units = name + ", change from a year earlier", "percent"
    if not rows:
        return None
    ys = yearly(rows)
    years = sorted(ys)
    facts = []
    last_d, last_v = rows[-1]
    facts.append(f"{name}: latest value {fmt(last_v, units)} ({last_d[:7]}).")
    lo = min(years, key=lambda y: ys[y])
    hi = max(years, key=lambda y: ys[y])
    facts.append(f"{name}: yearly average {fmt(ys[years[0]], units)} in {years[0]}, the first year of data.")
    facts.append(f"{name}: lowest yearly average {fmt(ys[lo], units)} in {lo}; highest {fmt(ys[hi], units)} in {hi}.")
    for y in years:
        if (y % 10 == 0 or y in (years[-1] - 1, years[-1] - 5)) and y != years[0]:
            facts.append(f"{name}: yearly average {fmt(ys[y], units)} in {y}.")
    return {"id": sid, "name": name, "units": units, "agency": src, "transform": transform,
            "rows": rows, "yearly": ys, "facts": facts,
            "url": f"https://fred.stlouisfed.org/series/{sid}"}
