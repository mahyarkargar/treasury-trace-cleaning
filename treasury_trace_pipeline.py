#!/usr/bin/env python3
"""
treasury_trace_pipeline.py
==========================
Combined pipeline for cleaning FINRA Treasury TRACE data.

Originally four separate R scripts, ported to Python and merged into one
file with thin wrapper functions per stage.

Stages
------
1. merge_daily_data    : unzip raw .zip archives, build quarterly feather files
2. process_fisd        : process FISD ratings / issues / issuer / amount-out
3. error_filter        : clean cancellations / corrections / reversals
4. fisd_merge_filter   : merge TRACE + FISD, lazy-deletion filter, add extras

Stage 4 follows the LAZY-DELETION update (Jan 2026): no rows are dropped --
filtering is expressed as boolean `flag_*` columns plus a master `flag_keep`.
Outputs are written to BOTH parquet and feather, in `_lazy`-suffixed folders.

Use from the command line:

    python treasury_trace_pipeline.py merge_daily
    python treasury_trace_pipeline.py process_fisd
    python treasury_trace_pipeline.py error_filter
    python treasury_trace_pipeline.py fisd_merge
    python treasury_trace_pipeline.py all

Or import the wrappers directly:

    from treasury_trace_pipeline import (
        run_merge_daily, run_process_fisd, run_error_filter, run_fisd_merge,
        create_filter_variables,
    )

Dependencies
------------
    pip install pandas pyarrow pyreadstat numpy
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import pyreadstat  # only needed for stage 2
except ImportError:
    pyreadstat = None  # checked at run time of stage 2
# =============================================================================
# CONFIG -- edit the paths to match your machine
# =============================================================================
USER = os.environ.get("USER") or os.environ.get("USERNAME")

if USER == "veda":
    SOURCE_PATH = Path("/Volumes/One Touch/TRACE/Treasury/Treasury TRACE Files/")
    DESTINATION_PATH = Path(
        "/Volumes/One Touch/TRACE/Treasury/Treasury TRACE Files Processed")
    PATH0_FISD = Path("/Volumes/One Touch/TRACE/")
elif USER == "lchen97":
    SOURCE_PATH = Path("/u/scratch/l/lchen97/Treasury/raw/")
    DESTINATION_PATH = Path("/u/home/l/lchen97/Treasury TRACE Files Processed")
    PATH0_FISD = Path("/u/home/l/lchen97/Treasury TRACE Files Processed")
elif USER == "lichen":
    SOURCE_PATH = Path("/users/phd/lichen/Treasury TRACE raw/")
    DESTINATION_PATH = Path(
        "/users/phd/lichen/Treasury TRACE Files Processed Monthly")
    PATH0_FISD = Path("/users/phd/lichen/Treasury TRACE Files Processed Monthly")
else:
    SOURCE_PATH = Path("./TRACE/Treasury/Treasury TRACE Files/")
    DESTINATION_PATH = Path("./TRACE/Treasury/Treasury TRACE Files Processed")
    PATH0_FISD = Path("./TRACE/")

# Stage 1 paths
PATH_DAILY_TXT = DESTINATION_PATH / "1_raw_data_daily_txt"
PATH_DAILY_FEATHER = DESTINATION_PATH / "2_raw_data_daily_feather"
PATH_QUARTERLY_FEATHER = DESTINATION_PATH / "2_raw_data_quarterly_feather"

# Stage 2 paths
PATH_FISD_IN = PATH0_FISD / "FISD"
PATH_FISD_OUT = DESTINATION_PATH / "FISD"

# Stage 3 paths
PATH_MONTHLY_IN = DESTINATION_PATH / "2_raw_data_monthly_parquet"
PATH_MONTHLY_OUT = DESTINATION_PATH / "4_ef_data_monthly_parquet"

# Stage 4 paths (LAZY-DELETION)
PATH_MERGE_PARQUET = DESTINATION_PATH / "5_ef_fisd_f_data_monthly_parquet_lazy"
PATH_MERGE_FEATHER = DESTINATION_PATH / "5_ef_fisd_f_data_monthly_feather_lazy"
# =============================================================================
# Shared helpers
# =============================================================================
def clean_column_names(cols) -> list[str]:
    return [re.sub(r"[ /]", "_", c).lower() for c in cols]


def add_seq(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """data.table `sequence(.N), by=...` -> 1, 2, 3, ... within each group."""
    df = df.copy()
    df["count_seq"] = df.groupby(by, dropna=False).cumcount() + 1
    return df


def classify_to_quarter(date_string: str) -> str:
    """'2017-10-25' -> '2017-10' (start month of the calendar quarter)."""
    d = pd.to_datetime(date_string, format="%Y-%m-%d")
    if d.month <= 3:
        qm = "01"
    elif d.month <= 6:
        qm = "04"
    elif d.month <= 9:
        qm = "07"
    else:
        qm = "10"
    return f"{d.year}-{qm}"


def signif(x: float, digits: int = 4) -> float:
    """Match R's signif(x, digits) -- round to N significant figures."""
    if pd.isna(x) or x == 0:
        return x
    return round(x, -int(math.floor(math.log10(abs(x)))) + (digits - 1))


def to_xtable_latex(df: pd.DataFrame, fpath: Path,
                    int_cols: set[str] | None = None) -> None:
    """Write `df` as a LaTeX table that visually matches xtable's default output."""
    int_cols = int_cols or set()
    align = ["r" if pd.api.types.is_numeric_dtype(df[c]) else "l"
             for c in df.columns]
    align_str = "".join(align)

    def _fmt(c: str, v) -> str:
        if pd.isna(v):
            return ""
        if c in int_cols or (pd.api.types.is_integer_dtype(df[c])
                             and not isinstance(v, bool)):
            try:
                return f"{int(v):,}"
            except (TypeError, ValueError):
                return str(v)
        if isinstance(v, float):
            return f"{v:.2f}"
        return str(v)

    lines = ["\\begin{table}[ht]", "\\centering",
             f"\\begin{{tabular}}{{{align_str}}}",
             "  \\hline",
             " " + " & ".join(str(c) for c in df.columns) + " \\\\ ",
             "  \\hline"]
    for _, row in df.iterrows():
        cells = [_fmt(c, row[c]) for c in df.columns]
        lines.append("  " + " & ".join(cells) + " \\\\ ")
    lines += ["  \\hline", "\\end{tabular}", "\\end{table}"]
    fpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
# =============================================================================
# STAGE 1 -- merge daily TRACE files into quarterly feather files
# =============================================================================
def _custom_read(file_path: Path, str_filter: str, n_drop_tail: int,
                 write_to_feather: bool = False) -> pd.DataFrame | None:
    fname = file_path.name
    if str_filter not in fname:
        return None
    m = re.search(r"20\d{2}-\d{2}-\d{2}", fname)
    if m is None:
        print(f"[skip] no date in name: {fname}")
        return None
    yyyymmdd = m.group(0)

    print(f"reading file : {fname}")
    if str_filter == "TSY":
        df = pd.read_csv(file_path, sep="|", header=0, low_memory=False,
                         engine="python", on_bad_lines="skip")
    else:
        return None

    if n_drop_tail > 0:
        df = df.iloc[:-n_drop_tail].copy()

    if write_to_feather:
        out_dir = PATH_DAILY_FEATHER / yyyymmdd
        out_dir.mkdir(parents=True, exist_ok=True)
        out_name = fname.replace(".txt", "")
        df.reset_index(drop=True).to_feather(out_dir / f"{out_name}.feather")
    return df


def _unzip_year_archives() -> None:
    temp_root = SOURCE_PATH / "temp"
    temp_root.mkdir(parents=True, exist_ok=True)
    for zip_file in sorted(SOURCE_PATH.glob("*.zip")):
        m = re.search(r"20\d{2}", zip_file.stem)
        if m is None:
            continue
        target = temp_root / m.group(0)
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_file) as zf:
            zf.extractall(target)
        print(f"unzipped {zip_file.name} -> {target}")


def _unzip_daily_archives() -> None:
    temp_root = SOURCE_PATH / "temp"
    for year_folder in sorted(temp_root.iterdir()):
        if not year_folder.is_dir():
            continue
        for inner_zip in sorted(year_folder.glob("*.zip")):
            m = re.search(r"20\d{2}-\d{2}-\d{2}", inner_zip.stem)
            if m is None:
                continue
            year_quarter = classify_to_quarter(m.group(0))
            target = PATH_DAILY_TXT / year_quarter
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(inner_zip) as zf:
                zf.extractall(target)
    shutil.rmtree(temp_root, ignore_errors=True)


def _build_quarterly_feathers() -> None:
    PATH_QUARTERLY_FEATHER.mkdir(parents=True, exist_ok=True)
    for yq_folder in sorted(PATH_DAILY_TXT.iterdir()):
        if not yq_folder.is_dir():
            continue
        frames = []
        for f in sorted(yq_folder.glob("*.txt")):
            df = _custom_read(f, str_filter="TSY", n_drop_tail=2,
                              write_to_feather=False)
            if df is not None and not df.empty:
                frames.append(df)
        if not frames:
            print(f"[skip] no data in {yq_folder.name}")
            continue
        trade_data = pd.concat(frames, ignore_index=True, sort=False)
        out = (PATH_QUARTERLY_FEATHER /
               f"treasury-trace-data-clean-{yq_folder.name}.feather")
        trade_data.reset_index(drop=True).to_feather(out)
        print(f"wrote {out}")
        del trade_data, frames


def run_merge_daily() -> None:
    """Stage 1 wrapper: unzip raw archives and stack into quarterly feathers."""
    print("\n=== STAGE 1: merge_daily_data ===")
    t0 = time.perf_counter()
    _unzip_year_archives()
    _unzip_daily_archives()
    _build_quarterly_feathers()
    print(f"stage 1 done in {time.perf_counter() - t0:.1f}s")
# =============================================================================
# STAGE 2 -- process FISD ratings + fundamentals
# =============================================================================
FISD_ID = ["issue_id", "issuer_id", "issuer_cusip", "issue_cusip",
           "complete_cusip", "prospectus_issuer_name", "issue_name",
           "maturity", "offering_date"]


def _read_dta(path: Path) -> pd.DataFrame:
    if pyreadstat is None:
        raise SystemExit("Install pyreadstat: pip install pyreadstat")
    df, _ = pyreadstat.read_dta(str(path))
    df.columns = [c.lower() for c in df.columns]
    return df


def _assign_rating_code(df: pd.DataFrame) -> pd.DataFrame:
    """Map (rating, rating_type) -> numeric code per Mergent's dictionary."""
    rating = df["rating"].astype("string")
    rtype = df["rating_type"].astype("string")
    table = [
        # DPR
        ("A","DPR",6),("A+","DPR",5),("A-","DPR",7),("AA","DPR",3),
        ("AA+","DPR",2),("AA-","DPR",4),("AAA","DPR",1),("B","DPR",15),
        ("B+","DPR",14),("B-","DPR",16),("BB","DPR",12),("BB+","DPR",11),
        ("BB-","DPR",13),("BBB","DPR",9),("BBB+","DPR",8),("BBB-","DPR",10),
        ("CCC","DPR",18),("DD","DPR",25),
        # SPR
        ("A","SPR",6),("A+","SPR",5),("A-","SPR",7),("AA","SPR",3),
        ("AA+","SPR",2),("AA-","SPR",4),("AAA","SPR",1),("B","SPR",15),
        ("B+","SPR",14),("B-","SPR",16),("BB","SPR",12),("BB+","SPR",11),
        ("BB-","SPR",13),("BBB","SPR",9),("BBB+","SPR",8),("BBB-","SPR",10),
        ("C","SPR",21),("CC","SPR",20),("CCC","SPR",18),("CCC+","SPR",17),
        ("CCC-","SPR",19),("D","SPR",25),
        # MR
        ("A","MR",6),("A1","MR",5),("A2","MR",6),("A3","MR",7),
        ("Aa","MR",3),("Aa1","MR",2),("Aa2","MR",3),("Aa3","MR",4),
        ("Aaa","MR",1),("B","MR",15),("B1","MR",14),("B2","MR",15),
        ("B3","MR",16),("Ba","MR",12),("Ba1","MR",11),("Ba2","MR",12),
        ("Ba3","MR",13),("Baa","MR",9),("Baa1","MR",8),("Baa2","MR",9),
        ("Baa3","MR",10),("C","MR",21),("Ca","MR",20),("Caa","MR",18),
        ("Caa1","MR",17),("Caa2","MR",18),("Caa3","MR",19),
        # FR
        ("A","FR",6),("A+","FR",5),("A-","FR",7),("AA","FR",3),
        ("AA+","FR",2),("AA-","FR",4),("AAA","FR",1),("B","FR",15),
        ("B+","FR",14),("B-","FR",16),("BB","FR",12),("BB+","FR",11),
        ("BB-","FR",13),("BBB","FR",9),("BBB+","FR",8),("BBB-","FR",10),
        ("C","FR",21),("CC","FR",20),("CCC","FR",18),("CCC+","FR",17),
        ("CCC-","FR",19),("D","FR",25),("DD","FR",24),("DDD","FR",23),
    ]
    conds = [(rating == r) & (rtype == t) for r, t, _ in table]
    vals = [c for _, _, c in table]
    df["rating_code"] = np.select(conds, vals, default=np.nan)
    return df


def _mean_letter(code: float) -> str:
    if pd.isna(code):
        return "NR"
    edges = [(1.5,"AAA"),(2.5,"AA+"),(3.5,"AA"),(4.5,"AA-"),(5.5,"A+"),
             (6.5,"A"),(7.5,"A-"),(8.5,"BBB+"),(9.5,"BBB"),(10.5,"BBB-"),
             (11.5,"BB+"),(12.5,"BB"),(13.5,"BB-"),(14.5,"B+"),(15.5,"B"),
             (16.5,"B-"),(17.5,"CCC+"),(18.5,"CCC"),(19.5,"CCC-"),
             (20.5,"CC"),(21.5,"C")]
    for thr, lab in edges:
        if code <= thr:
            return lab
    return "D"


def _process_ratings() -> pd.DataFrame:
    print("loading ratings.dta")
    ratings = _read_dta(PATH_FISD_IN / "ratings.dta")
    if "reason" in ratings.columns:
        ratings = ratings.rename(columns={"reason": "rating_reason"})

    sort_keys = FISD_ID + ["rating_type", "rating_date"]
    ratings = ratings.sort_values(sort_keys, kind="mergesort").reset_index(drop=True)
    grp = ["rating_type", "rating_date"] + FISD_ID
    ratings["count_seq"] = ratings.groupby(grp, dropna=False).cumcount() + 1
    ratings = ratings.loc[ratings["count_seq"] == 1].drop(columns="count_seq")

    ratings = _assign_rating_code(ratings)

    grp_date = ["rating_date"] + FISD_ID
    ratings["mean_rating_code"] = ratings.groupby(grp_date, dropna=False)\
        ["rating_code"].transform(lambda s: s.mean(skipna=True))
    ratings["mean_rating"] = ratings["mean_rating_code"].apply(_mean_letter)
    ratings = ratings.loc[ratings["mean_rating"] != "NR"].copy()

    ig = ratings.get("investment_grade", pd.Series([""] * len(ratings))).astype("string")
    ig_code = pd.Series(np.nan, index=ratings.index, dtype="float64")
    ig_code[ig == "Y"] = 1.0
    ig_code[ig == "N"] = 0.0
    ratings["investment_grade_code"] = ig_code

    ratings["mean_investmentgrade_code"] = ratings.groupby(grp_date, dropna=False)\
        ["investment_grade_code"].transform(lambda s: s.mean(skipna=True))

    ratings["mean_investment_grade"] = pd.Series([pd.NA] * len(ratings), dtype="string")
    mig = ratings["mean_investmentgrade_code"]
    ratings.loc[mig >= 0.34, "mean_investment_grade"] = "Y"
    ratings.loc[(mig < 0.34) & mig.notna(), "mean_investment_grade"] = "N"

    ratings = ratings.sort_values(["issue_id", "rating_date"]).reset_index(drop=True)
    grp_keys = ["issue_id", "complete_cusip"]
    for c in ("mean_investmentgrade_code", "mean_investment_grade"):
        ratings[c] = ratings.groupby(grp_keys, dropna=False)[c]\
            .transform(lambda s: s.ffill().bfill())

    def _ig_letter(code):
        if pd.isna(code):
            return "NR"
        return "Y" if code <= 10 else "N"
    ratings["mean_ig_rating"] = ratings["mean_rating_code"].apply(_ig_letter)
    return ratings


def _build_databases(ratings_db: pd.DataFrame) -> None:
    print("loading issues.dta, issuer.dta, fisd_hist_amt_out.csv")
    issue_db = _read_dta(PATH_FISD_IN / "issues.dta")
    issuer_db = _read_dta(PATH_FISD_IN / "issuer.dta")
    amt_out_db = pd.read_csv(PATH_FISD_IN / "fisd_hist_amt_out.csv")
    amt_out_db.columns = [c.lower() for c in amt_out_db.columns]

    issuer_cols = ["issuer_id","agent_id","country_domicile","legal_name",
                   "addr1","addr2","city","state","zipcode","province","country",
                   "main_phone","main_fax","note"]
    issuer_db = issuer_db[[c for c in issuer_cols if c in issuer_db.columns]]

    bond_fund = issue_db.merge(issuer_db, on="issuer_id", how="outer")

    overlap = ["action_amount","action_price","action_type",
               "amount_outstanding","effective_date"]
    overlap_with_id = overlap + ["issue_id"]
    bond_fund_amt = bond_fund[[c for c in overlap_with_id if c in bond_fund.columns]].copy()
    bond_fund_char = bond_fund.drop(columns=[c for c in overlap if c in bond_fund.columns])

    join_cols = [c for c in overlap_with_id
                 if c in amt_out_db.columns and c in bond_fund_amt.columns]
    amt_out_db = amt_out_db.merge(bond_fund_amt, on=join_cols, how="outer")
    bond_fund = bond_fund_char.merge(amt_out_db, on="issue_id", how="outer")

    bond_fund = bond_fund.rename(columns={
        "complete_cusip":"cusip_id",
        "rule_144a":"rule_144a_fl",
        "convertible":"cnvrb_fl",
        "maturity":"mtrty_dt",
        "offering_date":"offering_dt",
        "effective_date":"effective_dt",
    })
    for dcol in ("mtrty_dt","offering_dt","effective_dt"):
        if dcol in bond_fund.columns:
            bond_fund[dcol] = pd.to_datetime(bond_fund[dcol], errors="coerce")
    if "issue_name" in bond_fund.columns:
        bond_fund["sinking_fund"] = np.where(
            bond_fund["issue_name"].astype("string").str.contains("SINK", na=False),
            "Y", "N")
    bond_fund = bond_fund.drop_duplicates().reset_index(drop=True)

    keep = [c for c in FISD_ID + ["rule_144a","convertible","effective_date"]
            if c in issue_db.columns]
    issue_crop = issue_db[keep].copy()
    bond_ratings = issue_crop.merge(ratings_db, on=FISD_ID, how="outer")
    bond_ratings = bond_ratings.rename(columns={
        "complete_cusip":"cusip_id",
        "rule_144a":"rule_144a_fl",
        "convertible":"cnvrb_fl",
        "maturity":"mtrty_dt",
        "offering_date":"offering_dt",
        "effective_date":"effective_dt",
        "rating_date":"rating_dt",
    })
    for dcol in ("mtrty_dt","offering_dt","effective_dt","rating_dt"):
        if dcol in bond_ratings.columns:
            bond_ratings[dcol] = pd.to_datetime(bond_ratings[dcol], errors="coerce")
    bond_ratings = bond_ratings.drop_duplicates().reset_index(drop=True)

    drop_cols = ["rating_type","rating","rating_status","rating_reason",
                 "rating_status_date","rating_code","investment_grade",
                 "investment_grade_code"]
    drop_cols = [c for c in drop_cols if c in bond_ratings.columns]
    bond_ratings_unique = (bond_ratings.drop(columns=drop_cols)
                           .drop_duplicates().reset_index(drop=True))

    PATH_FISD_OUT.mkdir(parents=True, exist_ok=True)
    print("writing outputs (feather + parquet)")
    for name, frame in [("bond_fundamentals", bond_fund),
                        ("bond_ratings", bond_ratings),
                        ("bond_ratings_unique", bond_ratings_unique)]:
        frame.reset_index(drop=True).to_feather(PATH_FISD_OUT / f"{name}.feather")
        frame.to_parquet(PATH_FISD_OUT / f"{name}.parquet", index=False)
    amt_out_db.to_parquet(PATH_FISD_OUT / "amt_out_db.parquet", index=False)


def run_process_fisd() -> None:
    """Stage 2 wrapper: build bond_fundamentals / bond_ratings / unique."""
    print("\n=== STAGE 2: process_fisd ===")
    t0 = time.perf_counter()
    ratings_db = _process_ratings()
    _build_databases(ratings_db)
    print(f"stage 2 done in {time.perf_counter() - t0:.1f}s")
# =============================================================================
# STAGE 3 -- error filter (cancellations / corrections / reversals)
# =============================================================================
DN_VARS = ["cusip","quantity","price_type_code","price",
           "execution_date","execution_time",
           "buy_sell_indicator","contra_party_indicator",
           "first_trade_control_date","first_trade_control_number"]
DN_VARS_2 = [v for v in DN_VARS
             if v not in ("first_trade_control_date","first_trade_control_number")]


def _two_step_filter(data_main: pd.DataFrame,
                     data_ref: pd.DataFrame,
                     ref_dt_col: str,
                     ref_prior_ref_col: str,
                     ref_prior_rpt_dt_col: str
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two-pass anti-join used by both X|C and Y removal.

    Pass 1 matches dn_vars + reference_number + report-date + count_seq;
    pass 2 falls back to dn_vars_2 + count_seq. Both passes also enforce
    `data_main.datetime_rpt <= data_ref[ref_dt_col]`.
    """
    main = add_seq(data_main, DN_VARS)
    ref = add_seq(data_ref, DN_VARS)
    keys1 = DN_VARS + ["count_seq"]
    ref_align = ref.rename(columns={
        ref_prior_ref_col: "reference_number",
        ref_prior_rpt_dt_col: "trade_report_date",
    })
    keys1_full = keys1 + ["reference_number", "trade_report_date"]
    main_with_idx = main.reset_index().rename(columns={"index": "_main_idx"})
    ref_with_idx = ref_align.reset_index().rename(columns={"index": "_ref_idx"})
    merged = main_with_idx.merge(
        ref_with_idx[["_ref_idx", *keys1_full, ref_dt_col]],
        on=keys1_full, how="inner")
    if not merged.empty:
        merged = merged.loc[merged["datetime_rpt"] <= merged[ref_dt_col]]
    matched_main = pd.Index(merged["_main_idx"].unique() if not merged.empty else [])
    matched_ref = pd.Index(merged["_ref_idx"].unique() if not merged.empty else [])
    data_step1 = main.loc[~main.index.isin(matched_main)].copy()
    ref_step1 = ref_align.loc[~ref_align.index.isin(matched_ref)].copy()

    data_step1 = data_step1.drop(columns="count_seq", errors="ignore")
    ref_step1 = ref_step1.drop(columns="count_seq", errors="ignore")
    data_step1 = add_seq(data_step1, DN_VARS_2)
    ref_step1 = add_seq(ref_step1, DN_VARS_2)
    keys2 = DN_VARS_2 + ["count_seq"]
    main_with_idx = data_step1.reset_index().rename(columns={"index": "_main_idx"})
    ref_with_idx = ref_step1.reset_index().rename(columns={"index": "_ref_idx"})
    merged2 = main_with_idx.merge(
        ref_with_idx[["_ref_idx", *keys2, ref_dt_col]],
        on=keys2, how="inner")
    if not merged2.empty:
        merged2 = merged2.loc[merged2["datetime_rpt"] <= merged2[ref_dt_col]]
    matched_main2 = pd.Index(merged2["_main_idx"].unique() if not merged2.empty else [])
    matched_ref2 = pd.Index(merged2["_ref_idx"].unique() if not merged2.empty else [])
    data_remaining = data_step1.loc[~data_step1.index.isin(matched_main2)].copy()
    ref_unmatched = ref_step1.loc[~ref_step1.index.isin(matched_ref2)].copy()
    data_remaining = data_remaining.drop(columns="count_seq", errors="ignore")
    ref_unmatched = ref_unmatched.drop(columns="count_seq", errors="ignore")
    return data_remaining, ref_unmatched


def _process_one_ef_file(path_in: Path,
                         unmatched_xc2: pd.DataFrame,
                         unmatched_r2: pd.DataFrame
                         ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    print(f"\nCleaning file {path_in.name}")
    t0 = time.perf_counter()

    DATA0 = pd.read_parquet(path_in)
    DATA0.columns = clean_column_names(DATA0.columns)
    first_date = DATA0["execution_date"].min()

    DATA0["reference_number"] = pd.to_numeric(DATA0["reference_number"], errors="coerce")
    DATA0["prior_reference_number"] = pd.to_numeric(
        DATA0["prior_reference_number"], errors="coerce")

    def _build_dt(date_col: str, time_col: str, out: str) -> None:
        d = DATA0[date_col].astype("string").str.replace("-", "", regex=False)
        t = DATA0[time_col].astype("string").str.replace(":", "", regex=False)\
            .str.zfill(6)
        DATA0[out] = pd.to_datetime(d + t, format="%Y%m%d%H%M%S", errors="coerce")
    _build_dt("trade_report_date", "trade_report_time", "datetime_rpt")
    _build_dt("execution_date", "execution_time", "datetime_exctn")

    n_obs = len(DATA0)
    n_can = int((DATA0["trade_status"] == "X").sum())
    n_cor = int((DATA0["trade_status"] == "C").sum())
    n_cor_new = int((DATA0["trade_status"] == "R").sum())
    n_rev = int((DATA0["trade_status"] == "Y").sum())

    DATA0 = DATA0.sort_values(["trade_report_date","trade_report_time",
                               "record_count_num"]).reset_index(drop=True)

    is_xc = DATA0["trade_status"].isin(["X","C"])
    temp_xc = pd.concat([DATA0.loc[is_xc].copy(), unmatched_xc2],
                        ignore_index=True, sort=False)
    DATA1 = DATA0.loc[~is_xc].copy().reset_index(drop=True)
    if "datetime_rpt" in temp_xc.columns:
        temp_xc = temp_xc.rename(columns={"datetime_rpt": "tempX_datetime_rpt"})
    DATA3, unmatched_xc2_new = _two_step_filter(
        DATA1, temp_xc,
        ref_dt_col="tempX_datetime_rpt",
        ref_prior_ref_col="prior_reference_number",
        ref_prior_rpt_dt_col="prior_trade_report_date")
    if not unmatched_xc2_new.empty:
        unmatched_xc2_new = unmatched_xc2_new.loc[
            unmatched_xc2_new["execution_date"] < first_date].copy()

    is_y = DATA3["trade_status"] == "Y"
    temp_r = pd.concat([DATA3.loc[is_y].copy(), unmatched_r2],
                       ignore_index=True, sort=False)
    DATA4 = DATA3.loc[~is_y].copy().reset_index(drop=True)
    if "datetime_rpt" in temp_r.columns:
        temp_r = temp_r.rename(columns={"datetime_rpt": "tempR_datetime_rpt"})
    DATA6, unmatched_r2_new = _two_step_filter(
        DATA4, temp_r,
        ref_dt_col="tempR_datetime_rpt",
        ref_prior_ref_col="prior_reference_number",
        ref_prior_rpt_dt_col="prior_trade_report_date")
    if not unmatched_r2_new.empty:
        unmatched_r2_new = unmatched_r2_new.loc[
            unmatched_r2_new["execution_date"] < first_date].copy()
        unmatched_r2_new = unmatched_r2_new.rename(
            columns={"tempR_datetime_rpt": "datetime_rpt"})

    if not unmatched_xc2_new.empty and "tempX_datetime_rpt" in unmatched_xc2_new.columns:
        unmatched_xc2_new = unmatched_xc2_new.rename(
            columns={"tempX_datetime_rpt": "datetime_rpt"})

    pos = re.search(r"20\d{2}-\d{2}", path_in.name)
    yyyymm = pos.group(0) if pos else "unknown"
    PATH_MONTHLY_OUT.mkdir(parents=True, exist_ok=True)
    out = PATH_MONTHLY_OUT / f"errorfilter-treasury-trace-data-clean-{yyyymm}.parquet"
    DATA6.to_parquet(out, index=False)
    print(f"  wrote {out}  ({len(DATA6):,} rows, took {time.perf_counter()-t0:.1f}s)")

    return unmatched_xc2_new, unmatched_r2_new, dict(
        period=yyyymm, n_obs=n_obs, n_can=n_can, n_cor=n_cor,
        n_cor_new=n_cor_new, n_rev=n_rev, n_kept=len(DATA6))


def run_error_filter() -> None:
    """Stage 3 wrapper: error-filter all monthly files (newest -> oldest)."""
    print("\n=== STAGE 3: error_filter ===")
    files = sorted(PATH_MONTHLY_IN.glob("*.parquet"), reverse=True)
    if not files:
        raise SystemExit(f"no input files found in {PATH_MONTHLY_IN}")
    unmatched_xc2 = pd.DataFrame()
    unmatched_r2 = pd.DataFrame()
    all_stats = []
    t0 = time.perf_counter()
    for f in files:
        unmatched_xc2, unmatched_r2, stats = _process_one_ef_file(
            f, unmatched_xc2, unmatched_r2)
        all_stats.append(stats)
    PATH_MONTHLY_OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_stats).to_csv(PATH_MONTHLY_OUT / "_filter_stats.csv", index=False)
    print(f"stage 3 done in {time.perf_counter() - t0:.1f}s")
# =============================================================================
# STAGE 4 -- LAZY-DELETION merge of TRACE with FISD
# =============================================================================
# All rows are kept; filters become boolean `flag_*` columns plus a master
# `flag_keep`. Outputs go to BOTH parquet and feather, in `_lazy` folders.
TRACE_ID = ["cusip_id"]

BOND_FUND_VAR = TRACE_ID + [
    "mtrty_dt","issue_id","bond_type","industry_code","industry_group",
    "asset_backed","cnvrb_fl","exchangeable","slob","putable","foreign_currency",
    "yankee","private_placement","perpetual","unit_deal","preferred_security",
    "interest_frequency","offering_amt","amount_outstanding","coupon",
    "coupon_type","coupon_change_indicator","offering_dt","effective_dt",
    "sinking_fund","issue_cusip","issuer_cusip","issuer_id","offering_price",
    "naics_code","sic_code","last_interest_date","principal_amt"]

BOND_RATING_VAR = TRACE_ID + [
    "rating_dt","mean_rating_code","mean_rating","mean_investmentgrade_code",
    "mean_investment_grade","mean_ig_rating"]

US_GOV = ["O10Y","O13W","O26W","O2Y","O30Y","O3Y","O4W","O52W","O5Y","O7Y",
          "USBD","USBL","USNT","USSI","USSP","USTC"]


# -----------------------------------------------------------------------------
# Extra dealer/duplication filtering variables
# -----------------------------------------------------------------------------
def create_filter_variables(df: pd.DataFrame,
                            holiday_list: list | None = None) -> pd.DataFrame:
    """
    Add dealer-counterparty / double-counting / time variables in one call.

    Adds (and returns) the following columns:
      execution_date, settlement_date            (cast to datetime if not already)
      trd_exctn_month, trd_exctn_year, trd_exctn_quarter
      settlement_execution_bdate                 (business-day delta)
      D_counterparts, D_counterparts2           (DD, DC, CD, ATS, A, B, S, N, P)
      DD_duplications_to_remove(2)
      effective_reporting_party_type(2)         (D|T -> ED;  variant 2 also folds N)
      effective_contra_party_indicator(2)       (same logic)
      remove_ATS_double_counting_by_ED         (both sides ED + buy)
      remove_ATS_double_counting_by_ED_2       (variant 2)
      remove_ATS_double_counting_by_only_D_reporting   (T reporter + D contra)
      remove_ATS_double_counting_by_FINRA_method       (ats=Y + buy)

    Pure column-add; never drops rows.
    """
    df = df.copy()

    if not np.issubdtype(df["execution_date"].dtype, np.datetime64):
        df["execution_date"] = pd.to_datetime(df["execution_date"],
                                              format="%Y-%m-%d", errors="coerce")
    if not np.issubdtype(df["settlement_date"].dtype, np.datetime64):
        df["settlement_date"] = pd.to_datetime(df["settlement_date"],
                                               format="%Y-%m-%d", errors="coerce")

    df["trd_exctn_month"] = df["execution_date"].dt.to_period("M")
    df["trd_exctn_year"] = df["execution_date"].dt.year
    df["trd_exctn_quarter"] = df["execution_date"].dt.to_period("Q")

    if holiday_list is None:
        holiday_list = []
    exec_d = df["execution_date"].to_numpy(dtype="datetime64[D]")
    sett_d = df["settlement_date"].to_numpy(dtype="datetime64[D]")
    valid = ~(pd.isna(df["execution_date"]) | pd.isna(df["settlement_date"]))
    bdays = np.full(len(df), np.nan, dtype="float64")
    if valid.any():
        bdays[valid.values] = np.busday_count(
            exec_d[valid.values], sett_d[valid.values],
            holidays=np.array(holiday_list, dtype="datetime64[D]")
            if len(holiday_list) else [])
    df["settlement_execution_bdate"] = bdays

    rp = df["reporting_party_type"]
    cp = df["contra_party_indicator"]
    bs = df["buy_sell_indicator"]

    df["D_counterparts"] = ""
    df.loc[(rp == "D") & (cp == "D"), "D_counterparts"] = "DD"
    df.loc[((rp == "D") & (cp == "C") & (bs == "S")) |
           ((cp == "D") & (rp == "C") & (bs == "B")), "D_counterparts"] = "DC"
    df.loc[((rp == "D") & (cp == "C") & (bs == "B")) |
           ((cp == "D") & (rp == "C") & (bs == "S")), "D_counterparts"] = "CD"
    df.loc[(rp == "T") | (cp == "T"), "D_counterparts"] = "ATS"
    for code in ("A","B","S","N","P"):
        df.loc[cp == code, "D_counterparts"] = code

    df["D_counterparts2"] = df["D_counterparts"]
    df.loc[(rp.isin(["D","N"])) & (cp.isin(["D","N"])),
           "D_counterparts2"] = "DD"

    df["DD_duplications_to_remove"] = (
        ((df["D_counterparts"] == "DD") & (bs == "B")).astype(int))
    df["DD_duplications_to_remove2"] = (
        ((df["D_counterparts2"] == "DD") & (bs == "B")).astype(int))

    df["effective_reporting_party_type"] = rp
    df.loc[rp.isin(["D","T"]), "effective_reporting_party_type"] = "ED"
    df["effective_reporting_party_type2"] = rp
    df.loc[rp.isin(["D","T","N"]), "effective_reporting_party_type2"] = "ED"
    df["effective_contra_party_indicator"] = cp
    df.loc[cp.isin(["D","T"]), "effective_contra_party_indicator"] = "ED"
    df["effective_contra_party_indicator2"] = cp
    df.loc[cp.isin(["D","T","N"]), "effective_contra_party_indicator2"] = "ED"

    df["remove_ATS_double_counting_by_ED"] = (
        (df["effective_reporting_party_type"] == "ED") &
        (df["effective_contra_party_indicator"] == "ED") &
        (bs == "B")).astype(int)
    df["remove_ATS_double_counting_by_ED_2"] = (
        (df["effective_reporting_party_type2"] == "ED") &
        (df["effective_contra_party_indicator2"] == "ED") &
        (bs == "B")).astype(int)
    df["remove_ATS_double_counting_by_only_D_reporting"] = (
        (rp == "T") & (cp == "D")).astype(int)
    df["remove_ATS_double_counting_by_FINRA_method"] = (
        (df.get("ats_indicator") == "Y") & (bs == "B")).astype(int)

    return df


def _read_fisd_table(name: str, columns: list[str]) -> pd.DataFrame:
    pq = PATH_FISD_OUT / f"{name}.parquet"
    ft = PATH_FISD_OUT / f"{name}.feather"
    if pq.exists():
        return pd.read_parquet(pq, columns=columns)
    if ft.exists():
        df = pd.read_feather(ft)
        return df[[c for c in columns if c in df.columns]]
    raise FileNotFoundError(f"Neither {pq} nor {ft} exists. Run process_fisd first.")


def _merge_one_file(filepath: Path,
                    bond_fundamentals: pd.DataFrame,
                    bond_rating_unique: pd.DataFrame) -> dict:
    pos = re.search(r"20\d{2}-\d{2}", filepath.name)
    yyyymm = pos.group(0) if pos else "unknown"
    print(f"\nProcessing {yyyymm}")
    t0 = time.perf_counter()

    # 1. Load TRACE
    trace_db = pd.read_parquet(filepath)
    if "cusip" in trace_db.columns and "cusip_id" not in trace_db.columns:
        trace_db = trace_db.rename(columns={"cusip": "cusip_id"})
    for c in ("execution_date", "settlement_date"):
        if c in trace_db.columns:
            trace_db[c] = pd.to_datetime(trace_db[c], errors="coerce")

    n_obs = len(trace_db)
    n_bonds = trace_db["cusip_id"].nunique(dropna=True)
    trace_db = trace_db.copy()
    trace_db["temp_id"] = np.arange(len(trace_db))

    # 2. Left-join with bond fundamentals
    for c in ("effective_dt", "mtrty_dt", "offering_dt"):
        if c in bond_fundamentals.columns:
            bond_fundamentals[c] = pd.to_datetime(bond_fundamentals[c],
                                                  errors="coerce")
    merge_db = trace_db.merge(bond_fundamentals, on="cusip_id",
                              how="left", suffixes=("", "_fund"))
    merge_db["flag_matched_fisd"] = merge_db["issue_id"].notna()

    # 3. Effective-date selection
    has_eff = merge_db["effective_dt"].notna()
    earlier = merge_db.loc[has_eff &
                           (merge_db["execution_date"] > merge_db["effective_dt"])]
    if not earlier.empty:
        earlier = earlier.loc[earlier.groupby("temp_id")["effective_dt"].idxmax()]
    earlier_ids = set(earlier["temp_id"])

    later = merge_db.loc[has_eff &
                         (merge_db["execution_date"] <= merge_db["effective_dt"])]
    later = later.loc[~later["temp_id"].isin(earlier_ids)]
    if not later.empty:
        later = later.loc[later.groupby("temp_id")["effective_dt"].idxmin()]
    later_ids = set(later["temp_id"])

    none = merge_db.loc[~has_eff &
                        ~merge_db["temp_id"].isin(earlier_ids | later_ids)]
    merge_db = pd.concat([none, earlier, later], ignore_index=True)

    n_obs_matched_f = int(merge_db["flag_matched_fisd"].sum())
    n_bonds_matched_f = (merge_db.loc[merge_db["flag_matched_fisd"], "cusip_id"]
                         .nunique(dropna=True))

    # 4. Extra variables
    merge_db["ins_amount_outstanding"] = merge_db["offering_amt"]
    mask = merge_db["flag_matched_fisd"] & (
        merge_db["execution_date"] > merge_db["effective_dt"])
    merge_db.loc[mask, "ins_amount_outstanding"] = merge_db.loc[mask,
                                                                "amount_outstanding"]
    merge_db["time_to_maturity"] = (
        (merge_db["mtrty_dt"] - merge_db["execution_date"]).dt.days)
    merge_db["time_to_offering"] = (
        (merge_db["execution_date"] - merge_db["offering_dt"]).dt.days)

    # 5. Filter flags (NO DELETION)
    merge_db["flag_us_gov"] = merge_db["bond_type"].isin(US_GOV)
    merge_db["flag_mtrty_missing"] = merge_db["mtrty_dt"].isna()
    merge_db["flag_iao_missing"] = merge_db["ins_amount_outstanding"].isna()
    merge_db["flag_after_maturity"] = (
        merge_db["mtrty_dt"].notna() &
        (merge_db["execution_date"] > merge_db["mtrty_dt"]))

    # Master keep flag
    merge_db["flag_keep"] = (
        merge_db["flag_matched_fisd"] &
        merge_db["flag_us_gov"] &
        ~merge_db["flag_mtrty_missing"] &
        ~merge_db["flag_iao_missing"] &
        ~merge_db["flag_after_maturity"])

    # Filter statistics
    denom = max(n_obs_matched_f, 1)
    f_mtr_na = (merge_db["flag_matched_fisd"] &
                merge_db["flag_mtrty_missing"]).sum() / denom
    f_iao_na = (merge_db["flag_matched_fisd"] &
                merge_db["flag_iao_missing"]).sum() / denom
    fc_mat = (merge_db["flag_matched_fisd"] &
              merge_db["flag_after_maturity"]).sum() / denom
    n_obs_final = int(merge_db["flag_keep"].sum())

    # 6. Left-join with ratings
    merge_db["DATE"] = merge_db["execution_date"]
    merge_db = merge_db.merge(bond_rating_unique,
                              on=["cusip_id", "DATE"],
                              how="left", suffixes=("", "_rate"))
    merge_db["flag_matched_rating"] = merge_db["mean_rating_code"].notna()

    rate_vars = [c for c in ["mean_rating_code","mean_rating",
                              "mean_investmentgrade_code",
                              "mean_investment_grade","mean_ig_rating"]
                 if c in merge_db.columns]
    if rate_vars:
        merge_db = merge_db.sort_values(["cusip_id", "DATE"])
        for c in rate_vars:
            merge_db[c] = merge_db.groupby("cusip_id", dropna=False)[c]\
                .transform(lambda s: s.ffill().bfill())

    n_obs_final_rated = int(
        (merge_db["flag_keep"] & merge_db["flag_matched_rating"]).sum())

    # 7. Add double/multiple-counting and timing variables
    needed = {"reporting_party_type","contra_party_indicator",
              "buy_sell_indicator","settlement_date","ats_indicator"}
    if needed.issubset(merge_db.columns):
        merge_db = create_filter_variables(merge_db, holiday_list=None)
    else:
        missing = needed - set(merge_db.columns)
        print(f"  [warn] skipping create_filter_variables; missing: {missing}")

    # 8. Save ALL ROWS to BOTH parquet and feather
    merge_db = merge_db.rename(columns={"cusip_id": "cusip"})
    PATH_MERGE_PARQUET.mkdir(parents=True, exist_ok=True)
    PATH_MERGE_FEATHER.mkdir(parents=True, exist_ok=True)
    out_pq = PATH_MERGE_PARQUET / f"treasury-trade-data-fisd-{yyyymm}.parquet"
    out_ft = PATH_MERGE_FEATHER / f"treasury-trade-data-fisd-{yyyymm}.feather"
    merge_db.to_parquet(out_pq, index=False)
    merge_db.reset_index(drop=True).to_feather(out_ft)
    print(f"  wrote {out_pq.name} + {out_ft.name}  "
          f"({len(merge_db):,} rows kept, {n_obs_final:,} flag_keep, "
          f"{time.perf_counter()-t0:.1f}s)")

    return dict(period=yyyymm,
                n_obs=n_obs, n_bonds=n_bonds,
                n_obs_matched_f=n_obs_matched_f,
                n_bonds_matched_f=n_bonds_matched_f,
                f_mtr_na=f_mtr_na, f_iao_na=f_iao_na, fc_mat=fc_mat,
                n_obs_final=n_obs_final,
                n_obs_final_rated=n_obs_final_rated)


def _write_stats(stats: pd.DataFrame) -> None:
    """Write parquet/csv plus three xtable-style LaTeX tables."""
    stats = stats.copy()
    stats["pctg_filtered"] = (
        100.0 * (stats["n_obs"] - stats["n_obs_final_rated"]) / stats["n_obs"]
    ).apply(lambda x: signif(x, 4))

    for c in ("f_mtr_na", "f_iao_na", "fc_mat"):
        stats[c] = (100.0 * stats[c]).round(2)

    PATH_MERGE_PARQUET.mkdir(parents=True, exist_ok=True)
    stats.to_parquet(PATH_MERGE_PARQUET / "fisd_merge_filter_stats.parquet",
                     index=False)
    stats.to_csv(PATH_MERGE_PARQUET / "fisd_merge_filter_stats.csv", index=False)

    var_table1 = ["period","n_obs","n_bonds",
                  "n_obs_matched_f","n_bonds_matched_f",
                  "n_obs_final_rated","pctg_filtered"]
    var_table2a = ["period","f_mtr_na","f_iao_na"]
    var_table2b = ["period","fc_mat"]
    int_cols = {"n_obs","n_bonds","n_obs_matched_f",
                "n_bonds_matched_f","n_obs_final_rated"}

    to_xtable_latex(stats[var_table1],
                    PATH_MERGE_PARQUET / "filter_stats_1.tex", int_cols)
    to_xtable_latex(stats[var_table2a],
                    PATH_MERGE_PARQUET / "filter_stats_2a.tex", int_cols)
    to_xtable_latex(stats[var_table2b],
                    PATH_MERGE_PARQUET / "filter_stats_2b.tex", int_cols)


def run_fisd_merge() -> None:
    """Stage 4 wrapper: lazy-deletion merge of TRACE with FISD + extras."""
    print("\n=== STAGE 4: fisd_merge_filter (LAZY DELETION) ===")
    print("loading FISD bond fundamentals + ratings")
    bond_fundamentals = _read_fisd_table("bond_fundamentals", BOND_FUND_VAR)
    bond_fundamentals = (bond_fundamentals
                          .drop_duplicates(subset=BOND_FUND_VAR)
                          .reset_index(drop=True))
    bond_rating_unique = _read_fisd_table("bond_ratings_unique", BOND_RATING_VAR)
    bond_rating_unique["DATE"] = pd.to_datetime(bond_rating_unique["rating_dt"])
    bond_rating_unique = bond_rating_unique.drop_duplicates().reset_index(drop=True)

    files = sorted(PATH_MONTHLY_OUT.glob(
        "errorfilter-treasury-trace-data-clean-20*.parquet"), reverse=True)
    if not files:
        raise SystemExit(f"no input files in {PATH_MONTHLY_OUT}")

    rows = []
    t0 = time.perf_counter()
    for f in files:
        rows.append(_merge_one_file(f, bond_fundamentals, bond_rating_unique))

    _write_stats(pd.DataFrame(rows))
    print(f"stage 4 done in {time.perf_counter() - t0:.1f}s")
# =============================================================================
# CLI driver
# =============================================================================
STAGES = {
    "merge_daily":    run_merge_daily,
    "process_fisd":   run_process_fisd,
    "error_filter":   run_error_filter,
    "fisd_merge":     run_fisd_merge,
}


def run_all() -> None:
    for name, func in STAGES.items():
        func()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=list(STAGES.keys()) + ["all"],
                        help="which stage to run")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    if args.stage == "all":
        run_all()
    else:
        STAGES[args.stage]()
    print(f"\nALL REQUESTED WORK done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
