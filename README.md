# treasury-trace-cleaning

A reference Python pipeline for cleaning FINRA's publicly disseminated
**Treasury TRACE** data — secondary-market transaction reports for
on-the-run nominal coupon U.S. Treasury notes and bonds.

The pipeline accompanies the technical note

> Chen, Kargar, Liu, and Weill (2026), *Cleaning Treasury TRACE Data*.

The note explains the data, the three-step error filter (cancellations,
corrections, reversals) following Dick-Nielsen
([2009](https://ssrn.com/abstract=1411152),
[2014](https://ssrn.com/abstract=2337908)), and the rule for handling the
ATS-driven double- and multiple-counting of trades that is unique to
Treasury TRACE.

## What the pipeline does

The script runs in four stages, each exposed as a standalone wrapper
function and as a CLI subcommand:

| Stage | Wrapper                | What it does                                                              |
| ----- | ---------------------- | ------------------------------------------------------------------------- |
| 1     | `run_merge_daily`      | Unzip raw daily TRACE archives and build quarterly Feather files          |
| 2     | `run_process_fisd`     | Process Mergent FISD ratings, issues, issuers, and amounts outstanding    |
| 3     | `run_error_filter`     | Apply the three-step error filter (cancellations / corrections / reversals) |
| 4     | `run_fisd_merge`       | Merge TRACE with FISD using *lazy deletion*; add `flag_*` columns         |

Stage 4 follows a **lazy-deletion** convention: no rows are dropped.
Filters are expressed as boolean `flag_*` columns plus a master
`flag_keep`, so users can recombine the filters as needed for their
analysis. Outputs are written in both Parquet and Feather.

## Installation

```bash
git clone https://github.com/mahyarkargar/treasury-trace-cleaning.git
cd treasury-trace-cleaning
pip install -r requirements.txt
```

Tested with Python 3.10+.

## Usage

Edit the path constants at the top of `treasury_trace_pipeline.py` to
match your machine, then run any subset of the four stages:

```bash
python treasury_trace_pipeline.py merge_daily
python treasury_trace_pipeline.py process_fisd
python treasury_trace_pipeline.py error_filter
python treasury_trace_pipeline.py fisd_merge
python treasury_trace_pipeline.py all
```

Or import the wrappers directly:

```python
from treasury_trace_pipeline import (
    run_merge_daily,
    run_process_fisd,
    run_error_filter,
    run_fisd_merge,
    create_filter_variables,
)
```

## Data sources

- **Treasury TRACE.** Available via FINRA's
  [historic data products](https://www.finra.org/filing-reporting/trace/historic-file-layout-treasury).
- **Mergent FISD.** Available via WRDS (subscription required).

## Reference

If you use this code, please cite:

```bibtex
@techreport{ChenKargarLiuWeill2026,
  author      = {Chen, Lian and Kargar, Mahyar and Liu, Shuo and Weill, Pierre-Olivier},
  title       = {Cleaning Treasury {TRACE} Data},
  institution = {UCLA, University of Illinois Urbana-Champaign, and Tsinghua University},
  year        = {2026},
  type        = {Technical note},
}
```

## License

Released under the [MIT License](LICENSE).
