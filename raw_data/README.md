# `raw_data/` — put the course CSVs here

The 17 raw input files are **not included in this repository**. They are the
one-minute trade / bid / ask bar exports (Bloomberg) distributed with the
IEOR 4525 course, and the data licence does not allow redistributing them, so
neither the files nor anything derived from them at the row level (cleaned
panels, feature matrices) is published here or in the GitHub releases.

To reproduce our work, copy the course files into this folder under these exact
names (the `.gitignore` keeps them out of Git):

| File | Bytes | SHA-256 |
|---|---:|---|
| `ABR.csv`  | 10,154,415 | `b133711e42c577882d0a9d0862f359e29825a3374e127de54036270707be8b85` |
| `AMZN.csv` | 14,611,739 | `175dd9af72480b5875861fe0d3909b707628018c0a43ed98191ec7c981b6f928` |
| `ASML.csv` | 16,933,253 | `2aaaa9c021e2a4b03ff10c813b3be5ac101d8824018846bb51df07501bd82d41` |
| `BA.csv`   | 16,653,274 | `d052fc4b808bbd81757e0e6052f4d8e2c47211bce384df917cb85779406d8c50` |
| `COIN.csv` |  9,898,711 | `26c192bdd06743697a0569c48f9001fa478a50f1250764b6c5f5d029fe829119` |
| `GS.csv`   | 13,170,137 | `baabc207a1ea231bcef60aee6038370ac97cce0bce1e6e633dc9989af0a51557` |
| `NET.csv`  | 11,494,304 | `7ad177499e7ff21e0c3a192a4110bc369e504f1213cc09c8121886b49f2bd8ea` |
| `NFLX.csv` | 12,900,891 | `52adb1008e7d1b3722f60dafee7a7d8e6a2300bb77c61b9bc3ed3591187c5403` |
| `NIO.csv`  | 19,280,069 | `3fdd71ce908d8f94ae353218fc3335524b8e96bbe06b25a7168a3736af5f81c0` |
| `NKE.csv`  | 12,381,497 | `c3cdad442b7747b4c21e7d5dff74c8a0cb755703207dbf9ef3d1b6e1301ebd67` |
| `NVDA.csv` | 16,169,374 | `ff57c28cadb91ed750297d0f730c0f6e1dd69e9117375cf689c9755f5faf3b4d` |
| `TGP.csv`  |  4,909,832 | `92a4125f36ed2b62fb677929f70a1c11f7c05afc9fe9eb7dd8278fa1cefc922f` |
| `TSLA.csv` | 17,490,680 | `522c08b5068debc28280b14bdc3c7500a351c5060dcc99b40d95ed2576009a83` |
| `UAL.csv`  | 14,608,441 | `d79d35d71914f46edee91a3fa6371567ae9578544f9c0ce3389af21b6713f230` |
| `UBS.csv`  | 15,422,037 | `643646393a2a2111413f55d53f546690c7d796dbc720ca9d192e1c4c5027b253` |
| `USX.csv`  |  6,160,475 | `6277607bddf4481a88a1a514696359e662f6e1e49572be7645e0fcee6a7e26ef` |
| `ZNGA.csv` | 12,380,634 | `3ee95da025615c5666ccfd6ef092040110cd504639e4a63d9e6d3600e082ba90` |

Check them with `sha256sum raw_data/*.csv` (macOS: `shasum -a 256 raw_data/*.csv`);
`scripts/rebuild_data.py` also checks them and warns on any difference.

## Format

Each file holds three side-by-side blocks — **Trade**, **Bid**, **Ask** — each with
its own `Dates` column (`m/d/yy H:MM`, US/Eastern) and `Open, Close, High, Low,
Value, Volume, Number Ticks`. The blocks are *not* row-aligned (the quote blocks
include extended hours), so the cleaning step parses each block separately and
merges on timestamp (`intraday_vol/data/cleaning.py`, report §2). Coverage is
January–August 2021 with staggered start/end dates per asset (COIN starts at its
14 April 2021 listing).

## Next step

```sh
python scripts/rebuild_data.py    # cleaned panels + dataset-v3 + dataset-v4 into ~/.cache/intraday_vol
python scripts/verify_data.py     # confirm they match what our models used
```

See [`docs/REPRODUCING.md`](../docs/REPRODUCING.md) for the full replication guide.
