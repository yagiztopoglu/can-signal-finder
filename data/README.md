# Data sources

- `rav4_60s.npz`: one 60-second segment from [comma2k19](https://github.com/commaai/comma2k19) (MIT, comma.ai), a 2017 Toyota RAV4.
  Made with `scripts/prepare_sample.py`. Location and the three VIN messages are removed. Only bus 0 is kept.
- `reference/`: open signal definitions from [opendbc](https://github.com/commaai/opendbc) (MIT, comma.ai), commit `dfc2b59`.
  `toyota_rav4_2017.dbc` joins two of its Toyota files, `toyota_2017_full.dbc` is `toyota_2017_ref_pt.dbc`.
  They are used only to check the results.
