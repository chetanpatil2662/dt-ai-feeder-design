# Data

The case data come from the detailed engineering of a real industrial project and are
**commercially confidential**. They are not published, so **this repository contains no data**.

The code expects three anonymised CSV files in this folder:

| File | Rows | Content |
|---|---|---|
| `plant_x_feeders.csv` | 197 | One row per cable feeder (`C-001` … `C-197`): 128 three-phase 415 V AC feeders (studied) and 69 feeders on 110 V UPS/DC circuits (excluded) |
| `plant_x_loads.csv` | 128 | One row per load of the electrical load list |
| `vendor_a_cable_library.csv` | 87 | Cable catalogue: size, cores, conductor, ampacity in ground and air, R, X, outer diameter, `data_issue` |

The complete column-by-column dictionary is given in Appendix A of the thesis.
`dt/data.py` loads the files; `load_feeders()` keeps only the 415 V AC feeders.

## Cable library

The library values equal the published catalogue of the cable manufacturer
(650/1100 V XLPE cables, 2025). Copied ampacities of the 3-core 25 mm² Cu type and of the
4-core Al types were corrected from that catalogue; the original values are kept in
`data_issue`. Errors in the 2-core types serve only the excluded 110 V system and were left
as received.

## Without the data

The unit test of the voltage-drop formula runs without the data; all other tests are skipped.
To use the framework for another plant, provide CSV files with the same columns.
