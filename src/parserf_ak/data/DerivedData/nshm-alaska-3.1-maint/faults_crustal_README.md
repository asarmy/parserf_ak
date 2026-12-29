# Fault system parent names

The system's `sections.geojson` names are arm names shared by several parent ids. The unique names
in `parent_id.csv` come from NSHM's `active-crust/fault/README.md` in the nshm-alaska model. These
mappings are hard-coded in the `create_parent_ids.py` script.

In `parent_id.csv`, the name in data is `parent_name` and the README name is `parent_name2`.
For single faults the two are the same.

| parent-id | name in data (parent_name)          | NSHM README name (parent_name2) |
| --------- | ----------------------------------- | ------------------------------- |
| 4001      | Denali West                         | Denali (Boss Creek)             |
| 4002      | Denali West                         | Denali (west)                   |
| 4003      | Denali West                         | Denali (center, west)           |
| 4004      | Denali West                         | Denali (center, middle)         |
| 4005      | Denali West                         | Denali (center, east)           |
| 4006      | Denali East                         | Denali (east, north)            |
| 4007      | Denali East                         | Denali (east, middle)           |
| 4008      | Denali East                         | Denali (east, south)            |
| 4020      | Totschunda - Connector              | Totschunda                      |
| 4022      | Totschunda - Connector              | Connector (inferred)            |
| 4039      | Fairweather North                   | Fairweather (north)             |
| 4040      | Fairweather South - Queen Charlotte | Fairweather (south)             |
| 4041      | Fairweather South - Queen Charlotte | Queen Charlotte (north)         |
| 4042      | Fairweather South - Queen Charlotte | Queen Charlotte (center)        |
| 4043      | Fairweather South - Queen Charlotte | Queen Charlotte (south)         |

Note that this is different from the CONUS model; if `Denali West` was in the CONUS model, it would
only have one parent_id, e.g. 4001.
