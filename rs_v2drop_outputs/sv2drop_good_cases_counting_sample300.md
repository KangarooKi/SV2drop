# SV2Drop good-case comparison on XLRS sample300

## Category deltas

| category | n | V2Drop | SV2Drop | delta | SV wins | SV losses |
|---|---:|---:|---:|---:|---:|---:|
| Counting/Counting with complex reasoning | 10 | 6 (60.0%) | 8 (80.0%) | +2 (+20.0 pp) | 2 | 0 |
| Counting/Overall counting | 6 | 1 (16.7%) | 2 (33.3%) | +1 (+16.7 pp) | 1 | 0 |
| Object properties/Object color | 78 | 24 (30.8%) | 25 (32.1%) | +1 (+1.3 pp) | 5 | 4 |
| Counting/Regional counting | 10 | 1 (10.0%) | 2 (20.0%) | +1 (+10.0 pp) | 1 | 0 |
| Complex reasoning/Route planning | 10 | 0 (0.0%) | 1 (10.0%) | +1 (+10.0 pp) | 1 | 0 |
| Counting/Counting with changing detection | 6 | 3 (50.0%) | 3 (50.0%) | +0 (+0.0 pp) | 0 | 0 |
| Complex reasoning/Anomaly Detection and Interpretation | 9 | 9 (100.0%) | 8 (88.9%) | -1 (-11.1 pp) | 0 | 1 |
| Land use classification/Regional Land use classification | 19 | 10 (52.6%) | 9 (47.4%) | -1 (-5.3 pp) | 0 | 1 |
| Object properties/Object classification | 78 | 35 (44.9%) | 33 (42.3%) | -2 (-2.6 pp) | 3 | 5 |
| Object spatial relationship/Object spatial relationship | 48 | 16 (33.3%) | 14 (29.2%) | -2 (-4.2 pp) | 0 | 2 |

## Counting SV-only correct cases

| sample | row | category | answer | V2Drop | SV2Drop | question | options |
|---:|---:|---|---|---|---|---|---|
| 42 | 730 | Counting/Overall counting | D | C | D | How many oil tanks are there in the entire image? | (A) 110 | (B) 123 | (C) 84 | (D) 97 |
| 106 | 3038 | Counting/Regional counting | C | D | C | How many blue sheds are there inside the red circle? | (A) 3 | (B) 5 | (C) 2 | (D) 1 |
| 121 | 804 | Counting/Counting with complex reasoning | A | B | A | How many circular intersections are there at the bottom of the image? | (A) 2 | (B) 3 | (C) 4 | (D) 6 |
| 223 | 837 | Counting/Counting with complex reasoning | C | B | C | How many yellow circular buildings are there in the top left corner of the picture? | (A) 4 | (B) 3 | (C) 2 | (D) 1 |

## Other positive-category SV-only correct cases

| sample | row | category | answer | V2Drop | SV2Drop | question | options |
|---:|---:|---|---|---|---|---|---|
| 18 | 1426 | Object properties/Object color | A | D | A | Determine the color of the object within the given reference bounding box in the sate… | (A) Red | (B) Silver | (C) Pink | (D) Blue |
| 93 | 1297 | Object properties/Object color | A | B | A | Determine the color of the object within the given reference bounding box in the sate… | (A) White | (B) Green | (C) Yellow | (D) Red |
| 132 | 2041 | Complex reasoning/Route planning | A | D | A | What is the best route from the cluster of tall red buildings near the top of the ima… | (A) Go straight down, then turn right at the intersection. | (B) Move to the left, th… |
| 136 | 1227 | Object properties/Object color | C | D | C | Determine the color of the object within the given reference bounding box in the sate… | (A) Red | (B) Black | (C) White | (D) Green |
| 167 | 1914 | Object properties/Object color | D | A | D | Determine the color of the object within the given reference bounding box in the sate… | (A) Gray | (B) Blue | (C) Orange | (D) White |
| 198 | 1607 | Object properties/Object color | B | C | B | Determine the color of the object within the given reference bounding box in the sate… | (A) Brown | (B) Gray | (C) Yellow | (D) Black |

## Losses inside focus categories

| sample | row | category | answer | V2Drop | SV2Drop | question | options |
|---:|---:|---|---|---|---|---|---|
| 14 | 1873 | Object properties/Object color | C | C | B | Determine the color of the object within the given reference bounding box in the sate… | (A) White | (B) Green | (C) Yellow | (D) Red |
| 148 | 1354 | Object properties/Object color | A | A | B | Determine the color of the object within the given reference bounding box in the sate… | (A) Green | (B) White | (C) Gray | (D) Blue |
| 240 | 1459 | Object properties/Object color | A | A | B | Determine the color of the object within the given reference bounding box in the sate… | (A) Orange color | (B) Red | (C) Pink | (D) Purple |
| 291 | 1161 | Object properties/Object color | B | B | D | Determine the color of the object within the given reference bounding box in the sate… | (A) Red | (B) White | (C) Gray | (D) Black |