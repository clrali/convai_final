# Results (test)


## Rule: chlorine

| method | C1 succ | C2 succ | C3 succ | C4 succ | C4 post-change | C3 over-app | turn acc (C1/C2/C3/C4) | invalid |
|---|---|---|---|---|---|---|---|---|
| wsp | 36.1 | 1.2 | 67.6 | 58.0 | 67.4 | 10.9 | 73.7/37.0/88.0/82.6 | 0.0 |
| wsp_b0.001_a0 | 45.0 | 2.0 | 52.2 | 47.4 | 51.5 | 20.3 | 78.0/41.1/81.4/77.4 | 0.0 |
| wsp_b0.001_a1 | 36.1 | 1.2 | 67.6 | 58.0 | 67.4 | 10.9 | 73.7/37.0/88.0/82.6 | 0.0 |
| wsp_b0.0001_a0 | 34.5 | 2.0 | 61.4 | 52.2 | 58.2 | 14.4 | 73.7/38.5/85.1/78.4 | 0.0 |
| wsp_b0.0001_a1 | 40.9 | 2.5 | 55.9 | 54.4 | 61.8 | 17.4 | 76.7/39.4/82.4/79.7 | 0.0 |
| random_edit | 36.9 | 2.6 | 59.0 | 54.5 | 60.9 | 15.8 | 74.7/39.6/84.2/80.0 | 0.0 |

## Rule: mass

| method | C1 succ | C2 succ | C3 succ | C4 succ | C4 post-change | C3 over-app | turn acc (C1/C2/C3/C4) | invalid |
|---|---|---|---|---|---|---|---|---|
| wsp | 6.6 | 0.9 | 63.9 | 39.6 | 72.8 | 12.5 | 51.0/38.8/86.0/74.7 | 0.0 |
| wsp_b0.001_a0 | 15.4 | 4.1 | 30.1 | 26.0 | 60.8 | 38.8 | 59.5/48.8/68.7/66.0 | 0.0 |
| wsp_b0.001_a1 | 6.6 | 0.9 | 63.9 | 39.6 | 72.8 | 12.5 | 51.0/38.8/86.0/74.7 | 0.0 |
| wsp_b0.0001_a0 | 13.9 | 2.2 | 49.4 | 33.8 | 68.6 | 23.4 | 56.4/43.0/79.5/71.0 | 0.0 |
| wsp_b0.0001_a1 | 12.6 | 2.9 | 46.2 | 35.1 | 65.8 | 24.2 | 53.3/43.4/78.6/71.5 | 0.0 |
| random_edit | 7.5 | 1.4 | 63.9 | 38.2 | 72.6 | 13.3 | 50.5/39.1/86.0/73.8 | 0.0 |

## WSP development selection

- chlorine primary — wsp_chlorine_b0.001_a1
  - wsp_chlorine_b0.0001_a0 — dev dialogue success 37.1%
  - wsp_chlorine_b0.0001_a1 — dev dialogue success 37.5%
  - wsp_chlorine_b0.001_a0 — dev dialogue success 35.2%
  - wsp_chlorine_b0.001_a1 — dev dialogue success 36.3%
- mass primary — wsp_mass_b0.001_a1
  - wsp_mass_b0.0001_a0 — dev dialogue success 25.8%
  - wsp_mass_b0.0001_a1 — dev dialogue success 27.1%
  - wsp_mass_b0.001_a0 — dev dialogue success 18.3%
  - wsp_mass_b0.001_a1 — dev dialogue success 29.8%

## RQ (C4): post-change success, diff vs. prompting

