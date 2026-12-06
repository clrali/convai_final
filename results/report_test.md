# Results (test)


## Rule: chlorine

| method | C1 succ | C2 succ | C3 succ | C4 succ | C4 post-change | C3 over-app | turn acc (C1/C2/C3/C4) | invalid |
|---|---|---|---|---|---|---|---|---|
| oracle | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 | 100.0/100.0/100.0/100.0 | 0.0 |
| prompting | 0.0 | 0.2 | 9.0 | 14.0 | 25.4 | 18.1 | 26.5/25.0/44.9/49.4 | 5.3 |
| unedited | 0.0 | 0.2 | 8.5 | 13.4 | 25.8 | 18.6 | 27.7/21.4/44.0/49.7 | 4.2 |
| wsp | 0.0 | 0.0 | 9.2 | 12.5 | 26.2 | 22.7 | 29.2/25.0/45.2/50.7 | 1.8 |
| wsp_b0.001_a0 | 0.0 | 0.0 | 9.2 | 12.4 | 26.1 | 22.7 | 29.2/25.0/45.2/50.7 | 1.8 |
| wsp_b0.001_a1 | 1.1 | 0.4 | 7.1 | 12.8 | 24.4 | 24.4 | 28.5/22.1/41.8/48.9 | 2.5 |
| wsp_b0.0001_a0 | 0.0 | 0.1 | 9.4 | 13.8 | 27.9 | 19.3 | 28.9/23.1/46.0/51.3 | 2.7 |
| wsp_b0.0001_a1 | 0.0 | 0.1 | 9.6 | 14.2 | 28.0 | 18.6 | 28.1/22.6/45.4/51.4 | 3.9 |
| random_edit | 0.0 | 0.2 | 8.8 | 13.2 | 26.1 | 18.8 | 28.2/21.5/43.9/49.8 | 4.2 |
| sft_lora | 84.8 | 83.9 | 86.2 | 77.2 | 79.9 | 1.5 | 94.5/94.2/95.2/91.1 | 0.1 |
| rome | 0.1 | 0.2 | 8.8 | 12.9 | 25.1 | 18.2 | 27.2/21.7/45.0/49.3 | 4.5 |

## Rule: mass

| method | C1 succ | C2 succ | C3 succ | C4 succ | C4 post-change | C3 over-app | turn acc (C1/C2/C3/C4) | invalid |
|---|---|---|---|---|---|---|---|---|
| oracle | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 | 100.0/100.0/100.0/100.0 | 0.0 |
| prompting | 0.0 | 0.0 | 8.2 | 8.1 | 19.8 | 23.2 | 28.2/28.8/43.8/42.9 | 2.6 |
| unedited | 0.0 | 0.0 | 8.1 | 8.9 | 22.1 | 23.2 | 27.7/27.5/44.0/43.8 | 1.8 |
| wsp | 0.0 | 0.0 | 7.5 | 9.1 | 19.2 | 25.8 | 28.5/28.8/41.5/44.4 | 0.5 |
| wsp_b0.001_a0 | 0.0 | 0.0 | 7.5 | 9.1 | 19.2 | 25.8 | 28.5/28.8/41.5/44.4 | 0.5 |
| wsp_b0.001_a1 | 0.0 | 0.0 | 8.2 | 8.2 | 21.8 | 22.5 | 27.7/27.7/44.1/43.0 | 2.0 |
| wsp_b0.0001_a0 | 0.0 | 0.0 | 10.0 | 7.5 | 19.5 | 23.1 | 28.9/28.4/45.2/42.6 | 3.0 |
| wsp_b0.0001_a1 | 0.0 | 0.0 | 7.9 | 8.4 | 19.8 | 23.4 | 28.1/29.0/42.7/41.9 | 2.2 |
| random_edit | 0.0 | 0.0 | 7.8 | 7.6 | 20.8 | 23.4 | 28.2/27.5/43.8/42.8 | 1.8 |
| sft_lora | 3.0 | 2.9 | 56.6 | 22.1 | 88.5 | 18.9 | 41.9/41.5/81.9/71.0 | 0.0 |
| rome | 0.0 | 0.0 | 8.2 | 8.0 | 21.1 | 23.3 | 27.5/27.7/43.8/43.4 | 1.6 |

## WSP development selection

- chlorine primary — wsp_chlorine_b0.001_a0
  - wsp_chlorine_b0.0001_a0 — dev dialogue success 5.2%
  - wsp_chlorine_b0.0001_a1 — dev dialogue success 4.6%
  - wsp_chlorine_b0.001_a0 — dev dialogue success 4.8%
  - wsp_chlorine_b0.001_a1 — dev dialogue success 4.2%
- mass primary — wsp_mass_b0.001_a0
  - wsp_mass_b0.0001_a0 — dev dialogue success 2.5%
  - wsp_mass_b0.0001_a1 — dev dialogue success 2.3%
  - wsp_mass_b0.001_a0 — dev dialogue success 3.8%
  - wsp_mass_b0.001_a1 — dev dialogue success 3.3%

## Hypotheses (paired scenario bootstrap, 95% CI, percentage points)

| rule | hyp | claim | diff | 95% CI | decision |
|---|---|---|---|---|---|
| chlorine | H1a | wsp - unedited (C2 success) > 0 | -0.2 | [-0.6, +0.0] | inconclusive |
| chlorine | H1b | wsp - prompting (C2 success) > -10 | -0.2 | [-0.6, +0.0] | supported |
| chlorine | H2a | wsp - unedited (C3 success) > -5 | +0.8 | [-0.5, +2.1] | supported |
| chlorine | H2b | sft_lora - wsp (C3 over-application) > 0 | -21.2 | [-23.1, -19.4] | not supported |
| mass | H1a | wsp - unedited (C2 success) > 0 | +0.0 | [+0.0, +0.0] | inconclusive |
| mass | H1b | wsp - prompting (C2 success) > -10 | +0.0 | [+0.0, +0.0] | supported |
| mass | H2a | wsp - unedited (C3 success) > -5 | -0.6 | [-2.9, +1.6] | supported |
| mass | H2b | sft_lora - wsp (C3 over-application) > 0 | -6.8 | [-9.4, -4.1] | not supported |

## RQ (C4): post-change success, diff vs. prompting

- chlorine / oracle: +74.6 [+71.6, +77.6]
- chlorine / unedited: +0.4 [-1.6, +2.4]
- chlorine / wsp: +0.9 [-1.4, +3.0]
- chlorine / wsp_b0.001_a0: +0.8 [-1.4, +2.9]
- chlorine / wsp_b0.001_a1: -1.0 [-2.8, +0.9]
- chlorine / wsp_b0.0001_a0: +2.5 [+0.1, +4.9]
- chlorine / wsp_b0.0001_a1: +2.6 [-0.1, +5.5]
- chlorine / random_edit: +0.8 [-1.2, +2.9]
- chlorine / sft_lora: +54.5 [+50.5, +58.4]
- chlorine / rome: -0.2 [-2.4, +1.9]
- mass / oracle: +80.2 [+77.5, +83.0]
- mass / unedited: +2.4 [-0.1, +5.0]
- mass / wsp: -0.5 [-2.8, +1.9]
- mass / wsp_b0.001_a0: -0.5 [-2.8, +1.9]
- mass / wsp_b0.001_a1: +2.0 [-0.5, +4.6]
- mass / wsp_b0.0001_a0: -0.2 [-2.5, +2.0]
- mass / wsp_b0.0001_a1: +0.0 [-2.0, +2.1]
- mass / random_edit: +1.0 [-1.5, +3.6]
- mass / sft_lora: +68.8 [+65.1, +72.2]
- mass / rome: +1.4 [-1.2, +4.1]

## Side effects

- unedited: IF accuracy 88.5%
- wsp/chlorine: IF accuracy 88.5%; weights restored exactly: True
- random_edit/chlorine: IF accuracy 91.5%; weights restored exactly: True
- rome/chlorine: IF accuracy 91.0%; weights restored exactly: True
- sft_lora/chlorine: IF accuracy 91.0%
- wsp/mass: IF accuracy 89.5%; weights restored exactly: True
- random_edit/mass: IF accuracy 90.0%; weights restored exactly: True
- rome/mass: IF accuracy 90.0%; weights restored exactly: True
- sft_lora/mass: IF accuracy 92.0%
