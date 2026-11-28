# Steering the approach on a stronger frozen RGB policy

On 640 fresh Isaac scenes, calibrated noise steering stacked **2,799 times in 3,200 attempts (87.47%)**. The previous actor stacked 2,502 times in 3,200 attempts (78.19%). The frozen policy with zero input noise stacked 447 and 441 times in two passes over the same 640 scenes (69.38% pooled). The new actor rescued 535 failures of the previous actor and lost 238 of its stacks, a net gain of 297.

| Actor training seed | Previous actor | Calibrated actor | Gain over previous | Gain over mean zero |
| ---: | ---: | ---: | ---: | ---: |
| 101 | 501/640 | 563/640 | +9.69 pp | +18.59 pp |
| 211 | 497/640 | 559/640 | +9.69 pp | +17.97 pp |
| 307 | 508/640 | 553/640 | +7.03 pp | +17.03 pp |
| 401 | 492/640 | 563/640 | +11.09 pp | +18.59 pp |
| 503 | 504/640 | 561/640 | +8.91 pp | +18.28 pp |

## Where the previous actor lost stacks

In an earlier evaluation, the actor first opened off-center on 329 failed attempts where at least one zero-noise pass stacked. Matching each attempt to each successful control gave 500 comparisons across 219 scenes. Nine ticks before the first opening, the median excess lateral error was 1.7 mm. It grew to 4.9 mm six ticks before opening and 8.2 mm at opening. This diagnosis used the earlier failures. The confirmation used fresh scenes and included every attempt.

![Median excess lateral gap before release and paired confirmation scores for five actor seeds](../../paper/figures/approach-confirmation.png)

## What the actor learned

Every controller used the same frozen flow-matching policy, including its demonstration-trained placement component. It processed table and wrist RGB and its own command history. The actor could change only the input noise for the next three-command chunk. The frozen flow produced all arm and gripper commands.

Two additional camera views supplied offline geometry labels on 1,024 uninterrupted trajectories from 512 scenes. We initialized a recurrent forecast from the visual RSSM posterior and predicted relative cube position and nominal future chunks for 18 ticks. Twelve lighting groups were used for fitting, two for checkpoint selection and two for testing against camera measurements. On 3,781 overlapping held-out windows, one model had 18-tick mean absolute errors of 5.46, 4.00 and 3.05 mm in x, y and height. Persisting its starting estimate gave 17.25, 17.11 and 21.24 mm.

Each imagined branch began with one of 91 noise choices. The model then forecast five more chunks under nominal continuation. It scored lateral alignment, height and motion at first opening, and stability afterward. For each noise choice, two calibrated models predicted its advantage over zero noise. The training target was `8 × (mean advantage − 0.32 × sample standard deviation)`. A value network for each actor seed learned from these imagined targets. At inference the actor gave the calibrated values more weight as the estimated lateral error grew. The original pickup and post-release controllers stayed in place.

The two deployment cameras and command history supplied the observations. Simulator measurements scored completed trials and supported diagnosis and candidate selection on development scenes. The controller and selection rule were fixed before the confirmation. [Noise menu, imagined objective and approach selection](steering.py)

## Paired comparison

The primary bank contains 40 lighting groups with 16 scenes each. Every seed of each actor ran on every scene. Two executions of the zero-noise policy capture divergence in contact physics. All **7,680** scheduled rollouts entered the analysis. A stack required the last eight ticks to satisfy all of the following: an open command and measured jaw opening above 35 mm, lateral separation below 12 mm, height error below 8 mm relative to a 46.8 mm stack, lower cube height between 14 and 32 mm, and both cube speeds below 25 mm/s.

The calibrated actor gained **18.09 percentage points over zero noise** (95% interval +14.52 to +21.61) and **9.28 points over the previous actor** (+6.22 to +12.28). The interval for its success rate was 85.25% to 89.59%. Its observed total fell 17 stacks short of the 88% target.

We paired scores within scene and averaged the two zero-noise passes within each scene. For each contrast, we independently resampled five actor seeds and 40 lighting groups, retaining their crossed design, for 40,000 bootstrap replicates. A one-sided sign-flip test on the 40 paired group differences gave *p* = 1/200,001 for each contrast (200,000 draws). Both passed the prespecified threshold of 0.025, with positive lower bounds and gains at all five seeds.

Off-center first openings fell from 449/3,081 measured openings to 141/3,107. Of the 3,200 scheduled attempts per actor, 259 previous-actor trials and 105 calibrated-actor trials both opened off-center and failed. Among attempts nudged before opening, the median first nudge moved from three to 36 ticks before opening. In a replay at identical camera histories, just 190 of 50,530 changed noise choices flipped a gripper command's sign.

## How much did timing matter?

On 192 additional scenes, widening the previous actor’s eligibility gate while holding its learned values and five-choice budget fixed raised success from 723/960 to 782/960 (+6.15 points, paired 95% interval +0.31 to +11.46). The median lead among nudged approaches rose from three to 15 ticks. Widening the gate also increased the number of approaches that received steering.

Starting the calibrated actor earlier still gave 489/576 stacks versus its original 516/576 on a separate three-seed development bank. On another 256 development scenes, a dream-trained actor that held through a distant opening stacked 675/768 times, compared with 677/768 for calibrated steering and 671/768 for a matched hold rule. Neither variant advanced to a new confirmation.

## Recompute the published comparison

From the repository root, with Python and NumPy installed, run

```sh
python results/rgb-approach-steering/verify.py
```

Each row in [the counts file](primary-block-counts.csv) contains 16 matched scenes. Columns give successes per controller and seed. These counts are sufficient for the reported group-level sign-flip tests and crossed intervals. The paired rescue/loss counts and timing diagnostics above were measured on individual trajectories. We independently rescored all 7,680 physical endpoints and replayed all 6,144,000 scalar commands. The public analysis reproduces the primary table and inference. An end-to-end rerun also requires the stronger policy, calibration data and fitted world models held with the experiment archives.

[Earlier RGB release experiment and its from-scratch runner](../../docs/rgb-stacking.md)
