# Data of the revised manuscript

The files in `data/` contain the values of the 38 vehicle experiments of the revised manuscript that are needed for Tables 3–6, Figures 7 and 8, and the numbers in Section 4. They were derived from the raw UWB logs and the camera videos, which are available from the corresponding author on request.

Run

```
pip install numpy pandas
python reproduce.py
```

to recompute the values of the manuscript from `data/`. Each printed line shows the calculated value next to the value in the manuscript.

## Terms

The terms follow the manuscript. Each vehicle experiment has a number from 1 to 38 in the order of recording. The methods are the fixed SS-TWR method, the fixed DS-TWR method, the fixed high-accuracy DS-TWR method, and the proposed method. The paths are straight, curved, and sharply curved. Along the straight and curved paths, each round contains one vehicle experiment with each method. Errors are given in cm, headings in degrees, alignment distances in m, and update rates in Hz.

## Files

| File | Content | Manuscript |
|---|---|---|
| experiments.csv | path, method, round, final ranging mode, alignment distance and interruption at each switch of the proposed method | Sections 4.1.1 and 4.2 |
| approach_ranges.csv | update rate and lateral and longitudinal RMSE of the tag midpoint within 4.0 to 10.5 m and 0.5 to 4.0 m | Table 3, Figure 7, Sections 4.3 and 4.5 |
| whole_approach.csv | duration, valid position estimation results, frames, lost frames, and lateral RMSE (10 Hz) over the whole approach | Table 4 |
| final_stopping_position.csv | position error, heading error, and coil alignment error with its lateral and longitudinal components | Table 5, Section 4.4 |
| final_stopping_position_conditions.csv | errors of the 16 vehicle experiments that ended in high-accuracy DS-TWR under the conditions of Table 6 | Table 6, Section 4.4 |
| threshold_comparison.csv | lateral RMSE and share of SS-TWR for thresholds from 0.5 to 10.0 m, combined from the fixed SS-TWR and fixed DS-TWR methods | Section 4.5 |
| confirmation_frames.csv | additional switches when the switching conditions are applied to the alignment distances of the fixed methods | Section 4.5 |
| vehicle_speed.csv | vehicle speed at 4.0 m and 0.5 m and 95th-percentile speed within 4.0 to 10.5 m | Sections 4.5 and 4.6 |
| frame_time_fixed_methods.csv | frame time and additional time per frame from the device timestamps | Section 4.3 |
| validity_check.csv | share of the position estimation results accepted by the validity check during the approach | Section 4.2 |
| link_A1_T2_curved_path.csv | excess ranging error of the A1–T2 link while the heading was 30–45° | Section 4.3 |
| delay.csv, computation_time.csv | delay from the acquisition of a frame to the position estimation, interval between data batches, computation time | Sections 4.1.2 and 4.6 |
| tablet_clock_check.csv | difference between the aligned camera time and the time of the tablet clock | Section 4.1.2 |
| camera_registration.csv | median error of the conversion of the camera coordinates at the final stopping position | Section 4.1.2 |
| time_shift_median_lateral_rmse_cm.csv | median lateral RMSE when the camera time is shifted by −200 to 200 ms | Section 4.1.3 |
| sequential_measurement_bias.csv | calculated heading bias, lateral bias, and travel between position estimation results | Figure 8, Section 4.6 |

Figure 6 is drawn from the raw logs.

