"""Recompute the values reported in the revised manuscript from the files in data/.

Run: python reproduce.py
Each line prints the value calculated from data/ next to the value in the manuscript; the script stops at the first difference.
Requires Python 3.8 or later, NumPy, and pandas."""
import math
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent / 'data'
T95 = {4: 2.776}  # two-sided 95% t value for 5 rounds (4 degrees of freedom)


def r(name):
    return pd.read_csv(D / name)


def pm(v):
    v = pd.Series(v).dropna()
    return '%.1f ± %.1f' % (v.mean(), v.std(ddof=1))


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    h = T95[len(d) - 1] * d.std(ddof=1) / math.sqrt(len(d))
    return '%.1f (95%% CI %.1f to %.1f)' % (d.mean(), d.mean() - h, d.mean() + h)


def check(label, calculated, manuscript):
    print('%-62s %-28s manuscript: %s' % (label, calculated, manuscript))
    assert calculated == manuscript, label


METHODS = ['fixed SS-TWR method', 'fixed DS-TWR method', 'fixed high-accuracy DS-TWR method', 'proposed method']
ex = r('experiments.csv')
check('Vehicle experiments (straight, curved, sharply curved)', '%d %d %d' % tuple(ex.path.value_counts()[['straight', 'curved', 'sharply curved']]), '20 15 3')
check('Ended in high-accuracy DS-TWR', str((ex.final_ranging_mode == 'high-accuracy DS-TWR').sum()), '16')

# Table 3
a = r('approach_ranges.csv')
T3 = {('straight', 'fixed SS-TWR method'): '116.2 ± 0.1|14.6 ± 0.6|8.9 ± 4.7|116.4 ± 0.1|5.7 ± 1.3|6.0 ± 3.2',
      ('straight', 'fixed DS-TWR method'): '50.2 ± 0.1|13.5 ± 1.1|10.1 ± 4.2|50.1 ± 0.1|4.2 ± 0.5|4.8 ± 2.5',
      ('straight', 'fixed high-accuracy DS-TWR method'): '26.3 ± 0.1|15.9 ± 1.5|9.0 ± 2.1|26.0 ± 0.2|4.4 ± 0.9|4.3 ± 1.3',
      ('straight', 'proposed method'): '116.2 ± 0.1|14.1 ± 0.6|10.6 ± 6.1|51.9 ± 2.6|4.2 ± 0.4|5.7 ± 5.1',
      ('curved', 'fixed SS-TWR method'): '116.5 ± 0.3|31.8 ± 6.5|21.6 ± 11.1|116.4 ± 0.2|23.0 ± 7.7|7.0 ± 2.6',
      ('curved', 'fixed DS-TWR method'): '49.8 ± 0.4|34.0 ± 3.1|21.8 ± 10.9|50.2 ± 0.1|20.1 ± 3.9|7.6 ± 1.8',
      ('curved', 'proposed method'): '116.4 ± 0.3|28.2 ± 6.9|15.8 ± 2.3|54.2 ± 1.1|17.3 ± 3.2|5.4 ± 2.0'}
for (p, m), want in T3.items():
    cells = []
    for rng in ('4.0 to 10.5 m', '0.5 to 4.0 m'):
        g = a[(a.path == p) & (a.method == m) & (a.alignment_distance_range == rng)]
        cells += [pm(g.update_rate_hz), pm(g.lateral_rmse_cm), pm(g.longitudinal_rmse_cm)]
    check('Table 3, %s, %s' % (p, m), '|'.join(cells), want)


def by_round(df, p, m, col, rng=None):
    g = df[(df.path == p) & (df.method == m)]
    if rng:
        g = g[g.alignment_distance_range == rng]
    return g.set_index('round')[col].sort_index()


L = 'lateral_rmse_cm'
check('4.3: proposed - fixed DS-TWR, straight, 4.0 to 10.5 m', paired(by_round(a, 'straight', 'proposed method', L, '4.0 to 10.5 m'), by_round(a, 'straight', 'fixed DS-TWR method', L, '4.0 to 10.5 m')), '0.6 (95% CI -0.5 to 1.6)')
check('4.3: proposed - fixed DS-TWR, curved, 4.0 to 10.5 m', paired(by_round(a, 'curved', 'proposed method', L, '4.0 to 10.5 m'), by_round(a, 'curved', 'fixed DS-TWR method', L, '4.0 to 10.5 m')), '-5.7 (95% CI -13.6 to 2.1)')
check('4.3: proposed - fixed DS-TWR, curved, 0.5 to 4.0 m', paired(by_round(a, 'curved', 'proposed method', L, '0.5 to 4.0 m'), by_round(a, 'curved', 'fixed DS-TWR method', L, '0.5 to 4.0 m')), '-2.9 (95% CI -6.9 to 1.1)')
check('4.5: fixed SS-TWR - fixed DS-TWR, straight, 4.0 to 10.5 m', paired(by_round(a, 'straight', 'fixed SS-TWR method', L, '4.0 to 10.5 m'), by_round(a, 'straight', 'fixed DS-TWR method', L, '4.0 to 10.5 m')), '1.1 (95% CI -0.3 to 2.4)')
check('4.5: fixed SS-TWR - fixed DS-TWR, straight, 0.5 to 4.0 m', paired(by_round(a, 'straight', 'fixed SS-TWR method', L, '0.5 to 4.0 m'), by_round(a, 'straight', 'fixed DS-TWR method', L, '0.5 to 4.0 m')), '1.4 (95% CI 0.2 to 2.7)')

# Table 4
w = r('whole_approach.csv')
T4 = {('straight', 'fixed SS-TWR method'): '12.8 ± 0.9|1495 ± 104|0 of 7473|11.2 ± 0.3', ('straight', 'fixed DS-TWR method'): '11.5 ± 1.8|577 ± 90|0 of 2883|10.8 ± 1.6',
      ('straight', 'fixed high-accuracy DS-TWR method'): '11.7 ± 2.5|306 ± 65|2 of 1533|12.3 ± 1.5', ('straight', 'proposed method'): '12.9 ± 3.3|1055 ± 281|0 of 5295|10.9 ± 0.7',
      ('curved', 'fixed SS-TWR method'): '8.8 ± 2.1|1024 ± 245|0 of 5123|26.4 ± 7.5', ('curved', 'fixed DS-TWR method'): '9.0 ± 3.4|432 ± 172|0 of 2177|25.3 ± 2.0',
      ('curved', 'proposed method'): '8.0 ± 1.4|540 ± 154|0 of 2719|20.8 ± 2.5'}
for (p, m), want in T4.items():
    g = w[(w.path == p) & (w.method == m)]
    v = g.valid_position_estimation_results
    cells = [pm(g.duration_s), '%.0f ± %.0f' % (v.mean(), v.std(ddof=1)), '%d of %d' % (g.lost_frames.sum(), g.frames.sum()), pm(g.lateral_rmse_10hz_cm)]
    check('Table 4, %s, %s' % (p, m), '|'.join(cells), want)

# Table 5 and Section 4.4
f = r('final_stopping_position.csv')
T5 = {('straight', 'fixed SS-TWR method'): '3.3 ± 2.5|3.2 ± 1.7|11.0 ± 6.0', ('straight', 'fixed DS-TWR method'): '2.1 ± 0.9|2.2 ± 1.4|8.2 ± 4.5',
      ('straight', 'fixed high-accuracy DS-TWR method'): '3.1 ± 2.4|2.2 ± 1.9|8.5 ± 5.9', ('straight', 'proposed method'): '3.3 ± 1.9|1.9 ± 1.1|6.3 ± 3.8',
      ('curved', 'fixed SS-TWR method'): '3.1 ± 1.5|2.3 ± 1.9|9.0 ± 6.3', ('curved', 'fixed DS-TWR method'): '5.3 ± 2.7|5.6 ± 5.0|19.4 ± 16.9',
      ('curved', 'proposed method'): '2.5 ± 1.2|2.1 ± 2.3|9.0 ± 8.2'}
for (p, m), want in T5.items():
    g = f[(f.path == p) & (f.method == m)]
    check('Table 5, %s, %s' % (p, m), '|'.join([pm(g.position_error_cm), pm(g.heading_error_deg), pm(g.coil_alignment_error_cm)]), want)
check('4.4: position error, 38 vehicle experiments', pm(f.position_error_cm), '3.3 ± 2.0')
check('4.4: position error within 10 cm', str((f.position_error_cm <= 10).sum()), '38')
pr = f[f.method == 'proposed method']
check('4.4: position error, proposed method', pm(pr.position_error_cm), '3.1 ± 1.6')
check('4.4: coil alignment error, proposed method (mean, lateral, longitudinal)', '%.1f %.1f %.1f' % (pr.coil_alignment_error_cm.mean(), pr.coil_alignment_error_lateral_cm.abs().mean(), pr.coil_alignment_error_longitudinal_cm.abs().mean()), '7.5 6.6 2.3')
sh = f[f.path == 'sharply curved'].set_index('method').position_error_cm
check('4.4: sharply curved path', '%.1f %.1f %.1f' % (sh['fixed SS-TWR method'], sh['fixed DS-TWR method'], sh['proposed method']), '1.7 4.0 5.0')

# Table 6
c = r('final_stopping_position_conditions.csv')
T6 = {'baseline: DS-TWR, calibration, median over 3 s': '8.8 ± 7.1', 'no calibration': '13.9 ± 4.5', 'single frame': '15.0 ± 14.5', 'high-accuracy DS-TWR': '8.4 ± 5.3'}
for k, want in T6.items():
    check('Table 6, %s' % k, pm(c[c.condition == k].coil_alignment_error_cm), want)
b, h = c[c.condition.str.startswith('baseline')], c[c.condition == 'high-accuracy DS-TWR']
check('4.4: position error, DS-TWR -> high-accuracy DS-TWR', '%s -> %s' % (pm(b.position_error_cm), pm(h.position_error_cm)), '3.2 ± 1.9 -> 3.1 ± 1.8')
check('4.4: heading error, DS-TWR -> high-accuracy DS-TWR', '%s -> %s' % (pm(b.heading_error_deg), pm(h.heading_error_deg)), '2.4 ± 2.0 -> 2.1 ± 1.7')

# Section 4.2
check('4.2: switch to DS-TWR [m]', '%.2f-%.2f' % (ex.switch_to_DS_TWR_alignment_distance_m.min(), ex.switch_to_DS_TWR_alignment_distance_m.max()), '3.92-3.99')
check('4.2: switch to high-accuracy DS-TWR [m]', '%.2f-%.2f' % (ex.switch_to_high_accuracy_DS_TWR_alignment_distance_m.min(), ex.switch_to_high_accuracy_DS_TWR_alignment_distance_m.max()), '0.41-0.49')
i = pd.concat([ex.interruption_at_switch_to_DS_TWR_s, ex.interruption_at_switch_to_high_accuracy_DS_TWR_s]).dropna()
check('4.2: interruptions [s]', '%.1f-%.1f' % (i.min(), i.max()), '0.4-2.2')
v = r('validity_check.csv')
check('4.2: accepted (proposed method, all)', '%.0f%% %.1f%%' % (v[v.method == 'proposed method'].accepted_position_estimation_results_during_approach_pct.min(), v.accepted_position_estimation_results_during_approach_pct.mean()), '100% 99.9%')

# Section 4.3
ft = r('frame_time_fixed_methods.csv')
g = ft.groupby('ranging_mode')
rate = (1000 / g.frame_time_ms.mean()).round(1)
check('4.3: update rate SS-TWR, DS-TWR, high-accuracy DS-TWR [Hz]', '%.1f %.1f %.1f' % (rate['SS-TWR'], rate['DS-TWR'], rate['high-accuracy DS-TWR']), '116.4 50.2 26.2')
add = g.additional_time_ms.mean()
check('4.3: additional time [ms]', '%.1f-%.1f' % (add.min(), add.max()), '3.7-3.8')
check('4.3: share of the additional time in the SS-TWR frame', '%.0f%%' % (100 * add['SS-TWR'] / g.frame_time_ms.mean()['SS-TWR']), '45%')
lk = r('link_A1_T2_curved_path.csv')
check('4.3: excess ranging error of A1-T2 [cm]', '%.0f' % np.average(lk.median_excess_ranging_error_A1_T2_cm, weights=lk.frames_with_heading_30_to_45_deg), '22')

# Section 4.5
t = r('threshold_comparison.csv').pivot(index='round', columns='threshold_m', values='lat_rmse_cm')
d3, d5 = (t[3.0] - t[4.0]).values, (t[5.0] - t[4.0]).values
fmt = lambda d: '%.2f (95%% CI %.2f to %.2f)' % (d.mean(), d.mean() - T95[4] * d.std(ddof=1) / math.sqrt(5), d.mean() + T95[4] * d.std(ddof=1) / math.sqrt(5))
check('4.5: threshold 3.0 m - 4.0 m [cm]', fmt(d3), '0.17 (95% CI 0.03 to 0.32)')
check('4.5: threshold 5.0 m - 4.0 m [cm]', fmt(d5), '-0.09 (95% CI -0.31 to 0.13)')
s = r('threshold_comparison.csv').groupby('threshold_m').share_of_bins_with_SS_TWR.mean()
check('4.5: share of the bins with SS-TWR, 4.0 m -> 5.0 m', '%.0f%% -> %.0f%%' % (100 * s[4.0], 100 * s[5.0]), '63% -> 53%')
sp = r('vehicle_speed.csv')
check('4.5: speed at 0.5 m [m/s]', '%.1f' % sp.speed_at_0_5_m_mps.median(), '0.4')
cf = r('confirmation_frames.csv')
row = lambda b, hy, ke, kx: int(cf[(cf.threshold == b) & (cf.exit_threshold_larger_than_entry_threshold == hy) & (cf.confirmation_frames_entry == ke) & (cf.confirmation_frames_exit == kx)].vehicle_experiments_with_additional_switches.iloc[0])
check('4.5: additional switches at 0.5 m (this paper, 3/3 frames, no hysteresis)', '%d %d %d' % (row('0.5 m', True, 3, 10), row('0.5 m', True, 3, 3), row('0.5 m', False, 3, 10)), '1 4 3')
check('4.5: additional switches at 4.0 m (this paper)', str(row('4.0 m', True, 3, 10)), '0')

# Section 4.6 and Figure 8
q = sp.speed_95th_percentile_4_0_to_10_5_m_mps.dropna()
check('4.6: 95th-percentile speed, 4.0 to 10.5 m [m/s]', '%.1f-%.1f' % (q.min(), q.max()), '0.7-1.4')
m = r('sequential_measurement_bias.csv')
vals = []
for mode in ('SS-TWR', 'DS-TWR', 'high-accuracy DS-TWR'):
    g = m[(m.ranging_mode == mode) & (m.alignment_distance_m == 7.0)].sort_values('speed_mps')
    vals.append((abs(np.interp(10 / 3, g.speed_mps, g.heading_bias_deg)), np.interp(10 / 3, g.speed_mps, g.lateral_bias_rx_coil_cm)))
check('4.6: heading bias at 12 km/h and 7 m [deg]', '%.1f %.1f %.1f' % tuple(x[0] for x in vals), '1.3 2.9 5.5')
check('4.6: lateral bias at the RX coil at 12 km/h and 7 m [cm]', '%.1f %.1f %.1f' % tuple(x[1] for x in vals), '8.1 18.0 33.9')
dl = r('delay.csv')
check('4.6: median delay [ms]', '%.0f-%.0f' % (dl.median_delay_acquisition_to_position_estimation_ms.min(), dl.median_delay_acquisition_to_position_estimation_ms.max()), '44-63')
check('4.1.2: interval between data batches [ms]', '%.0f' % dl.median_interval_between_data_batches_ms.median(), '79')
check('4.6: computation time [ms]', '%.1f' % r('computation_time.csv').median_computation_time_ms.median(), '0.1')

# Sections 4.1.2 and 4.1.3
tc = r('tablet_clock_check.csv')
check('4.1.2: vehicle experiments with the tablet clock', str(len(tc)), '30')
check('4.1.2: median aligned - displayed time [s]', '%.2f' % tc.aligned_minus_displayed_time_s.median(), '0.07')
cr = r('camera_registration.csv').median_conversion_error_at_final_stopping_position_cm
check('4.1.2: median conversion error [cm]', '%.1f-%.1f' % (cr.min(), cr.max()), '1.5-2.6')
ts = r('time_shift_median_lateral_rmse_cm.csv').set_index(['path', 'alignment_distance_range'])
shift = lambda p: (ts.loc[(p, '4.0 to 10.5 m')].drop('0') - ts.loc[(p, '4.0 to 10.5 m')]['0']).abs().max()
check('4.1.3: change with a shift of up to 200 ms [cm]', '%.1f %.1f' % (shift('straight'), shift('curved')), '0.2 1.3')
print('All values agree with the manuscript.')

