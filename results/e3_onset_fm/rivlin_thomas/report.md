# Rivlin-Thomas check, window 11.5-33 mm (alt 11-32 mm)

Group means over seeds. Energies divided by the prescribed G unless stated; shares of G_RT for the window split; unb_end, K_end: shares of the external work at the end of the run.

| group | n | steady | single | G_c/G | G_RT/G | G_RT/G (alt) | G_RT/G_c | lam_ss | G_flux/G_RT | G_c_win/G_RT | K_win/G_RT | R_win/G_RT | U_wake/G_RT | unb_end | K_end | speed m/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3_onset_fm/e3_ps_cb_h0.2_G18.3175 | 3 | 3 | 0 | 1.52 | 2.24 | 2.23 | 1.47 | 1.4177 | 1.00 | 0.71 | 0.00 | 0.30 | -0.00 | 0.26 | 0.00 | - |
| e3_onset_fm/e3_ps_cb_h0.4_G18.3175 | 3 | 3 | 0 | 1.26 | 1.90 | 1.88 | 1.50 | 1.3918 | 1.00 | 0.69 | 0.00 | 0.30 | 0.00 | 0.26 | 0.00 | - |
| e3_onset_fm/e3_ps_cb_h0.6_G18.3175 | 3 | 3 | 0 | 1.21 | 1.89 | 1.80 | 1.56 | 1.3898 | 0.99 | 0.66 | 0.00 | 0.33 | 0.01 | 0.30 | 0.00 | - |
| e3_onset_fm/fem/e3f_cb_h0.14_G18.3175 | 3 | 3 | 0 | 0.65 | 1.13 | 1.13 | 1.73 | 1.3197 | 0.91 | 0.59 | 0.33 | 0.00 | 0.09 | 0.00 | 0.28 | 143 |
| e3_onset_fm/fem/e3f_cb_h0.28_G18.3175 | 3 | 3 | 0 | 1.14 | 1.55 | 1.54 | 1.36 | 1.3616 | 0.95 | 0.76 | 0.19 | -0.00 | 0.05 | -0.00 | 0.16 | 80 |
| e3_onset_fm/fem/e3f_cb_h0.2_G18.3175 | 3 | 3 | 0 | 1.02 | 1.53 | 1.53 | 1.50 | 1.3594 | 0.92 | 0.67 | 0.25 | 0.00 | 0.08 | 0.00 | 0.20 | 130 |
| e3_onset_fm/fem/e3f_cb_h0.4_G18.3175 | 3 | 3 | 0 | 0.83 | 1.50 | 1.49 | 1.80 | 1.3572 | 0.89 | 0.55 | 0.35 | 0.00 | 0.11 | 0.00 | 0.29 | 103 |
| e3_onset_fm/fem/e3f_cb_h0.6_G18.3175 | 3 | 3 | 0 | 0.80 | 1.19 | 1.18 | 1.48 | 1.3256 | 0.93 | 0.68 | 0.25 | 0.00 | 0.07 | 0.00 | 0.22 | 68 |
| e3_onset_fm/xpbd/e3x_cb_h0.14_G18.3175 | 3 | 3 | 0 | 0.73 | 1.25 | 1.25 | 1.71 | 1.3325 | 0.97 | 0.59 | 0.10 | 0.28 | 0.03 | 0.22 | 0.10 | 114 |
| e3_onset_fm/xpbd/e3x_cb_h0.28_G18.3175 | 3 | 3 | 0 | 1.16 | 1.80 | 1.79 | 1.56 | 1.3843 | 0.97 | 0.66 | 0.08 | 0.23 | 0.03 | 0.19 | 0.07 | 46 |
| e3_onset_fm/xpbd/e3x_cb_h0.2_G18.3175 | 3 | 3 | 0 | 1.10 | 1.78 | 1.77 | 1.63 | 1.3822 | 0.98 | 0.63 | 0.09 | 0.26 | 0.02 | 0.20 | 0.08 | 85 |
| e3_onset_fm/xpbd/e3x_cb_h0.4_G18.3175 | 3 | 3 | 0 | 0.86 | 1.48 | 1.47 | 1.71 | 1.3551 | 0.97 | 0.59 | 0.11 | 0.26 | 0.03 | 0.22 | 0.09 | 81 |
| e3_onset_fm/xpbd/e3x_cb_h0.6_G18.3175 | 3 | 3 | 0 | 0.88 | 1.48 | 1.48 | 1.68 | 1.3543 | 0.97 | 0.60 | 0.11 | 0.26 | 0.03 | 0.21 | 0.10 | 70 |

Spread of the size means of G_RT ((max - min) / mean):

- e3_onset_fm/e3_ps_cb_G18.3175: 17.8% over h = 0.2, 0.4, 0.6
- e3_onset_fm/fem/e3f_cb_G18.3175: 30.2% over h = 0.14, 0.2, 0.28, 0.4, 0.6
- e3_onset_fm/xpbd/e3x_cb_G18.3175: 35.3% over h = 0.14, 0.2, 0.28, 0.4, 0.6

Energy shares pooled over all runs of a family (mean over runs). unb_end, K_end: shares of the external work at the end of the run; booked, K, unbooked, wake: window split as shares of G_RT; adv, jump: shares of the end-of-run unbooked energy released in rows with tip advance > 0 and > 2h; trap: trapezoid bound on the W_ext error over rows with advance, share of W_ext; overshoot: mean H dW per load step that starts an advance, over G.

| family | n | unb_end | K_end | booked | K | unbooked | wake | adv | jump | trap | overshoot |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e3_onset_fm/e3_ps_cb_G18.3175 | 9 | 0.271 | 0.000 | 0.687 | 0.000 | 0.310 | 0.003 | 1.000 | 0.935 | 0.003 | 0.020 |
| e3_onset_fm/fem/e3f_cb_G18.3175 | 15 | 0.000 | 0.229 | 0.653 | 0.269 | 0.000 | 0.078 | - | - | - | - |
| e3_onset_fm/xpbd/e3x_cb_G18.3175 | 15 | 0.208 | 0.087 | 0.618 | 0.097 | 0.257 | 0.029 | - | - | - | - |
