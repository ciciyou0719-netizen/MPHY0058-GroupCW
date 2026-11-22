## Introduction
Heart-rate monitoring provides useful physiological information, and smartphone cameras offer a potentially accessible, low-cost alternative to dedicated monitoring devices. Mather et al. (2024) reported strong correlations (*r* = 0.98–1.00) between smartphone-derived resting heart rate and electrocardiography (ECG), however these findings were mostly taken under controlled lab conditions and therefore further real-world validation is needed to increase confidence of PPG usage in clinical settings.

Photoplethysmography or PPG is a non-invasive optical technique that can detect variations in light intensity associated with changes in blood volume within tissue. The resulting signal conists of 2 components: a pulsatile AC component associated with heartbeats and a slowly varying DC baseline (Allen, 2007).

Smartphone cameras can also capture these variations. Scully et al. (2012) demonstrated how averaging green-channel pixel intensities across successive video frames of a fingertip produces a time-varying signal suitable for estimating the participants' heart-rate with potential application for taking other readings too, such as oxygen saturation or respiratory rate.

This coursework uses Python to analyse optical-sensor measurements and grayscaled video frames by generating time-series plots and estimating heart rate from both technique data sources.
