<style>
  body { font-size: 14px; }
  h1 { font-size: 24px; }
  code { font-size: 12px; }
  img { max-width: 60%; } /* Optional: resizes all images at once */
</style>

<style>
  figcaption {
    font-size: 11pt;
    font-style: italic;
    color: #555;
    margin-top: 6px;
    text-align: center;
  }
</style>

# MPHY0058 – Introduction to Programming in Biomedical Engineering

## Group Coursework: Signal and Image Processing – Group 19

| Name | GitHub username |
|---|---|
| Enzo Zafrani | enzo-27 |
| Charis You | ciciyou0719-netizen |
| Victor Culverwell | VCulverwell |
| Yusufboy Yusupov | YYusupov |
| Jessica Wang | jessicaw159478-ux |

**GitHub repository:** https://github.com/ciciyou0719-netizen/MPHY0058-GroupCW.git

The work was divided equally between all group members, with each member responsible for specific sections of the code and the report.

<div style="page-break-after: always;"></div>

## Introduction
Photoplethysmography (PPG) is a non-invasive optical technique used to monitor changes in blood volume within tissue by measuring how light intensity varies across that tissue. These variations produce a signal with two main components: a pulsatile AC component associated with the cardiac cycle and a more slowly varying DC baseline (Allen, 2007). By analysing the periodic changes in this signal, heart rate can be estimated.

As these changes in light intensity can also be recorded using a smartphone camera, PPG has potential applications beyond optical sensors. Scully et al. (2012) demonstrated this by analysing changes in fingertip colour intensity recorded using a mobile phone to estimate heart rate and other physiological parameters.

The accessibility and relatively low cost of smartphones make this approach particularly attractive. Mather et al. (2024) reviewed studies comparing smartphone-derived resting heart rate with electrocardiography (ECG), reporting strong correlations between measurements. However, much of this evidence comes from controlled conditions, highlighting the need for further real-world validation before wider clinical use can be implemented.

This coursework explores both approaches by analysing optical-sensor data and fingertip video recordings using Python. Heart rate is estimated through frequency analysis (FFT) and peak detection, allowing the two methods and their corresponding results to be compared.

## Problem 1: Optical sensor

The aim of Problem 1 is to calculate the heart rate automatically from the output of an optical sensor, given as a 30 s time series of the light intensity reflected from a finger. Section 1.1 describes how the data was loaded and plotted, and Section 1.2 then presents two methods to estimate the heart rate.

### 1.1 Loading and plotting the PPG signal

This part of the analysis was carried out in Python, using the `pandas` library to load and handle the data and `matplotlib.pyplot` to plot it. First, the data was loaded with `pd.read_csv()`. Since the file has no header row, `header=None` was used so that the first measurement was not read as column names, and the columns were named "time" and "signal" with `names`. Next, the data was checked with `head()` and `len()`: it contains 913 samples recorded every 0.033 s, which corresponds to a sampling frequency of about 30 Hz over 30 s. Finally, the signal was plotted against time with `plt.plot()`, with axis labels and a title added using `plt.xlabel()`, `plt.ylabel()` and `plt.title()`, and saved with `plt.savefig()` (Figure 1).

![Raw PPG signal](images/ppg_signal.png)

*Figure 1: Raw PPG signal from the optical sensor over time.*

Figure 1 shows a periodic signal with one peak per heartbeat, roughly once per second. However, the overall level of the signal is not constant: it is higher during the first 4 s, then drops, and dips again around 16–18 s. This level corresponds to the DC baseline of the PPG signal (Allen, 2007), and its slow change over time is known as baseline drift.

To make this drift visible, the baseline was estimated with a moving average, `s.rolling(60, center=True).mean()`, and then plotted in red on top of the signal, with a legend added using `plt.legend()` (Figure 2). The 60-sample window (about 2 s, or two heartbeats) was chosen because it is long enough for the peaks and troughs of each beat to cancel out, but still short enough to follow the slow drift. In addition, `center=True` averages on both sides of each point, so the baseline is not delayed.

![PPG signal and baseline drift](images/ppg_baseline.png)

*Figure 2: PPG signal (blue) and its baseline estimated with a 2 s moving average (red).*

As expected, Figure 2 confirms that the baseline drops from about 28 to 19 a.u. (arbitary unit) in the first 5 s and dips to about 15 a.u. around 16–18 s. This is likely due to the sensor settling at the start, and to breathing or changes in finger pressure afterwards.

Although this drift does not come from the heartbeat, it can still bias the heart-rate estimate: on the one hand, it adds large low-frequency components to the spectrum; on the other hand, it makes a fixed amplitude threshold unreliable for detecting beats. Therefore, the two methods in Section 1.2 are designed to deal with it: the FFT method only searches for the heart-rate peak above 0.5 Hz, while the peak detection method uses peak prominence, which is measured relative to the surrounding troughs and is therefore not affected by changes in signal level. Finally, comparing the two methods allows the heart-rate estimate to be cross-checked.

### 1.2 Calculating the heart rate

In this section, the heart rate was calculated using two different approaches: the Fast Fourier Transform (FFT), which identifies the dominant frequencies in the signal (Section 1.2.1), and peak detection, which locates each heartbeat over time (Section 1.2.3). In between, Section 1.2.2 applies the same FFT to the signal after removing the baseline drift, to show how the drift affects the frequency analysis.

#### 1.2.1 Method 1: FFT

To perform the FFT on the signal, the `NumPy` library was used, which contains the `fft` function and several other necessary functions. First, the `np.fft.rfft()` function was used to obtain the Fourier transform. As the input signal is real-valued, this function avoids redundant negative-frequency components. Because the Fourier transform returns real and imaginary components, `np.abs()` calculates the magnitude of each Fourier coefficient. Outputs were saved into `signal_fft`.

The next step was to return the Discrete Fourier Transform sample frequencies using `np.fft.rfftfreq()`. For this, we need the number of samples in the signal, found using the `len()` function. The sampling interval was calculated by taking the mean of the difference between the time stamps of each reading: `np.mean(np.diff(t))`. Finally, the graph of the FFT of the optical sensor was plotted to show the existing frequencies and saved.

![FFT of Optical Sensor Signal](images/fft_optical_sensor_signal.png)

*Figure 3: FFT of Optical Signal Sensor showing the prominent frequencies in the signal*

It is evident from the graph that the highest magnitudes occur in the low-frequency region, possibly corresponding to the baseline drift and DC component as discussed above (Allen, 2007). The fastest heart rate is around 200bpm for 20-year-olds and decreases with age, whereas the resting heart rate can be as low as 40bpm (Heart Attack Association, n.d.). To account for individual physiological variability and avoid unnecessarily excluding potential heart-rate components, it is reasonable to set the range to 30–210 BPM. Therefore, the analysis focuses on the frequencies between 0.5 Hz and 3.5 Hz (corresponding to 30 BPM and 210 BPM) using `heart_rate_range = (frequencies >= 0.5) & (frequencies <= 3.5)`, and finds the highest peak in that range. The second highest peak lies well within that frequency range. 

Next, the FFT and frequency values corresponding to the heart rate range were extracted. `np.argmax()` was used to find the index of the maximum magnitude in the range in the next step. This was used to find the frequency associated with the heart rate using `heart_rate_frequencies[heart_rate_index]` and calculate the heart rate using by multiplying the frequency by 60. The calculated heart rate was displayed to 1 decimal place: 55.1 BPM.

Finally, the focus area in the FFT, with the heart frequency shown with dashed lines using the `plt.axvline()` function, was plotted.

![FFT of Optical Sensor Signal in the Heart Rate Range](images/fft_heart_rate_range.png)

*Figure 4: FFT magnitude spectrum within the selected frequency range (0.5–3.5 Hz), with the identified heart-rate frequency indicated by a red dashed line.*

#### 1.2.2 Method 1.2: FFT on the detrended signal

In Figure 3, the largest values of the spectrum lie at very low frequencies, most likely because of the DC level of the signal and its baseline drift, and Method 1 only works because it searches for the heart-rate peak between 0.5 and 3.5 Hz. To check that the drift is really the cause, and to see whether the heart rate can be found without choosing a range, the same FFT was applied to the signal once the drift had been removed. To do this, the baseline from Section 1.1 was subtracted from the signal (`s - baseline`), and the first and last second, where no baseline could be computed, were dropped (`dropna()`). The signal then oscillates around zero for the whole recording, while every heartbeat remains clearly visible (Figure 5).

![PPG signal after removing the baseline drift](images/ppg_detrended.png)

*Figure 5: PPG signal after subtracting the baseline, with the zero level shown as a red dashed line.*

The FFT was computed exactly as in Method 1 (`np.fft.rfft()` and `np.fft.rfftfreq()`), except that the highest peak was now searched for across the whole spectrum. With the drift gone, the large low-frequency values disappear, and the highest peak stands out at about 0.91 Hz, which gives 54.7 BPM (Figure 6). The smaller peaks around 1.8 Hz and 2.7 Hz are simply harmonics, which appear because a PPG pulse is not a perfect sine wave.

![FFT of the detrended signal](images/fft_detrended.png)

*Figure 6: FFT of the detrended PPG signal, with the heart-rate peak indicated by a red dashed line.*

This value matches Method 1 (55.1 BPM) within the frequency resolution of the FFT, which is about 2 BPM for a 30 s recording (1 / 30 s ≈ 0.033 Hz), so the low-frequency peak in Figure 3 does come from the DC level and the baseline drift, and the 0.5 Hz limit in Method 1 is justified. Removing the drift also means that the result no longer depends on choosing this limit, which could make a real difference for slower heart rates. An athlete at 40 BPM (Heart Attack Association, n.d.), for example, would have a peak at about 0.67 Hz, so close to the drift frequencies that a range starting too high could miss the heartbeat, while one starting too low could let the drift take over.

#### 1.2.3 Method 2: Find Peaks

Unlike the FFT method, peak detection calculates heart rate from time intervals between individual heartbeats. For this method, `scipy.signal.find_peaks()` was applied directly to the original optical sensor data. As the function measures the minimum distance between peaks in samples rather than seconds, the average sampling interval was first calculated using `np.mean(np.diff(t))`.

To avoid detecting many peaks from a single heartbeat, a minimum separation was set using a provisional upper heart rate of 180 BPM. This corresponds to roughly 0.33 seconds or 10 samples. Since the signal also showed baseline drift, peak prominence was used instead of a fixed amplitude threshold, making detection less sensitive to changes in the overall signal level.

Several prominence thresholds were tested to find a suitable value. At 0.5, the algorithm detected 31 peaks, including several smaller fluctuations that did not appear to correspond to heartbeats upon visualisation. Increasing the prominence to 1.0 reduced this to 28 peaks but one additional small fluctuation was still seen. Finally at a prominence of 2.0, 27 peaks were detected, which excluded the smaller fluctuations while retaining the main pulse peaks, as shown in Figure 7.


![Optical sensor signal with detected peaks](images/ppg_find_peaks.png)
*Figure 7: Optical sensor signal with detected peaks marked in red, using a prominence threshold of 2.0.*

The 27 detected peaks gave 26 intervals between consecutive heartbeats, calculated using `np.diff()` on their corresponding timestamps. The average interval was approximately 1.08 seconds, giving an estimated heart rate of 55.5 BPM by dividing 60 by this value. This was close to the FFT estimate of 55.1 BPM. Although both methods produced similar results, the selected prominence threshold was based on this recording specifically, so it may need adjustment for other signals.

### 1.3 Results Evaluation

The three estimates (Sections 1.2.1, 1.2.2 and 1.2.3) gave very similar heart rates: 55.1 BPM, 54.7 BPM and 55.5 BPM. As shown above, the maximum difference between these values is less than 1 BPM, which is smaller than the frequency resolution of the FFT (about 2 BPM, see Section 1.2.2), so the difference is not significant. The agreement between the three estimates therefore shows that the resulting heart rate of about 55 BPM is a reliable and realistic value for an adult at rest.

However, even though the results match, several factors can still affect the accuracy of the estimates. First, as shown in Section 1.1, the baseline drift adds low-frequency components to the signal. In this work, it was handled by restricting the FFT to a heart-rate range (Section 1.2.1) and by subtracting a moving-average baseline (Section 1.2.2), but applying a band-pass filter to the signal before all methods would remove both the slow drift and high-frequency noise in a single step. Second, the signal was only recorded for 30 seconds, which limits the resolution of the FFT, as noted above, so a longer recording would improve its accuracy. Third, the prominence threshold of 2.0 was chosen by testing values on this specific recording, so it may be too high or too low for a signal with smaller or larger pulses. This could be improved by setting the threshold automatically from the signal itself, for example as a fraction of its standard deviation, so that it adapts to the amplitude of each recording. Finally, no reference measurement was available, so the true heart rate could not be confirmed; this could be solved by using an ECG or a pulse oximeter at the same time. Overall, these improvements would make the heart-rate estimation less dependent on manually chosen parameters and on the conditions of this particular recording, which is also important for the camera-based measurements in Problem 2.

## Problem 2: Video Recording by Camera
The heartrate can be extracted from the variation of light intensity recorded by a camera, which is based on the theory of photoplethysmography (ppg) (Mather et al., 2024). The following parts assess the python method produced to show how the data collected by camera on one’s finger can be processed and analyzed. Python library OpenCV is applied to processing the video, the `Numpy` library is imported to calculate and transform the data collected, and what’s more, `matplotlib.pyplot` is used to visualize the data. The report of Problem 2 includes two parts for task 1 and task 2. Each part involves sections about code interpretation, and result evaluation. 

### Task 1: Preprocessing

The heart rate can estimation necessitates preprocessing, with is split into two steps - 1) processing the video to obtain meaningful data, and 2) processing obtained data in preperation for Task 2 methods. Before these steps, though, the first block of code imports all the libaries or methods required for problem 2, including packages `numpy`, `matplotlib.pyplot`, `cv2`, and methods `find_peaks`, `VideoReader`.

The second block of code is step 1 - video processing. It begins with setting up the attributes, which involves assigning the video path to `videoOfFingerPath`, and creating an empty list `meanFrameGreyscale` to store the desired data later. What follows is a `for` loop, iterating throught every frame stored in the video reader object created by `VideoReader(videoOfFingerPath)`. By using `np.mean()`, for each frame, mean was taken across the R, G and B channels (enabled by passing the optional argument `axis=2`), then across the entire frame. The final mean value is considered the mean greyscale value, and is added to `meanFrameGreyscale` in each iteration. Finally, `plt.plot()` and other relevant pyplot methods are used to produce Figure 7.

The third block of code is step 2 - data processing. To begin, the list `meanFrameGreyscale` is transformed into a numpy array to decrease memory usage and speed up processing. Then, methods from the cv2 library are used to obtain the framerate, assigned to the attribute `fps`. It can be discerned from Figure 7 that background lighting creates a fluctuating baseline on top of the detected pulses, potentially interfering with heart rate estimation, as demonstrated in section 1.2.2. Therefore, by calling `np.convolve()`, a convolution is performed between an array containing the weight of each data point, and a version of `meanFrameGreyscale` extended to reduce edge artefacts. The convolution window is chosen to be around 3 seconds so that the inaccuracy of slow variations (baseline drift) from measurement conditions could be reduced.

Plotting the baseline along with the data gives Figure 7. Finally, the baseline drift was subtracted from the data, producing Figure 8.


#### Result Evaluation
In Task 1, three figures are produced to show ‘data extracted’, ‘original baseline’, and ‘removed baseline’ relatively. 

The slow decreasing trend marked in Figure 8 represents a background variation caused by external factors such as respiration change, body motion and drug use, etc. (Park et al., 2022). As the result of removing this trend shown in Figure 8 and figure 9, the waveform is well reserved, and the peaks we used to figure out heartbeats are more visible comparing to Figure 7. What’s more, it also improves the visibility of details in wave fluctuations, as a small dip can be observed and followed by continuous rise until the next peak. 

For better visualization, increasing the resolution of time axis and narrow the range of x-axis could be helpful. Other possible noises are not reduced by coding like baseline drift. In terms of coding selection, function pad () is to address the edge artifacts caused by convolve (), however, different methods for dealing with baseline drift could be tested and compared in the future. 


<img src="images/MeanGreyscaleBrightness.png" style="width: 45%;" alt="Figure of mean greyscale brightness against number of frames">
<img src="images/MeanGreyscaleBrightness_BaselineDrift.png" style="width: 45%;" alt="Figure of mean greyscale brightness against number of frames, with baseline drift.">

*Figure 7: signal collected;     Figure 8: signal collected (blue) and estimated baseline (orange)*

<img src="images/BaselineRemovedGreyscaleBrightness.png" style="float: left; width: 45%; margin-left: 15px; margin-bottom: 10px;" alt="Figure of baseline removed mean greyscale brightness against time.">

*Figure 9: signal collected after baseline removed*

### Task 2: Heart Rate Estimation

#### Method 1: Find Peak Direcly
This method involves finding peaks directly from baseline removed mean greyscale data by calling `find_peaks()`. However, it is expected that peaks of noises or small fluctuations such as the early diastole phase of the cardiac cycle could be falsely detected as a heartbeat. Hence, two optional arguments are used to mitigate this - `distance` and `prominance`. 

The fastest heart rate is around 200bpm for 20-year-olds, and decreases with age (Heart Attack Association, n.d.). Thus, it is reasonable to set 200 as an upper bound, attributed to `maxBpm`, and only peaks such that the resulting heart rate is less than this limit would be detected. This is achieved by setting `distance` as `fps * 60 / maxBpm`. 

The most prominant peaks in greyscale values represent the brightest frames of the video, corresponding to the late diastole phases, where the heart is filled with blood right before it pumps. For any peak to be considered as a beat, the subsequent data points must have dropped to below the zero baseline. Therefore, by using `np.max()` , the maximum positive value, which is also the minimum distance a peak must drop to to be considered as a beat, is found and attributed to `MaxPositiveValue`. Considering possible sudden finger instability causing the greyscale value to spike, 70% of `MaxPositiveValue` is set as the `prominence`.

After the peaks are found, `np.mean(np.diff(peak))` is used to find the mean of the frame differences between each peak. So that divided by `fps` produces the mean of the time differences in seconds. Dividing the mean difference by 60 seconds produces the heart rate estimation. Note that we do not opt to divide the length of the video by the number of peaks. This is because there could be incomplete beats on the edge of the video, making the estimation lower than reality.
  
Finally, `np.zero()` was called to create an array of zeros for illustation, and Figure 10 is obtained.

The estimation turned out to be 71.9bpm.

#### Method 2: FFT
This method uses FFT to find the constitutive frequencies of the processed greyscale signal. To begin, sample frequency bins is created by calling `np.fft.rfftfreq(N, d= 1/fps)`. The argument `N` is the number of samples found by calling `len(removedBaseline)`; `d = 1/fps` is the space between each sample frequency, the inverse of the sample rate (which is the same as frames per second in this case). This returns `N//2 + 1` nonnegative frequencies, used in association with `np.fft.rfft(removedBaseline)` which returns frequency intensities also only on the nonnegative side. To convert these complex intensities to a real magnitude, `np.abs()` is called. This magnitude is multiplied by 2 to include the discarded negative side, and divided by `N` to represent the amplitude contributing to only one sample. (This scaling is not required for heart rate estimation but useful when trying to comprehend the output figure.)

<img src="images/BPMwithFindPeak.png" style="float: left; width: 45%; margin-left: 15px; margin-bottom: 10px;" alt="Figure of baseline removed mean greyscale brightness against time, with the zero baseline shown and the detected peaks marked.">

*Figure 10: signal detected with baseline removed (blue), peaks (red dot) and zero baseline (red line)*

Next, `find_peak()` is called to identify peaks from the transform. The optional argument `prominence` is set to be 20% of the highest amplitude. As such, noise is less likely to be selected, but certain secondary peaks may still be observed for reference. The assumption is that the first of all detected peaks would be used for heart rate estimation, since it is less likely that higher frequency noise would be prominent. In case of a faulty detection, it is always possible to check the graph manually. Therefore, the zeroth element is chosen from the detected peaks, and `bpm = 60 * freq[peak_indices[0]]` is used to calculate the heart rate.

Finally, plotting all the information produces Figure 11.

The estimation turned out to be 71.9bpm.

<img src="images/BPMwithFFT.png" style="float: left; width: 45%; margin-left: 15px; margin-bottom: 10px;" alt="Figure of the FFT of baseline removed mean greyscale brightness against time, with prevelant peaks marked.">

*Figure 11: FFT of the signal (blue) with peaks (red dots)*

#### Result Evaluation
In figure 10, the number of peaks marked by red dots is considered as heartbeat estimation. When it comes to figure 11 produced based on FFT, the first peak is taken to calculate heartbeat. In terms of visibility, peaks of the amplitude are mainly showing the frequency composition of the signal separately based on FFT, and method 1 tends to present a more continuous variation of data collected. 

The number of heartbeats acquired from method 1 and 2 are identical, which is 71.9 bpm. Baseline drift is removed by the same coding method in both, and optional argument is set to decrease any other possible noises in detection. However, for noises that are over our set prominence, they may still limit the accuracy. Also, the edge artefacts and its correction in coding for removing baseline drift may still affect the accuracy and reliability. 

<div style="page-break-after: always;"></div>

## AI Declaration

**Enzo Zafrani:** I used Claude by Anthropic (Claude Opus 5.5) to help me understand the coursework and the key concepts involved. The analysis and decisions in Sections 1.1, 1.2.2 and 1.3 were my own. Claude helped me write and correct my code, gave feedback on and improved my drafts of Sections 1.1 and 1.3, and helped me draft Section 1.2.2. I reviewed, checked and understood all the content before submission.

**Charis You:** GPT-6 Luna was used to assist Git branch merging and pushing issues. Gemini 4 Hydrogen was used to assist research, such as method documentations and avaliable methods for a certain function, as well as markdown formatting.

**Victor Culverwell:** I used ChatGPT by OpenAI (GPT-6) to clarify concepts, discuss methodological approaches and provide feedback on my code and written explanations for the Introduction and Section 1.2.3. ChatGPT also assisted with troubleshooting Python and Git push/pull issues. The analysis, parameter selection, interpretation of results and final decisions were my own, with AI used as a supporting tool throughout. I reviewed and understood all content before submission.

**Yusufboy Yusupov:**  ChatGPT by OpenAI (GPT-6.2) was used to assist with Git push and pull operations, commit message issues, clarify technical concepts, and provide feedback on my explanations in the report Section 1.2.1. The decisions and analysis in Section 1.2.1 were my own work. GitHub Copilot was used within Visual Studio Code solely to improve the wording and clarity of code comments and explain errors in my code.

**Jessica Wang:** ChatGPT (GPT-6.0) was used to assist with Git related issues, clarify concepts, grammar check in writting report and methodologies discussion for coding. 
## References
Heart Attack Association. (n.d.). Target Heart Rates Chart. Retrieved December 3, 2026, from https://www.heart.org/en/healthy-living/exercise-and-physical-activity/fitness-basics/target-heart-rates?googsrc=ai-uk

Allen, J. (2007). Photoplethysmography and its application in clinical physiological measurement. Physiological Measurement, 28(3), R1. https://doi.org/10.1088/0967-3334/28/3/R01

Mather, J. D., Hayes, L. D., Mair, J. L., & Sculthorpe, N. F. (2024). Validity of resting heart rate derived from contact-based smartphone photoplethysmography compared with electrocardiography: a scoping review and checklist for optimal acquisition and reporting. Frontiers in Digital Health, 6, 1326511. https://doi.org/10.3389/fdgth.2024.1326511

Scully, C. G., Lee, J., Meyer, J., Gorbach, A. M., Granquist-Fraser, D., Mendelson, Y., & Chon, K. H. (2012). Physiological parameter monitoring from optical recordings with a mobile phone. IEEE Transactions on Biomedical Engineering, 59(2), 303–306. https://doi.org/10.1109/TBME.2011.2163157

Park, J., Seok, H. S., Kim, S., & Shin, H. (2022). Photoplethysmogram Analysis and Applications: An Integrative Review. Frontiers in Physiology, 12, 808451. https://doi.org/10.3389/fphys.2021.808451
