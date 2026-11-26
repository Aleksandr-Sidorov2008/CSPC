# CSPC Computer Science for Physics and Chemistry
My coursework repository. Each practical is under PW<n>/Lab <X>/.

## Setup
Create the environment for a given lab:
```bash
conda env create -f PW<n>/Lab\ <X>/environment.yml
conda activate cspc
```
## PW1
### Lab A: Reproducible Foundations

What I built:
Implemented a radioactive decay simulation, set up the conda environment, and added automated unit tests.

Speed comparison (loop vs NumPy):

   - loop: 0.2500 s

   - numpy: 0.0002 s

   - speed-up: 1171.27x faster

Tests: all passing? yes

Conclusion:
In this lab, I built a reproducible environment and repository structure using Git and Conda. I learned that vectorization in NumPy provides a dramatic speedup over pure Python loops. Automated testing with pytest validated the accuracy and boundary cases of the simulation.

### Lab B: Data Visualization and Snakemake Automation

In this lab, we automated the data analysis workflow for radioactive decay observation:

1. **Data Processing & Plotting (`plot.py`)**:
   - Read observed decay counts from `decay_observed.csv` using `numpy.loadtxt`.
   - Calculated the theoretical decay curve $N(t) = N_0 e^{-\lambda t}$ with $\lambda = 0.3$.
   - Generated a 1x2 comparative figure (`figure.png`) with shared axes comparing experimental scatter data against the theoretical curve.

2. **Workflow Automation (`Snakefile`)**:
   - Defined a Snakemake pipeline linking inputs (`plot.py`, `decay_observed.csv`) to the output (`figure.png`).
   - Automated rule execution to ensure reproducibility when raw data or scripts change.

### How to Run

To run the pipeline and generate the figure automatically:

```bash
cd "PW1/Lab B"
snakemake --cores 1
```
## PW2
### Lab A: Motion from Tracking Data

In this lab, we analyzed noisy position data of a falling object to explore numerical differentiation and integration:

1. **Numerical Differentiation & Noise Amplification**:
   - Calculated velocity $v = \frac{dy}{dt}$ and acceleration $a = \frac{dv}{dt}$ using `numpy.gradient`.
   - **Mean acceleration**: $-8.58\text{ m/s}^2$ (close to theoretical $g \approx -9.81\text{ m/s}^2$).
   - **Standard deviation**: $28.72\text{ m/s}^2$. 
   - **Noise Observation**: Numerical differentiation amplifies high-frequency measurement noise because comparing small, noisy differences between nearby points creates extreme slope fluctuations.

2. **Numerical Integration & Noise Suppression**:
   - Reconstructed velocity and position using `scipy.integrate.cumulative_trapezoid`.
   - **Max position error**: $0.78\text{ m}$.
   - **Conclusion**: Integration accumulates values and causes random measurement noise to cancel out, effectively smoothing the data and accurately recovering the original position despite highly noisy acceleration.

3. **Bonus: 2D Trajectory Analysis**:
   - Analyzed 2D motion data from `trajectory.csv` ($x$ and $y$ over time $t$).
   - Computed velocity components $v_x = \frac{dx}{dt}$, $v_y = \frac{dy}{dt}$ using `numpy.gradient` and overall speed  $|v| = \sqrt{v_x^2 + v_y^2}$.
   - Visualized the resulting figure-eight trajectory (Lissajous curve) alongside total speed over time in `trajectory.png`.

#### Visualization
- 3-panel comparative motion plot saved as `motion.png`.
- 2D trajectory and magnitude of velocity plot saved as `trajectory.png`.

### Lab B: Optimization in Chemistry

#### Part 2: Three Routes to a Minimum

We compared three optimization algorithms on two different mathematical landscapes:

1. **Simple Convex Function ($f(x) = (x-3)^2 + 1$)**:
   - **Methods tested from $x_0 = 0$**: Gradient Descent, Newton's Method (on $f'(x) = 0$), and SLSQP (`scipy.optimize.minimize`).
   - **Results**: All three methods converged seamlessly to the global minimum at $x = 3.0000$ ($f(x) = 1.0000$).
   - **Observation**: On a simple convex landscape, the initial starting guess and algorithm choice do not alter the final result.

2. **Harder Landscape ($g(x) = x^4 - 3x^2 + x + 5$)**:
   - **Gradient Descent**:
     - From $x_0 = 0$: Converged to local/global minimum at $x \approx -1.3008$ ($g(x) \approx 1.4861$).
     - From $x_0 = 2$: Converged to local minimum at $x \approx 1.1309$ ($g(x) \approx 3.9298$).
   - **Newton's Method**:
     - From $x_0 = 0$: Solved $g'(x) = 0$ and landed on $x \approx 0.1699$ ($g(x) \approx 5.0841$). Evaluating $g''(0.1699) = -5.65 < 0$ confirmed this stationary point is a **local maximum**, not a minimum.
     - From $x_0 = 2$: Solved $g'(x) = 0$ and landed on $x \approx 1.1309$ ($g(x) \approx 3.9298$). Evaluating $g''(1.1309) = 9.35 > 0$ confirmed a **local minimum**.
   - **SLSQP (`minimize`)**:
     - From $x_0 = 0$: Found global minimum at $x \approx -1.3009$ ($g(x) \approx 1.4861$).
     - From $x_0 = 2$: Found global minimum at $x \approx -1.3006$ ($g(x) \approx 1.4861$).

**Key Takeaways**:
- On complex landscapes with multiple stationary points, Newton's method can converge to local maxima because it only seeks root locations where the first derivative equals zero ($g'(x) = 0$). Checking the second derivative ($g'' > 0$) is essential.

#### Part 3: Reaction Kinetics Fitting

We fitted a first-order rate law $C(t) = C_0 e^{-kt}$ to experimental concentration measurements (`kinetics.csv`) using non-linear least squares optimization:

- **Objective Function**: Minimized the sum of squared errors between experimental data and theoretical exponential decay.
- **Optimization Method**: Used `scipy.optimize.minimize` with the `SLSQP` algorithm bounded within $k \in [0, 5]$.
- **Fitted Parameter**: Obtained a rate constant of $k \approx 0.2618 \text{ s}^{-1}$.
- **Visualization**: Generated `kinetics.png` demonstrating an excellent exponential fit over the noisy experimental measurements.

#### Part 4: Chemical Equilibrium

We computed the equilibrium extent $x$ for the reaction $\text{H}_2 + \text{I}_2 \rightleftharpoons 2\text{HI}$ starting from $1\text{ mol } \text{H}_2$ and $1\text{ mol } \text{I}_2$ with equilibrium constant $K = 15.6$:

- **Methods**: Solved the equilibrium equation $\frac{(2x)^2}{(1-x)^2} - K = 0$ using:
  1. `scipy.optimize.newton` (root-finding on the imbalance function directly).
  2. `scipy.optimize.minimize` with `SLSQP` (minimizing the squared imbalance $[k\_imbalance(x)]^2$).
- **Results**: Both methods yielded identical progress extent $x \approx 0.6638$.
- **Equilibrium Composition**:
  - $n(\text{H}_2) \approx 0.3362\text{ mol}$
  - $n(\text{I}_2) \approx 0.3362\text{ mol}$
  - $n(\text{HI}) \approx 1.3277\text{ mol}$
- **Visualization**: Generated `equilibrium.png` showing reagent decay and product accumulation over reaction progress, marking the equilibrium point $x \approx 0.6638$.

#### Part 5 (Bonus): Titration Equivalence Point

We identified the equivalence point in a titration curve from measured pH vs. added base volume data (`titration.csv`):

- **Method**: Computed the derivative $\frac{dpH}{dV}$ using `numpy.gradient` to identify the point of maximum slope (`np.argmax`).
- **Equivalence Point**: Obtained $V_{\text{eq}} \approx 50.00 \text{ mL}$.
- **Visualization**: Generated `titration.png` with side-by-side plots displaying the titration curve and its derivative peak at $V_{\text{eq}}$.

## PW3
### Dataset 1 - Heart Disease (Cleveland)

#### Session 1 - Characterise the data
##### 1.1 Summary Statistics of Continuous Variables

The continuous variables analyzed include `age`, `trestbps` (resting blood pressure), `chol` (serum cholesterol), and `thalach` (maximum heart rate achieved). All 303 observations are complete for these features.

Key numerical observations:
- **Age (`age`):** The average patient age is **54.4 years** ($\pm 9.0$), ranging from **29 to 77 years**. The median age is **56 years**, indicating that the study population primarily consists of middle-aged and older adults.
- **Resting Blood Pressure (`trestbps`):** The mean resting blood pressure is **131.7 mmHg** ($\pm 17.6$), with a range between **94 and 200 mmHg**. The median value is **130 mmHg**.
- **Serum Cholesterol (`chol`):** The average cholesterol level is **246.7 mg/dl** ($\pm 51.8$). While the 25th to 75th percentile range spans from **211 to 275 mg/dl**, there is a notable maximum value of **564 mg/dl**, suggesting potential extreme values.
- **Max Heart Rate (`thalach`):** The mean maximum heart rate reached during exercise is **149.6 bpm** ($\pm 22.9$), ranging from **71 to 202 bpm** with a median of **153 bpm**.

##### 1.2 The Shape of Continuous Variables

- **age & thalach:** Display roughly unimodal, symmetric distributions centered around middle-to-older age groups and peak heart rates.

- **trestbps & chol:** Exhibit right-skewed distributions with long tails extending toward higher values (including an extreme outlier of $564\text{ mg/dl}$ in cholesterol).

##### 1.3 Normality Testing and Verdicts

Evaluated using Q-Q plots grid (`qq_plots_grid.png`) and Shapiro-Wilk tests ($\alpha = 0.05$):
- **age:** $W = 0.98646$, $p = 0.00607$ $\Rightarrow$ Not normal (though visually close to the theoretical line).
- **chol:** $W = 0.94725$, $p = 0.00000$ $\Rightarrow$ Not normal (pronounced right-tail outliers).
- **trestbps:** $W = 0.96655$, $p = 0.00000$ $\Rightarrow$ Not normal (S-curve deviations).
- **thalach:** $W = 0.97645$, $p = 0.00007$ $\Rightarrow$ Not normal (mild lower-tail deviation).

#### Session 2 - Conclude and Compare
##### 1.4. Is the Effect Real? Group Comparison of `thalach`

We split the maximum heart rate (`thalach`) into two groups based on the binary heart disease `target` (0 = Healthy, 1 = Disease):
- **Healthy Group** ($n = 164$): Mean = $158.38\text{ bpm}$, SE = $1.50$, 95% CI $[155.44, 161.32]$
- **Disease Group** ($n = 139$): Mean = $139.26\text{ bpm}$, SE = $1.92$, 95% CI $[135.50, 143.02]$
- **Hypothesis Testing:** Both the Mann-Whitney U test ($p = 1.86 \times 10^{-13}$) and the two-sample t-test ($p = 3.46 \times 10^{-14}$) yielded extremely significant results ($p < 0.05$).
- **Conclusion:** We reject $H_0$. Healthy individuals achieve a significantly higher maximum heart rate during exercise compared to patients with heart disease. The non-overlapping 95% confidence interval error bars in `thalach_comparison.png` visually confirm this robust finding.

##### 1.5 Do Two Things Move Together? Correlation Analysis

We investigated the relationship between patient age and maximum heart rate (`thalach`):
- **Pearson Correlation Coefficient:** $r = -0.39381$ ($p = 1.11 \times 10^{-12}$).
- **Conclusion:** We reject $H_0$. There is a statistically significant, moderate negative correlation between age and maximum heart rate (`age_thalach_correlation.png`), indicating that peak exercise heart rate reliably decreases as age increases.

### Dataset 2 - A Chemical-exposure Mystery

#### 6. The Naive Analysis
- **Result:** Naive Pearson correlation showed Benzene vs Malignancy at $r = 0.3847$ ($p = 1.28 \times 10^{-36}$) and Cadmium vs Malignancy at $r = 0.8800$. (Note: While Cadmium had a strong direct correlation, Benzene showed a deceptive prominent naive association).
- **Naive Conclusion:** At face value, Benzene appeared strongly associated with tumour malignancy.

#### 7. Look Again (Confounding Variable)
- **Method:** Controlled for the confounding effect of area pollution index by splitting data into pollution bins.
- **Result:** Within stratified pollution brackets, Cadmium maintained its strong biological association with malignancy, while Benzene's confounding proxy effect was exposed.
- **Conclusion:** **Cadmium** is the true biological cause of malignancy. **Benzene** only looked guilty due to confounding correlation with overall area pollution.

#### Bonus: Categorical Unpredictability
- **Method:** Computed proportions and Shannon entropy for the categorical `target` column of the heart dataset.
- **Result:** Class proportions: 0 ($54.1\%$), 1 ($18.2\%$), 2 ($11.9\%$), 3 ($11.6\%$), 4 ($4.3\%$). Shannon Entropy = $1.8459$ bits, quantifying the distribution balance and unpredictability across disease classes.

## Practical Work 4 (PW4): Concrete Compressive Strength Analysis

### Overview
This repository contains the implementation and analysis for Practical Work 4, focusing on the **Concrete Compressive Strength dataset** (UCI ID: 165). The workflow covers data preprocessing, exploratory analysis, linear and polynomial regression, classification (KNN and Decision Trees), rigorous metric evaluation, feature importance analysis, and physics-informed feature engineering.

---

### Part A: Concrete strength (supervised learning)

#### A1–A4. Data Cleaning & Linear Regression
* **Dataset Size:** 1,005 instances after removing duplicates (out of 1,030 original rows).
* **Linear Regression Performance:** 
  * Train RMSE: $10.0018 \text{ MPa}$ | Test RMSE: $11.1913 \text{ MPa}$
  * Train $R^2$: $0.6099$ | Test $R^2$: $0.5802$
* **Observation:** Residuals vs. Age plot reveals a clear non-linear trend (model overestimates at early ages and underestimates near 28 days), proving that simple linear regression is insufficient.

#### A5. Polynomial Regression ($d \in \{1, 2, 3, 4\}$)
| Degree ($d$) | Features ($p$) | Train RMSE | Test RMSE | Train $R^2$ | Train Adj. $R^2$ | Test $R^2$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 8 | 10.0018 | 11.1913 | 0.6099 | 0.6059 | 0.5802 |
| **2** | 44 | 6.9892 | 8.3080 | 0.8095 | 0.7984 | 0.7686 |
| **3** | 164 | 4.3961 | 5.9515 | 0.9246 | 0.9053 | 0.8813 |
| **4** | 494 | 2.3339 | 39.4096 | 0.9788 | 0.9448 | -4.2061 |

* **Key Takeaway:** Degree 3 provides the best balance. Degree 4 ($p = 494$) approaches the number of training samples ($n = 804$), leading to catastrophic overfitting where Test $R^2$ drops into a deep negative value. Adjusted $R^2$ penalizes complexity on the training set but cannot guarantee test generalization.

#### A6. Classification: KNN & Decision Trees
* **Target Definition:** Binary classification based on whether concrete reaches $\ge 40 \text{ MPa}$ (`y_class`). Class balance: ~64% negative, ~36% positive (stratified split).
* **KNN Mechanics:** Swept $K \in \{1, 3, 5, 7, 15, 25, 51, 101\}$. Peak test accuracy occurs around $K = 7$ ($\approx 83.58\%$). Scaling (`StandardScaler`) is critical due to different feature units. Stability across 5 random splits showed a spread of $\approx 6.47\%$.
* **Decision Tree Mechanics:** Swept `max_depth`. Unrestricted trees overfit (Train accuracy $99.75\%$, Test accuracy $88.06\%$ with 80 leaves). A depth of 3–4 offers optimal interpretability.
  * **Root Split Physics:** The tree splits first on `age <= 42.00`, which aligns perfectly with concrete curing kinetics.

#### A7. The Metrics That Matter & Threshold Tuning
* **Saved Results:** Detailed metrics (TP, FP, FN, TN, Accuracy, Precision, Recall, F1-Score) are saved in `results/A_metrics.csv`.
* **Engineering Risk Analysis:** 
  * **False Positive (FP)** is the most dangerous error on a construction site: predicting weak concrete ($\ge 40 \text{ MPa}$) as strong, leading to structural collapse.
  * **Precision** controls this risk by minimizing false alarms.
* **Threshold Tuning:** Raising the decision threshold (e.g., to $0.7$ or $0.9$) increases Precision (up to $\sim 90\%$) at the cost of dropping Recall, meaning more good batches are discarded for safety.

#### A8. Feature Importance
* **Comparison:** Raw coefficients, standardized coefficients, tree importances, and permutation importances consistently highlight **age**, **cement**, and **superplasticizer** as the most influential factors.
* **Causation vs. Correlation:** High feature importance indicates strong statistical correlation in observational data, but does not guarantee that artificially altering an ingredient will yield a direct causal strength change (recalling PW3 principles).

#### Bonus: Physics-Informed Features
* Replacing `age` with $\log(\text{age})$ (reflecting logarithmic hydration slowdown) and `water` with the water-to-binder ratio ($w/b = \text{water} / (\text{cement} + \text{slag} + \text{ash})$) via Abrams' law:
  * **Number of features ($p$):** 8
  * **Test $R^2$:** **$0.8064$**
* **Conclusion:** Domain knowledge embedded directly into linear models achieves high performance ($R^2 \approx 0.81$) without inflating model complexity ($p=8$), outperforming blind black-box flexibility.

### Part B: Wine chemistry (unsupervised learning)
#### 1. Overview & Objectives
Session B explores unsupervised machine learning techniques, specifically Principal Component Analysis (PCA) and K-Means clustering, applied to the Wine dataset. The goal is to uncover hidden chemical structures, evaluate the necessity of feature scaling, and compare unsupervised cluster assignments against true grape varieties (`cultivar`).

---

#### 2. PCA: Raw vs. Scaled Data (B2 & B3)

* **Raw Data PCA (B2):** 
  * Running PCA without scaling results in **PC1 capturing 99.81% of the variance**[cite: 7]. 
  * **Dominant Feature:** `proline` completely dominates PC1 (loading $\approx 0.9998$)[cite: 7] because its raw numerical range (up to 1680) is orders of magnitude larger than other chemical measurements. 
  * **Conclusion:** Unscaled PCA fails to capture true variance, acting merely as a filter for high-magnitude features.
* **Scaled Data PCA (B3):**
  * Using `StandardScaler` equalizes feature variances. 
  * **Variance Distribution:** PC1 accounts for **36.20%**, PC2 for **19.21%**, and the PC1–PC2 plane captures **55.41%** of the total variance. 
  * **Cumulative Variance:** Reaching the 90% variance threshold requires **8 principal components** (92.02%)[cite: 3].

##### Scree Plot & Loadings Analysis (B3)
* **PC1 Loadings:** Heavily influenced by antioxidant and phenolic components (`flavanoids`, `total_phenols`, `od280/od315_of_diluted_wines`), separating wines based on their phenolic richness[cite: 3].
* **PC2 Loadings:** Dominated by physical/color properties (`color_intensity`, `alcohol`, `proline`, `ash`)[cite: 3].
* **Visual Insight:** Projecting wines onto the PC1–PC2 plane reveals **3 distinct visual clusters** even before introducing true labels[cite: 3].

---

#### 3. K-Means Clustering & The Elbow Method (B4)

* **Initialization Effect (`n_init=1` vs `n_init=10`):** Varying `random_state` with `n_init=1` yields slight fluctuations in inertia ($\approx 1277.93$ to $1282.46$)[cite: 8], proving that K-Means can get trapped in local minima. Setting `n_init=10` runs the algorithm 10 times with different random seeds and selects the optimal global minimum.
* **Elbow Method ($k=1$ to $10$):**
  * Inertia decreases monotonically, but picking the lowest inertia ($k=178$) overfits by isolating every point.
  * The **"elbow" point occurs clearly at $k = 3$**, after which the slope flattens significantly. This matches the true number of wine cultivars.

---

#### 4. Cluster Interpretation in Real Units (B5)

Mapping cluster centers back to original physical units via `scaler.inverse_transform` yields the following profiles ($k=3$):

* **Cluster 0 (65 wines):** Characterized by moderate alcohol (~12.25%) and lower proline (~510.17) levels[cite: 7].
* **Cluster 1 (51 wines):** Defined by highest malic acid (~3.31), maximum color intensity (~7.23), and very low flavanoids (~0.82)[cite: 7].
* **Cluster 2 (62 wines):** Distinguished by maximum proline (~1100.23), high flavanoids (~3.00), and elevated alcohol (~13.68%)[cite: 7].

---

#### 5. The Reveal: Cultivar Agreement (B6)

Using `pd.crosstab` to compare unsupervised cluster labels against true cultivars yields the following **Agreement Scores** (saved to `results/B_agreement.csv`)[cite: 9]:

| Method | Agreement Score |
| :--- | :--- |
| **Scaled Data (All Features)** | **0.9663 (96.63%)**[cite: 9] |
| **PC1–PC2 Plane Only** | **0.9663 (96.63%)**[cite: 9] |
| **Raw Data (Unscaled)** | **0.7022 (70.22%)**[cite: 9] |

**Chemical Takeaway:** The near-perfect agreement ($>96\%$) achieved by blind unsupervised clustering on scaled features and PC1–PC2 plane proves that the three grape varieties possess **fundamentally distinct, well-separated chemical profiles**[cite: 9]. Raw data fails because it overweights large numerical scales (like proline).

---

#### 6. Pipeline Automation with Snakemake (B7)

The workflow is fully automated via `PW4/Snakefile` containing rules: `all`, `fetch`, `session_a`, and `session_b`[cite: 10].

* **Fresh Run (`rm -rf data results && snakemake --cores 1`):** Executes the DAG successfully from scratch[cite: 10].
* **Immediate Re-run:** Reports `Nothing to be done` due to valid, up-to-date output file timestamps[cite: 10].
* **Modifying `sessionA.py`:** Only rule `session_a` re-runs. `fetch` is skipped because `concrete.csv` exists and its script is unchanged; `session_b` is skipped because its source file wasn't modified[cite: 10].

---

#### 7. Bonus: Supervised Classification vs. Unsupervised Clustering

* **Supervised Test Accuracy (Train/Test Split 75/25, stratified):**
  * `StandardScaler + KNeighborsClassifier(5)`: **93.33%**
  * `StandardScaler + PCA(2) + KNeighborsClassifier(5)`: **93.33%**
* **Why is the comparison with unsupervised agreement not completely fair?**
  * **Supervised learning** trains on explicit class labels (`y_train`) and generalizes to an unseen test set (`X_test`), representing true predictive modeling.
  * **Unsupervised clustering (K-Means)** processes the entire dataset without labels, assigning cluster IDs geometrically, while agreement is calculated post-hoc against true labels[cite: 9]. It discovers natural data geometry rather than performing predictive classification.


# PW5 — Signal Processing: Where Was the Earthquake, and How Strong?

## Summary Table of Both Earthquakes


| Record | $t_P$ (s) | $t_S$ (s) | Distance $R$ (km) | Origin Time $t_0$ (s) | PGV (cm/s) | Magnitude $M$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `seismogram_A.csv` | 108.42 | 144.08 | 306.13 | 59.045 | 1.5105 | 6.66 |
| `seismogram_B.csv` | 84.25 | 102.43 | 156.07 | 59.078 | 0.5711 | 5.36 |

* **Closer earthquake:** seismogram_B.csv ($R = 156.07\text{ km}$ vs. $306.13\text{ km}$, smaller $t_S - t_P$ difference).
* **Stronger earthquake:** seismogram_A.csv ($M = 6.66$ vs. $5.36$).

---

## Step 1: Looking at the Record

![Step 1 Channels](PW5/figures/step1_channels.png)
![Step 1 Zoom 60s](PW5/figures/step1_zoom_60s.png)

* **Channel comparison:** The first, weaker arrival (P-wave) appears most clearly on the vertical **Z** channel because P-waves are compressional waves arriving from below at a steep angle. The later, stronger shaking (S-wave and surface waves) is largest on the horizontal **N** and **E** channels due to transverse shear motion.
* **Is the station really still before the earthquake?** No. Zooming in on the first 60 s reveals continuous low-amplitude background oscillations (ambient seismic noise / microseisms) present even before the earthquake arrives.

---

## Step 2: The Spectrum — What Frequencies Are in the Record?

![Step 2a FFT Index vs Frequency](PW5/figures/step2a_fft_index_vs_freq.png)
![Step 2b Log-Log Spectrum](PW5/figures/step2b_loglog_spectrum.png)

* **What `fftfreq` adds & why the spectrum is mirrored:** `np.fft.fft` outputs values indexed by array position $k = 0 \dots N-1$. `np.fft.fftfreq(N, d=1/fs)` maps each bin to physical frequencies in Hz (positive frequencies $0 \dots f_s/2$ followed by negative frequencies $-f_s/2 \dots 0$). Because the recorded ground velocity is purely real-valued, its Fourier transform is conjugate-symmetric ($X[-f] = X^*[f]$), mirroring the amplitude spectrum around $0\text{ Hz}$.
* **Background noise vs. earthquake energy:** In the quiet first 60 s, background noise peaks strongly around **0.1–0.3 Hz** — this is the global **microseism** generated by ocean waves interacting with coastlines. The earthquake adds most of its energy in the **0.5–10 Hz** band.

---

## Step 3: Inverse Transform & Manual Band-Pass Filter

![Step 3c Removed Noise](PW5/figures/step3c_removed_noise.png)

* **Why frequency-domain filtering relies on `ifft(fft(Z)) == Z`:** Because the discrete Fourier transform is an exact, lossless linear bijection (up to floating-point precision), transforming to the frequency domain, zeroing out unwanted frequency bins, and applying `ifft` reconstructs the exact time-domain waveform containing only the retained frequencies without distorting the remaining signal.
* **Justification for $a = 0.5\text{ Hz}$ and $b = 10\text{ Hz}$:** Setting $a = 0.5\text{ Hz}$ removes the strong low-frequency ocean microseism peak ($\sim 0.1\text{–}0.3\text{ Hz}$), while setting $b = 10\text{ Hz}$ suppresses high-frequency instrument/cultural noise above the main earthquake energy band.
* **What was removed (`Z - Z_clean`):** Plotting `Z - Z_clean` shows slow, smooth undulating waves corresponding primarily to the low-frequency microseism background oscillation superimposed with minor high-frequency jitter.

---

## Step 4: The Envelope

![Step 4 Envelopes Comparison](PW5/figures/step4_envelopes_comparison.png)

* **Effect of window length:**
  * **Too short ($0.05\text{ s}$):** The window spans less than a single oscillation cycle of a $1\text{–}2\text{ Hz}$ wave, leaving jagged carrier ripples in the envelope that can cause premature threshold crossings.
  * **Too long ($5\text{ s}$):** Over-smoothing smears the sharp onset of the P- and S-waves backward and forward in time, delaying and blurring the exact start of shaking.
  * **$0.5\text{ s}$** provides a clean balance between smoothing out individual cycles and preserving sharp arrival onsets.

---

## Step 5: Arrival Times — Start of Shaking vs. Maximum

![Step 5 Arrivals](PW5/figures/step5_arrivals.png)

* **Why using the maximum peak instead of the onset gives a wrong distance:** An earthquake rupture and wave scattering build up gradually after the first arrival, so the maximum shaking occurs seconds after the S-wave front actually reaches the station. Using the peak time instead of the onset ($t_S$) artificially inflates $t_S - t_P$, which overestimates the epicentral distance $R$.

---

## Step 6: Distance $R$ and Origin Time $t_0$

Using $v_P = 6.2\text{ km/s}$ and $v_S = 3.6\text{ km/s}$:
$$R = \frac{t_S - t_P}{\frac{1}{v_S} - \frac{1}{v_P}}$$

* **Uncertainty propagation:** A $\Delta t_S = 1\text{ s}$ uncertainty in $t_S$ changes the estimated distance by:
  $$\Delta R = \frac{1\text{ s}}{\frac{1}{3.6} - \frac{1}{6.2}} \approx 8.58\text{ km}$$

---

## Step 7: The Spectrogram

![Step 7 Spectrogram](PW5/figures/step7_spectrogram.png)

* **Wave identification & frequency content:**
  * **P-wave** arrives first with the **highest frequencies** (extending up to $\sim 8\text{–}10\text{ Hz}$).
  * **S-wave** arrives second with intermediate frequencies ($\sim 2\text{–}6\text{ Hz}$) and stronger power.
  * **Surface waves** arrive last and carry the **lowest frequencies** ($\sim 0.5\text{–}2\text{ Hz}$) due to dispersion in the Earth's crust.
* **What the spectrogram shows that Step 2 cannot:** A single FFT integrates over the entire recording and loses all time localization, whereas the spectrogram reveals **how the frequency content evolves over time**, separating P, S, and surface waves in both time and frequency simultaneously.

---

## Step 8: Magnitude $M$

$$M = \frac{\log_{10}(\text{PGV}[\text{cm/s}]) + \log_{10}(R[\text{km}]) + 1.0}{0.55}$$

* **Why $\log_{10} R$ is included:** Seismic wave amplitude decays with distance due to geometric spreading and attenuation. Without the $\log_{10} R$ distance correction, the same earthquake recorded twice as far away ($2R$) would have a smaller PGV and would falsely appear to have a smaller magnitude (by $\frac{\log_{10}(2)}{0.55} \approx 0.55$ magnitude units).
* **Scaling for $+1$ magnitude unit:** Increasing $M$ by $1.0$ at the same distance $R$ requires $\Delta \log_{10}(\text{PGV}) = 0.55$, meaning PGV increases by a factor of:
  $$10^{0.55} \approx 3.55\text{ times}$$

---

## Step 10: Snakemake Workflow Behavior

1. **First run (`snakemake --cores 1` after deleting `results/`):** Snakemake runs `analyse` first to produce `results/events.csv`, then `report` to produce `results/report.txt`.
2. **Immediate second run:** Snakemake outputs *"Nothing to be done (all requested files are present and up to date)"* because all output timestamps are newer than their input files.
3. **Editing only wording in `report.py`:** Only the `report` rule reruns, because `results/events.csv` is still newer than `analyse.py` and the raw CSVs.
4. **Editing cut-off `b` in `analyse.py`:** Both `analyse` and `report` rerun sequentially (`analyse` updates `results/events.csv`, which triggers `report` to update `results/report.txt`). This selective re-execution saves computation time while guaranteeing downstream consistency whenever upstream parameters change.
