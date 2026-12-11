# Multimodal

[Chinese Version](#zh-original)

**Table of Contents**

- [Images](#en-image)
  - [Feature Extraction](#en-image-a3)
  - [Alignment and Common Scale Estimation](#en-image-a6)
  - [Similarity Computation](#en-image-a7)
  - [Combining Similarities into a Support Matrix](#en-image-a9)
  - [Selecting the Final Trustworthy Result Using Historical Reputation](#en-image-a10)
  - [Building Consensus and Measuring Source Agreement](#en-image-a11)
  - [Updating Source Reputation](#en-image-a12)
- [Audio](#en-audio)
  - [Preprocessing](#en-audio-a2)
  - [Feature Extraction](#en-audio-a3)
  - [Alignment and Common Scale Estimation](#en-audio-a6)
  - [Similarity Computation](#en-audio-a7)
  - [Combining Similarities into a Support Matrix](#en-audio-a9)
  - [Selecting the Final Trustworthy Result Using Historical Reputation](#en-audio-a10)
  - [Building Consensus and Measuring Source Agreement](#en-audio-a11)
  - [Updating Source Reputation](#en-audio-a12)
- [Video](#en-video)
  - [Preprocessing](#en-video-a2)
  - [Feature Extraction](#en-video-a3)
  - [Alignment and Common Scale Estimation](#en-video-a6)
  - [Similarity Computation](#en-video-a7)
  - [Combining Similarities into a Support Matrix](#en-video-a9)
  - [Selecting the Final Trustworthy Result Using Historical Reputation](#en-video-a10)
  - [Building Consensus and Measuring Source Agreement](#en-video-a11)
  - [Updating Source Reputation](#en-video-a12)
- [Dataset Construction](#en-dataset)
  - [1. Constructing Reference Samples and Generating Honest Variants](#en-dataset-reference)
  - [2. Contaminated Datasets](#en-dataset-pollution)
- [Experiments and Results](#en-experiment)
  - [Experimental Setup](#en-experiment-setup)
  - [Baselines](#en-experiment-baseline)
  - [Evaluation Metrics](#en-experiment-metrics)
  - [Experimental Results](#en-experiment-results)

<a id="en-image" name="en-image"></a>

# Images

<a id="en-image-a3" name="en-image-a3"></a>

## Feature Extraction

### 1. Extracting a Global Visual Embedding

Convert the image $I_i$ from source $i$ to RGB and pass it to the CLIP image encoder. Then apply $L_2$ normalization to the visual embedding of each image.

$$
z_i=f_{\mathrm{CLIP}}(I_i),
\qquad \hat z_i=\frac{z_i}{\lVert z_i\rVert_2+\varepsilon}.
$$

### 2. Extracting the Numerical Series

Use PP-Chart2Table to extract the data from the chart as a list, as shown below.

<img src="multimodal-examples/chart2table-output.png" alt="Example PP-Chart2Table output with dates and temperatures from November 1 to 8, 2026" width="320">

Next, parse the text table produced by PP-Chart2Table using rules that extract the horizontal axis type, the coordinates of the axis labels, and the units of the numerical values. This provides the structure needed to align charts, interpolate where needed, and compute similarity.

<a id="en-image-a6" name="en-image-a6"></a>

## Alignment and Common Scale Estimation

### 1. Aligning and Interpolating Multiple Charts

First, construct a common horizontal axis for images of the same object.

For temporal and continuous numerical axes, form a common grid from the union of coordinates contributed by the candidates. By default, each image contributes at most 32 grid sampling points. Linearly interpolate each candidate within its own valid observation range and leave values outside that range missing. For categorical axes, align categories by name, such as apples and bananas. Leave a missing value where an image lacks a category.

**Example**

- Chart A covers November 1, 2, 3, and 4.
- Chart B covers November 1, 3, and 4.
- Chart C covers November 1, 2, 3, and 4.
- The common dates are November 1, 2, 3, and 4.

The aligned values are shown below.

<img src="multimodal-examples/chart-axis-alignment.png" alt="Common horizontal-axis alignment of Charts A, B, and C, showing values for November 1 to 3" width="380">

- Chart A gives $(10,11,12)$.
- Chart B gives $(10.1,11.1,12.1)$. The value $11.1$ for November 2 is obtained by linearly interpolating between the values for November 1 and 3.
- Chart C gives $(13,12,11)$.

### 2. Estimating Common Scales

Let $e$ denote the batch, $i,j$ the sources (agents), and $o$ the object. The scale estimates below use the reputation $r_i^{(e)}$ at the start of the batch.

$\operatorname{WM}_{r^{(e)}}$ denotes the weighted median using pre-batch reputation as the weight. $Q_p$ denotes the $p$-quantile.

Let $\tilde x_{i,k}$ be the value at aligned position $k$ for source $i$. Each source first proposes a scale $R_{i,X}$ for its image, computed as the difference between the 90th and 10th percentiles of its valid values.

$$
R_{i,X}=Q_{0.90}\bigl(\{x^{(X)}_{i,k}\}_{k\text{ valid}}\bigr)
-Q_{0.10}\bigl(\{x^{(X)}_{i,k}\}_{k\text{ valid}}\bigr),
\qquad X\in\{N,T\}.
$$

Aggregate the ranges of variation from the sources in the current batch into a common tolerance for subsequent similarity calculations.

$$
\begin{aligned}
m_X&=\operatorname{WM}_{r^{(e)}}\bigl(\{R_{i,X}\}_{i\text{ valid}}\bigr),\\
s_X&=\begin{cases}
m_X,&m_X>0,\\
1,&m_X=0\ \text{or no valid scale proposal exists}.
\end{cases}
\end{aligned}
$$

Here, $N$ denotes numerical features and $T$ denotes trend features. For the proposed numerical scale $R_{i,N}$, compute the percentile difference over the valid aligned values from source $i$. For the proposed trend scale $R_{i,T}$, use the differences between adjacent points on the common grid when the horizontal axis is ordered and both endpoints are valid. For a categorical axis, compute the percentile difference over the valid values in that group. Aggregate the sources' within-batch ranges into a median $m_X$ weighted by pre-batch reputation. When $m_X>0$, use it as the common tolerance $s_X$. When $m_X=0$ or no valid scale proposal exists, set $s_X=1$. This avoids a zero denominator in the similarity formula and leaves the error unchanged when divided by the scale.

### 3. Computing Numerical Coverage

Let $\mathcal K_i$ be the set of valid numerical cells for source $i$. Compute coverage as follows.

$$
q_{ij}=\frac{|\mathcal K_i\cap\mathcal K_j|}{|\mathcal K_i\cup\mathcal K_j|}.
$$

Set $q_{ij}=0$ if the union is empty. The coverage factor reduces numerical and structural support for candidates that cover only some dates or categories.

<a id="en-image-a7" name="en-image-a7"></a>

## Similarity Computation

The three similarity components measure different aspects of agreement. Visual similarity compares representations of the overall appearance. Numerical similarity measures how close the values are at matching positions. Trend similarity measures how closely the values change.

Compute visual, numerical, and trend similarity separately.

### Visual Similarity

Take the inner product of the normalized vectors and clip it to $[0,1]$.

$$
V_{ij}=\operatorname{clip}(\hat z_i^\top\hat z_j,0,1).
$$

### Numerical Similarity

Compare standardized residuals over cells that are valid for both candidates, then multiply by numerical coverage.

$$
N_{ij}=q_{ij}\exp\left[
-\frac12\operatorname{mean}_{k\in\mathcal K_i\cap\mathcal K_j}
\left(\frac{\tilde x_{i,k}-\tilde x_{j,k}}{s_N}\right)^2
\right].
$$

### Trend Similarity

For an ordered horizontal axis, identify positions that are valid in both charts. For each chart, compute the change between consecutive points among these positions. Let $k\in\mathcal I_{ij}$ index the intervals formed by these point pairs. Compare the changes $\Delta\tilde x_{i,k}$ and $\Delta\tilde x_{j,k}$ across the two charts.
Compute trend similarity as follows.

$$
T_{ij}=q_{ij}\exp\left[
-\frac12\operatorname{mean}_{k\in\mathcal I_{ij}}
\left(\frac{\Delta\tilde x_{i,k}-\Delta\tilde x_{j,k}}{s_T}\right)^2
\right].
$$

(For a categorical axis, form all pairs of categories shared by the two charts. For each pair, compare the difference between the category values in one chart with the corresponding difference in the other chart to measure trend discrepancy.)

<a id="en-image-a9" name="en-image-a9"></a>

## Combining Similarities into a Support Matrix

The support matrix $A$ is symmetric. Each $A_{ij}$ represents mutual support between candidates $i$ and $j$, with $A_{ii}=0$ on the diagonal.

Combine the three components of the image support matrix with the following weights.

$$
A^{\mathrm{img}}_{ij}=0.1V_{ij}+0.5N_{ij}+0.4T_{ij},\qquad i\ne j.
$$

<a id="en-image-a10" name="en-image-a10"></a>

## Selecting the Final Trustworthy Result Using Historical Reputation

All three modalities use the same candidate selection rule.

**Initial historical reputation.** Each source uses the same pre-batch reputation across modalities within a batch. For a new source, the default initial state is $\alpha_i^{(0)}=\beta_i^{(0)}=1$, which gives an initial reputation of $0.5$.

$$
r_i^{(e)}=\frac{\alpha_i^{(e)}}{\alpha_i^{(e)}+\beta_i^{(e)}}.
$$

**Reputation-weighted candidate selection.** For each candidate $i$ for the same object, average its support scores using the other sources' pre-batch reputations as weights.

$$
Q_i=\frac{\sum_{j\ne i}r_j^{(e)}A_{ij}}{\sum_{j\ne i}r_j^{(e)}},
\qquad i^\star=\arg\max_i Q_i.
$$

Return the original image with the highest score. Break ties by choosing the source with the higher pre-batch reputation, then use a stable ordering for any remaining ties. If there is only one valid candidate, return the original file and skip agreement scoring for that object in this modality.

<a id="en-image-a11" name="en-image-a11"></a>

## Building Consensus and Measuring Source Agreement

After selection, the system evaluates each source's performance on the object as evidence for later reputation updates. Visual agreement uses the selected image as its reference. Numerical and trend agreement use a consensus built from multiple sources.

### 1. Building the Consensus

At each position on the common horizontal axis where at least two sources provide valid values, compute the median weighted by pre-batch reputation to obtain a consensus value. Then compute changes between consensus values to obtain the consensus trend.

$$
\hat x_k=\operatorname{WM}_{r^{(e)}}\bigl(\{\tilde x_{i,k}\}_{i\text{ valid at }k}\bigr),
\qquad \Delta\hat x_k=\hat x_{k+1}-\hat x_k.
$$

### 2. Computing Agreement

- Visual agreement $v_i$ compares the source image with the selected image and equals $V_{i,i^\star}$.
- Numerical agreement $n_i$ compares the source values with the consensus values.
- Trend agreement $t_i$ compares the changes reported by the source with the consensus changes.

### 3. Computing Overall Image Agreement

Compute image agreement using the weights of the visual, numerical, and trend components.

$$
c_{i,o}^{\mathrm{img}}=0.1v_i+0.5n_i+0.4t_i.
$$


<a id="en-image-a12" name="en-image-a12"></a>

## Updating Source Reputation

Image agreement contributes evidence about a source on that object to the end-of-batch update. If the same source also submitted audio or video for that object, the program first combines the available scores into one object-level score, then computes the source's batch score. Each object counts once in the batch average, even if it has more available modalities.

All three modalities use the same reputation update rule.

**Average across the available modalities for each object.** For each source $i$, first average the agreement scores across all available modalities for the same object $o$. Let $\mathcal M_{i,o}$ be the set of modalities for which the source has a valid score on that object, and let $\mathcal O_i$ be the set of objects for which the source has at least one valid score in the batch.

$$
c_{i,o}=\frac1{|\mathcal M_{i,o}|}\sum_{m\in\mathcal M_{i,o}}c^m_{i,o}.
$$

**Average across the objects with valid scores in the current batch.**

$$
c_i=\frac1{|\mathcal O_i|}\sum_{o\in\mathcal O_i}c_{i,o}.
$$


**Update reputation once per batch.** At the end of the batch, update the Beta state using $c_i$, with a default step size of $\eta=1$. Skip the update for sources without a valid agreement score in that batch.

$$
\begin{aligned}
\alpha_i^{(e+1)}&=\alpha_i^{(e)}+\eta c_i,\\
\beta_i^{(e+1)}&=\beta_i^{(e)}+\eta(1-c_i),\\
r_i^{(e+1)}&=\frac{\alpha_i^{(e+1)}}{\alpha_i^{(e+1)}+\beta_i^{(e+1)}}.
\end{aligned}
$$

Use the updated reputations for common scale estimation, candidate voting, and consensus construction in the next batch.

<a id="en-audio" name="en-audio"></a>

# Audio Modality

<a id="en-audio-a2" name="en-audio-a2"></a>

## Preprocessing

### 1. Standardizing the Sampling Rate

In batch $e$, let $x_i[n]$ denote the candidate audio, with $i=1,\ldots,N$. Here, $i$ denotes the source, $n$ denotes the sample index, and $N$ is the number of candidates. Each source report corresponds to a mono audio recording. For multichannel audio, first average across channels, then resample to $16{,}000\ \mathrm{Hz}$ if needed.

### 2. Removing the DC Component and Normalizing Global Gain

Let $N_i$ be the number of samples from source $i$. First subtract the mean of the entire recording to remove the DC component.

$$
x_i^{(0)}[n]=x_i[n]-\frac1{N_i}\sum_{m=0}^{N_i-1}x_i[m].
$$

Then scale the root-mean-square (RMS) amplitude of the entire recording to the common target $a_0=0.1$.

$$
\tilde x_i[n]=a_0\frac{x_i^{(0)}[n]}
{\sqrt{\frac1{N_i}\sum_{m=0}^{N_i-1}(x_i^{(0)}[m])^2}+\varepsilon}.
$$

This lets recordings from different sources be compared at similar overall amplitudes and reduces differences due to recording equipment settings.

<a id="en-audio-a3" name="en-audio-a3"></a>

## Feature Extraction

The algorithm uses both an acoustic representation of the entire recording and time-resolved spectral representations. The pooled BEATs output supports comparisons of global acoustic features, while the long-window spectrum retains band energy at each time step. Spectral differences at two time lags and short-window onset strength describe how the energy changes over time. These representations feed the global acoustic, spectral-value, and temporal-structure similarity components.

### 1. Global Acoustic Embedding

Pass the preprocessed audio through the pretrained BEATs iter3+ (AS2M) encoder to obtain token representations.

$$
\mathbf H_i=\operatorname{BEATs}(\tilde x_i)\in\mathbb R^{K_i\times d}.
$$

Let $\mathcal V_i$ be the set of valid token indices and $K_i$ the number of output tokens. Apply mean pooling over the valid tokens.

$$
\bar{\mathbf h}_i=\frac{1}{|\mathcal V_i|}\sum_{k\in\mathcal V_i}\mathbf H_i[k].
$$

Then apply $L_2$ normalization to the mean vector.

$$
\mathbf e_i=\frac{\bar{\mathbf h}_i}{\lVert\bar{\mathbf h}_i\rVert_2+\varepsilon}.
$$

### 2. Spectral Feature Matrix

Convert the sequence of audio samples into a matrix of energy values by time frame and frequency band. Use the parameters below.

- **STFT window length.** $W=1024$ samples, corresponding to 64 ms per frame.
- **Hop size.** $H=160$ samples, corresponding to 10 ms. Move the start forward by 160 samples to obtain the next frame.
- **Hann window.** $w[n]$ assigns greater weight to samples near the center of the frame and lower weight near the ends. This tapers the edges smoothly toward zero and reduces the effect of boundary discontinuities on spectral analysis.
- **Number of Mel bands.** $B=128$.

The short-time Fourier transform (STFT) analyzes the frequency content of each frame. $X_i(t,k)$ is the complex coefficient at frequency bin $k$ in frame $t$ of source $i$ and contains both magnitude and phase.

$$
X_i(t,k)=\sum_{n=0}^{W-1}\tilde x_i[tH+n]w[n]\exp\left(-\frac{\mathrm{i}\,2\pi kn}{W}\right).
$$

Sum the power at the relevant frequency bins using the weight $M_b(k)$ of Mel band $b$ at bin $k$. This gives the energy in band $b$ of frame $t$.

$$
P_i(t,b)=\sum_kM_b(k)|X_i(t,k)|^2.
$$

Energy levels can vary widely across bands. The logarithm compresses the dynamic range and makes relative changes easier to compare.

$$
L_i(t,b)=10\log_{10}\bigl(P_i(t,b)+\varepsilon_P\bigr).
$$

In the resulting real-valued matrix $\mathbf L_i$, each row corresponds to a time frame and each column to one of the 128 frequency bands.

**Example**


<img src="multimodal-examples/audio-log-mel-example.png" alt="Example 128-band log spectrum in Excel, showing frame indices, start times, and readings for selected bands" width="700">


### 3. Temporal Structure

#### A. Spectral Differences at Multiple Time Lags

This component measures how much the energy in each frequency band rises or falls over a time interval. Apply a three-frame moving average along the time axis of $\mathbf L_i$ to obtain a smoother $\overline{\mathbf L}_i$ and reduce small frame-to-frame fluctuations.

$$
\bar L_i(t,b)=\frac{L_i(t-1,b)+L_i(t,b)+L_i(t+1,b)}3.
$$

Next, compute the spectral differences at lags of 5 and 20 frames to obtain $\mathbf D_i^{(5)}$ and $\mathbf D_i^{(20)}$. These differences correspond to changes over 50 ms and 200 ms, respectively. They capture changes over shorter and longer timescales, such as the start or end of a mechanical sound or a change in a periodic process.

$$
D_i^{(h)}(t,b)=\bar L_i(t+h,b)-\bar L_i(t,b),\quad h\in\{5,20\}.
$$

**Example table layout for $D^{(5)}$ and $D^{(20)}$**

<img src="multimodal-examples/audio-spectral-difference-example.png" alt="Spectral difference table for a five-frame lag, showing the starting frame, comparison frame, and the change in each frequency band" width="600">

#### B. Short-Window Onset Strength

This component measures how much the energy in each band increases from the previous frame. Use a 512-sample Hann window, a 160-sample hop, and 64 Mel bands to obtain the short-window log spectrum $L_i^{\mathrm{short}}$. Set negative changes to zero in each band, then average the resulting changes across bands. This yields one scalar per frame, which can indicate when valves open or close, when slide rails move, or when impacts occur.

$$
O_i(t)=\frac1{64}\sum_{b=1}^{64}
\max\bigl(0,L_i^{\mathrm{short}}(t,b)-L_i^{\mathrm{short}}(t-1,b)\bigr).
$$

The complete audio feature set is given below.

$$
\mathcal F_i=\{\mathbf e_i,\mathbf L_i,\mathbf D_i^{(5)},\mathbf D_i^{(20)},\mathbf O_i\}.
$$

<a id="en-audio-a6" name="en-audio-a6"></a>

## Alignment and Common Scale Estimation

### 1. Bounded Temporal Alignment

Let $e$ denote the batch, $i,j$ the sources (agents), and $o$ the object. The scale estimates below use the reputation $r_i^{(e)}$ at the start of the batch.

Search over $\mathcal D=\{-5,-4,\ldots,5\}$ in steps of 10 ms, allowing offsets of up to $\pm50\ \mathrm{ms}$. For each pair of candidates, choose the offset that minimizes the mean squared error of the long-window spectra in the overlapping region. $\Omega_{ij}(\delta)$ is the set of time and frequency-band cells valid for both candidates at offset $\delta$, and the denominator $|\Omega_{ij}(\delta)|$ is the number of these cells. Use the selected offset for all four feature sequences.

$$
\delta^\star_{ij}=
\arg\min_{\substack{\delta\in\mathcal D\\|\Omega_{ij}(\delta)|>0}}
\frac{\sum_{(t,b)\in\Omega_{ij}(\delta)}[L_i(t,b)-L_j(t+\delta,b)]^2}
{|\Omega_{ij}(\delta)|}.
$$

### 2. Estimating Common Scales

$\operatorname{WM}_{r^{(e)}}$ denotes the weighted median using pre-batch reputation as the weight. $Q_p$ denotes the $p$-quantile.

Each recording provides a range of variation for each feature dimension. For a given feature $X\in\{L,D^{(5)},D^{(20)},O\}$ and column $b$, compute the difference between the 90th and 10th percentiles over the valid time positions of the recording. Each source thus proposes a scale for each audio band. For the spectrum and spectral differences, column $b$ corresponds to Mel band $b$. Short-window onset strength $O$ has only one column, with $b=1$. The percentile difference measures the range over which the column values vary for most of the recording. Take the median of these ranges across sources in the current batch, weighted by pre-batch reputation, to obtain a common tolerance.

$$
\begin{aligned}
R_{i,X,b}&=Q_{0.90}\bigl(\{X_i(t,b)\}_{t\text{ valid}}\bigr)
-Q_{0.10}\bigl(\{X_i(t,b)\}_{t\text{ valid}}\bigr),\\
m_{X,b}&=\operatorname{WM}_{r^{(e)}}\bigl(\{R_{i,X,b}\}_{i\text{ valid}}\bigr),\\
s_{X,b}&=\begin{cases}m_{X,b},&m_{X,b}>0,\\1,&m_{X,b}=0.\end{cases}
\end{aligned}
$$


### 3. Computing Overlap Coverage

Let $\mathcal U_i$ and $\mathcal U_j$ be the sets of valid time frames in the long-window spectra. $\mathcal U_j-\delta^\star_{ij}$ shifts the latter set onto the time axis of source $i$. All four feature sequences share this coverage factor.

$$
q_{ij}=\frac{|\mathcal U_i\cap(\mathcal U_j-\delta^\star_{ij})|}
{|\mathcal U_i\cup(\mathcal U_j-\delta^\star_{ij})|}.
$$

<a id="en-audio-a7" name="en-audio-a7"></a>

## Similarity Computation

The global acoustic component measures how closely the encoded representations of two recordings match. The spectral-value and temporal-structure components compare the aligned content, focusing on band energy and changes in energy, respectively. Both sequence comparisons account for the overall average difference and for segments with large local discrepancies, allowing even brief differences to affect candidate support.

Compute global acoustic similarity, spectral-value similarity, and temporal-structure similarity separately.

### Global Acoustic Similarity

Take the inner product of the normalized BEATs embeddings and clip it to $[0,1]$.

$$
E_{ij}=\operatorname{clip}(\mathbf e_i^\top\mathbf e_j,0,1).
$$

### Spectral-Value Similarity

**Compute the standardized per-frame error.**

For each feature sequence $X$, compute the standardized error at each jointly valid frame. Let $d_X$ be the dimensionality of the feature. The long-window spectrum and both spectral difference sequences have 128 dimensions, while onset strength $O$ has one.

$$
u^X_{ij}(t)=\frac1{d_X}\sum_{b=1}^{d_X}
\left(\frac{X_i(t,b)-X_j(t+\delta^\star_{ij},b)}{s_{X,b}}\right)^2.
$$

Repeat the calculation for each frame to obtain the error curve $[u^X_{ij}(0),u^X_{ij}(1),u^X_{ij}(2),\ldots]$.

**Aggregate the per-frame errors into a recording-level error.**

Contamination can be confined to a brief interval. For example, half a second of a ten-second recording might be replaced. Averaging over all frames can dilute discrepancies in such a short segment when most frames are similar. The method therefore retains both the average difference over the entire overlap and local segments with larger discrepancies.

Divide the error curve over the overlapping interval into 0.5-second segments, each with 50 frame positions. If the last segment has fewer than 50 positions and a preceding segment exists, merge it into the preceding segment. Let $\mathcal T_g$ be the set of valid frames in the $g$th nonempty segment, with $n_g=|\mathcal T_g|$.

$$
v_g=\frac1{n_g}\sum_{t\in\mathcal T_g}u^X_{ij}(t).
$$

- **Global error** averages the segment means weighted by the number of valid frames per segment.
- **Local error** averages the means of the $\lceil\rho G\rceil$ nonempty segments with the largest errors. Here, $G$ is the number of nonempty segments, and $\operatorname{TopMean}_\rho$ denotes this operation.

The two components receive equal weight, capturing overall differences while giving more weight to pronounced local discrepancies.

$$
d_X(i,j)=(1-\lambda_{\mathrm{loc}})\frac{\sum_{g=1}^G n_gv_g}{\sum_{g=1}^G n_g}
+\lambda_{\mathrm{loc}}\operatorname{TopMean}_\rho(v_1,\ldots,v_G),
\qquad \lambda_{\mathrm{loc}}=0.5,\quad \rho=0.2.
$$

**Convert error to similarity.**

Apply the procedure separately to $L$, $D^{(5)}$, $D^{(20)}$, and $O$ to obtain $G_L$, $G_{D^{(5)}}$, $G_{D^{(20)}}$, and $G_O$. Set the similarity of any sequence with no jointly valid frames to $0$.

$$
G_X(i,j)=q_{ij}\exp\left(-\frac{d_X(i,j)}2\right).
$$

Use the long-window spectral similarity as the spectral-value similarity.

$$
F_{ij}=G_L(i,j).
$$

### Temporal-Structure Similarity

Temporal-structure similarity is the mean of the similarities for the two spectral difference sequences and onset strength.

$$
T_{ij}=\frac{G_{D^{(5)}}(i,j)+G_{D^{(20)}}(i,j)+G_O(i,j)}3.
$$

<a id="en-audio-a9" name="en-audio-a9"></a>

## Combining Similarities into a Support Matrix

The support matrix $A$ is symmetric. Each $A_{ij}$ represents mutual support between candidates $i$ and $j$, with $A_{ii}=0$ on the diagonal.

$$
A^{\mathrm{audio}}_{ij}=0.3E_{ij}+0.4F_{ij}+0.3T_{ij},\qquad i\ne j.
$$

<a id="en-audio-a10" name="en-audio-a10"></a>

## Selecting the Final Trustworthy Result Using Historical Reputation

[Use the same selection rule as for images](#en-image-a10).

<a id="en-audio-a11" name="en-audio-a11"></a>

## Building Consensus and Measuring Source Agreement

### 1. Building the Consensus

Use the selected recording's time axis as the reference and align the other candidates using the offsets already computed. At each time and feature-dimension cell with at least two valid sources, compute the median weighted by pre-batch reputation. This gives $\widehat{\mathbf L}$, $\widehat{\mathbf D}^{(5)}$, $\widehat{\mathbf D}^{(20)}$, and $\widehat{\mathbf O}$.

### 2. Computing Agreement

- Global acoustic agreement $c^E_{i,o}$ compares the source embedding $\mathbf e_i$ with the embedding $\mathbf e_{i^\star}$ of the selected audio.
- Spectral-value agreement $c^F_{i,o}$ compares $\mathbf L_i$ with $\widehat{\mathbf L}$.
- Temporal-structure agreement $c^T_{i,o}$ compares the two spectral difference sequences and onset strength with their respective consensus features, then averages the resulting scores.

Sequence comparisons use the same scales and global and local error aggregation as the current batch calculations. Recompute coverage for each source and the consensus.

### 3. Computing Overall Audio Agreement

Compute audio agreement using the weights of the global acoustic, spectral-value, and temporal-structure components.

$$
c_{i,o}^{\mathrm{audio}}=0.3c^E_{i,o}+0.4c^F_{i,o}+0.3c^T_{i,o}.
$$

<a id="en-audio-a12" name="en-audio-a12"></a>

## Updating Source Reputation

[Use the same reputation update rule as for images](#en-image-a12).

<a id="en-video" name="en-video"></a>

# Video Modality

<a id="en-video-a2" name="en-video-a2"></a>

## Preprocessing

**Convert the original frames to grayscale.** Convert each original frame to a $256\times256$ grayscale image, then divide the pixel values by 255 to obtain the processed grayscale image $J_{i,m}$ for original frame $m$.

<a id="en-video-a3" name="en-video-a3"></a>

## Feature Extraction

The video features describe both the local content of each sampled frame and how the image changes over time. The local frame features include local brightness and grayscale differences in two directions, preserving spatial patterns and edge variations across the frame. Temporal change features are computed by taking differences between adjacent sampling times and capture how this local content changes.

### 1. Local Frame Features $F$

**Extract local features.** Compute the horizontal and vertical grayscale differences on each $256\times256$ grayscale frame and retain their signs. Pad the horizontal forward differences with zeros at the right boundary and the vertical forward differences with zeros at the bottom boundary. Then average each nonoverlapping $4\times4$ block separately in the grayscale image, the horizontal difference image, and the vertical difference image. Denote block averaging by $P$. It yields three $64\times64$ feature maps for brightness, horizontal grayscale differences, and vertical grayscale differences. Flatten and concatenate the three \(64\times64\) maps to obtain a \(12288\)-dimensional vector. The feature vector of each original frame is paired with its relative timestamp.

$$
F^{\mathrm{orig}}_{i,m}
=\bigl[P(J_{i,m}),\,P(\partial_x J_{i,m}),\,P(\partial_y J_{i,m})\bigr],
\qquad D=3\times64\times64=12288.
$$

- $i$ is the candidate source index, and $m$ is the original frame index.

**Decode the video and construct the original frame time axis.** The video module selects an original MP4 from the candidate clips for the same object. The candidates may have different frame rates or uneven frame intervals, so the algorithm constructs a relative time axis from the actual presentation time of each frame. FFmpeg decodes the first video stream of each candidate and reads the presentation timestamps (PTS) and time base of the original frames. Sort and deduplicate by timestamp, multiply each PTS by the time base to convert it to seconds, and subtract the time of the first frame. This gives each candidate a relative time axis starting at zero seconds.

$$
t_{i,m}=(\mathrm{PTS}_{i,m}-\mathrm{PTS}_{i,0})\,\mathrm{time\_base}_i.
$$

- $t_{i,m}$ is the time of frame $m$ relative to the first frame, in seconds.


**Determine common sampling times.** After extracting the original frame features from the valid candidates for the same object, compute each candidate's typical frame interval. Take the median of these intervals weighted by the sources' pre-batch reputations to obtain the common sampling interval. This puts the frame features at comparable times.

$$
d_i=\operatorname{median}_m(t_{i,m+1}-t_{i,m}),
\qquad
\Delta=\operatorname{WM}_{r^{(e)}}\bigl(\{d_i\}_i\bigr),
\qquad u_k=k\Delta.
$$

- $d_i$ is the typical frame interval for candidate $i$, computed as the median over valid, positive frame intervals.
- $r_i^{(e)}$ is the source's pre-batch reputation.
- $k$ is the common grid sample index and $u_k$ is its time. Each candidate uses grid points from $k=0$ through the last point at or before its final frame, giving it $M_i$ sampling points.

**Resample features at the common sampling times.** If $u_k$ coincides with the time of an original frame, use that frame's features directly. If it lies between two adjacent frames, interpolate their features linearly in time to obtain $F_{i,k}$. When the interval between two original frames exceeds $2.5d_i$, mark sampling points inside the interval as missing. Points that coincide with the endpoints remain valid.

$$
F_{i,k}=(1-\lambda)F^{\mathrm{orig}}_{i,m}+\lambda F^{\mathrm{orig}}_{i,m+1},
\qquad
\lambda=\frac{u_k-t_{i,m}}{t_{i,m+1}-t_{i,m}}.
$$

### 2. Temporal Change Features $H$

Within each video, subtract the three feature maps of the earlier frame from those of the next frame and divide by the common sampling interval $\Delta$. Keep positions involving missing frames marked as missing.

$$
H_{i,k}=\frac{F_{i,k+1}-F_{i,k}}{\Delta}.
$$

<a id="en-video-a6" name="en-video-a6"></a>

## Alignment and Common Scale Estimation

### 1. Bounded Temporal Alignment

Let $e$ denote the batch, $i,j$ the sources (agents), and $o$ the object. The scale estimates below use the reputation $r_i^{(e)}$ at the start of the batch.

On the common grid, test 11 offsets, $-5,-4,-3,-2,-1,0,1,2,3,4,5$, in steps of $\Delta$. Denote the offset set by $\mathcal D$. Select the offset with the lowest mean local frame error. $\Omega^F_{ij}(\delta)$ is the set of times and local feature cells that can be compared at offset $\delta$. The index $a$ runs over the 12288 dimensions of the three flattened feature maps. Use the selected offset for both $F$ and $H$.

$$
\delta^\star_{ij}
=\arg\min_{\substack{\delta\in\mathcal D\\|\Omega^F_{ij}(\delta)|>0}}
\frac{\sum_{(k,a)\in\Omega^F_{ij}(\delta)}
(F_{i,k,a}-F_{j,k+\delta,a})^2}
{|\Omega^F_{ij}(\delta)|}.
$$

### 2. Estimating Common Scales

$\operatorname{WM}_{r^{(e)}}$ denotes the weighted median using pre-batch reputation as the weight. $Q_p$ denotes the $p$-quantile.

For a given feature $X\in\{F,H\}$ and local feature dimension $a$, compute the difference between the 90th and 10th percentiles over each source's valid sampling times. Take the median of these percentile spans over all dimensions to obtain the source's range of variation $R_{i,X}$. Each source thus proposes one scale per video for each feature. Then take the reputation-weighted median over valid sources for the same object to obtain a common tolerance shared by all sources.

$$
\begin{aligned}
R_{i,X}&=\operatorname{median}_a\left[
Q_{0.90}\bigl(\{X_{i,k,a}\}_{k\text{ valid}}\bigr)
-Q_{0.10}\bigl(\{X_{i,k,a}\}_{k\text{ valid}}\bigr)\right],\\
m_X&=\operatorname{WM}_{r^{(e)}}\bigl(\{R_{i,X}\}_{i\text{ valid}}\bigr),\\
s_X&=\begin{cases}m_X,&m_X>0,\\1,&m_X=0.\end{cases}
\end{aligned}
$$


### 3. Computing Overlap Coverage

Let $\mathcal K_i^F$ and $\mathcal K_j^F$ be the valid frame positions for the two candidates. Coverage is the intersection over union of the aligned frame positions and is shared by $F$ and $H$.

$$
q_{ij}=\frac{|\mathcal K_i^F\cap(\mathcal K_j^F-\delta^\star_{ij})|}
{|\mathcal K_i^F\cup(\mathcal K_j^F-\delta^\star_{ij})|}.
$$

<a id="en-video-a7" name="en-video-a7"></a>

## Similarity Computation

Compute local frame similarity and temporal change similarity separately.

**Compute the per-frame errors for both components.** After aligning the candidates at the selected offset $\delta^\star_{ij}$, compute the standardized per-frame errors for $F$ and $H$ separately at each jointly valid time.

$$
u^X_{ij}(k)=\frac1D\sum_{a=1}^D
\left(\frac{X_{i,k,a}-X_{j,k+\delta^\star_{ij},a}}{s_X}\right)^2,
\qquad X\in\{F,H\}.
$$

Each frame has $D=12288$ feature values. This step reduces the errors across all positions in a frame to one number, producing an error curve over time.

**Segment the aligned time axis.**

Starting at the beginning of the aligned overlap, divide the time axis into one-second segments. Preserve the time positions of any missing frames inside the overlap. Keep a final segment of less than one second as a separate segment if it contains data. Let $\mathcal T_g^X$ be the set of jointly valid positions in segment $g$, with $n_g^X=|\mathcal T_g^X|$. Let $G_X^{\mathrm{seg}}$ be the number of nonempty segments.

$$
v_g^X=\frac1{n_g^X}\sum_{k\in\mathcal T_g^X}u^X_{ij}(k).
$$

**Combine the global and local terms into a video-level error.**

The global error weights the segment means by their numbers of valid frames. The local error averages the means of the highest-error 20% of nonempty segments, rounding the number of segments up. Give the two terms equal weight.

$$
E_{ij}^X(\delta^\star_{ij})=
(1-\lambda_{\mathrm{loc}})
\frac{\sum_{g=1}^{G_X^{\mathrm{seg}}}n_g^Xv_g^X}
{\sum_{g=1}^{G_X^{\mathrm{seg}}}n_g^X}
+\lambda_{\mathrm{loc}}\operatorname{TopMean}_\rho
\bigl(v_1^X,\ldots,v_{G_X^{\mathrm{seg}}}^X\bigr),
\qquad \lambda_{\mathrm{loc}}=0.5,\quad \rho=0.2.
$$

**Map the error to similarity.** Both components use the same coverage factor. If a component has no jointly valid positions, set its similarity to $0$.

$$
G_X(i,j)=q_{ij}\exp\left(-\frac{E_{ij}^X(\delta^\star_{ij})}2\right).
$$

### Local Frame Similarity

$$
G_F(i,j)=q_{ij}\exp\left(-\frac{E_{ij}^F(\delta^\star_{ij})}2\right).
$$

### Temporal Change Similarity

$$
G_H(i,j)=q_{ij}\exp\left(-\frac{E_{ij}^H(\delta^\star_{ij})}2\right).
$$

<a id="en-video-a9" name="en-video-a9"></a>

## Combining Similarities into a Support Matrix

The support matrix $A$ is symmetric. Each $A_{ij}$ represents mutual support between candidates $i$ and $j$, with $A_{ii}=0$ on the diagonal.

$$
A^{\mathrm{video}}_{ij}=0.5G_F(i,j)+0.5G_H(i,j),\qquad i\ne j.
$$

<a id="en-video-a10" name="en-video-a10"></a>

## Selecting the Final Trustworthy Result Using Historical Reputation

[Use the same selection rule as for images](#en-image-a10).

<a id="en-video-a11" name="en-video-a11"></a>

## Building Consensus and Measuring Source Agreement

The selected video defines the alignment reference. Shift the other videos onto this time axis using the relative offsets from candidate selection. At each matching time and local feature position, aggregate the valid observations from each source using pre-batch reputation. Build separate frame and temporal consensuses so that each source's agreement reflects how closely both its frame content and its changes over time match.

### 1. Building the Consensus

Align $F$ and $H$ for all candidates to the time axis of the selected video. For each feature cell where at least two valid sources provide observations, compute the median weighted by pre-batch reputation. This gives the frame consensus $\widehat F$ and temporal consensus $\widehat H$.

### 2. Computing Agreement

- Local frame agreement $c^F_{i,o}$ compares the aligned source features $F_i$ with the frame consensus $\widehat F$.
- Temporal change agreement $c^H_{i,o}$ compares the aligned source features $H_i$ with the temporal consensus $\widehat H$.

Both components use the current batch's scales and error aggregation method. Recompute coverage using the valid frame positions of the source and the consensus.

### 3. Computing Overall Video Agreement

Compute video agreement using the weights of the local frame and temporal change components.

$$
c_{i,o}^{\mathrm{video}}=0.5c^F_{i,o}+0.5c^H_{i,o}.
$$

<a id="en-video-a12" name="en-video-a12"></a>

## Updating Source Reputation

[Use the same reputation update rule as for images](#en-image-a12).

<a id="en-dataset" name="en-dataset"></a>

# Dataset Construction

<a id="en-dataset-reference" name="en-dataset-reference"></a>

## 1. Constructing Reference Samples and Generating Honest Variants

### Images

Use a Qwen agent to obtain line charts showing daily mean temperatures over eight consecutive days for 300 different cities. Each batch corresponds to one image object, with one clean image held out as an independent evaluation reference, for a total of 300 batches.
Generate 50 honest variants of each reference report using the rules below. These are the reports from agent-1 through agent-50 in a batch.

- **Numerical perturbation.** Add a random perturbation of at most 0.2 °C in absolute value to each daily temperature.
- **Style variation.** Vary the plotting style by changing properties such as the line color, line style, or data-point markers.

### Audio

Take the first channel of recordings from the MIMII dataset under normal operating conditions to obtain 10-second, 16 kHz mono WAV files. Each batch corresponds to one recording, with one clean recording held out as an independent evaluation reference, for a total of 300 batches. Use the rules below to generate 50 honest variants of each reference report as the reports from agent-1 through agent-50 in the batch.

- **Small overall gain adjustment.** Draw a fixed gain between −1.5 and +1.5 dB at random for each agent and reuse it across batches.
- **Low-level background noise.** Generate fresh pink noise for each report in each batch. Randomly select a signal-to-noise ratio between 30 and 35 dB for the added noise relative to the report's audio signal.
- **Small advance or delay.** Randomly select a shift from −20, −10, 0, +10, and +20 ms. Pad the recording at both ends by reflection and crop it so that the output remains 10 seconds long.

### Video

Extract 250 consecutive frames from surveillance-scene sequences in the CDnet 2014 dataset and encode them at 25 fps into 10-second clips. Each batch corresponds to one clip, with one clean clip held out as an independent evaluation reference, for a total of 300 batches. Apply the following rules to generate 50 honest variants of each reference report as the reports from agent-1 through agent-50 in the batch.

- **Resolution adjustment.** Randomly select a resolution from 720×576, 600×480, and 480×384, preserving the reference video's 5∶4 aspect ratio.
- **Compression variation.** Encode all outputs as H.264 MP4 files at 25 fps, with the CRF selected at random from the integers 18 through 24.
- **Small overall brightness adjustment.** Randomly select an integer between −5 and +5 and apply the same offset to the RGB channels throughout the clip. Clip pixel values to the range 0 to 255. On the 0-to-1 pixel scale, the offset ranges from approximately −0.02 to +0.02.
- **Starting-position variation.** Randomly remove 0 to 5 frames from the beginning and keep the remaining frames through the last reference frame. The output has 245 to 250 frames, corresponding to 9.8 to 10 seconds.

<a id="en-dataset-pollution" name="en-dataset-pollution"></a>

## 2. Contaminated Datasets

### Group-Based Contamination Quotas Shared Across Modalities

For each modality, apply both the `num` and `trend` contamination rules at five malicious-report proportions of 10%, 20%, 30%, 40%, and 50%, producing ten datasets in total.

#### 1. Assigning Sources to Fixed Groups

At the start of the experiment, use a random seed to shuffle the 50 agents and split them into 25 relatively unreliable sources and 25 relatively reliable sources. Group membership remains fixed throughout the experiment. Sources in either group may submit clean or contaminated reports.

#### 2. Allocating the Per-Batch Contamination Quota at a 60∶40 Ratio

The relatively unreliable group accounts for 60% of the contamination quota in each batch, and the relatively reliable group accounts for 40%. For example, at 50% contamination, each batch requires 25 contaminated reports. Randomly select 15 agents from the relatively unreliable group and 10 from the relatively reliable group. The particular sources may vary by batch, while the quotas remain fixed at 15 and 10. For a given contamination proportion and batch, the `num` and `trend` modes use the same set of selected sources and the same pairings with clean parent samples.

#### 3. Generating Contaminated Reports for Each Batch

In each batch, randomly select the sources whose reports will be contaminated, subject to each group's quota. Randomly pair each selected report with a clean report that serves as its parent sample, using each clean report at most once. Apply the modality's `num` or `trend` rule to the parent sample to generate a contaminated variant and replace the corresponding report. The other reports remain unchanged.

This balanced contamination procedure uses one-to-one pairing to copy clean samples as the basis for contaminated reports. Its purpose is to control variables and eliminate imbalances in legitimate characteristics such as image quality, background noise, style, and time offsets that can arise from random sampling in a small batch. This makes the honest and malicious groups identical in distribution with respect to attributes unrelated to the ground truth, so the results measure the truth discovery algorithm's robustness to content manipulation itself, independently of incidental variation from sampling the parent reports.

### Image Contamination Rules

- **num** Increase the temperature for every date by 5 °C, shifting the entire temperature curve upward.
- **trend** Reverse the trend by replacing the temperature for each date with the minimum temperature plus the maximum temperature minus the original temperature. Rising segments become falling segments, and falling segments become rising segments.

### Audio Contamination Rules

- **num** Apply a gain of +5 dB to the 250–1000 Hz band, with smooth transitions at both band edges.
- **trend** Reverse the relative loudness. Randomly select two one-second segments separated by at least one second whose original acoustic energy levels differ by no more than 6 dB. Attenuate the originally louder segment and amplify the originally quieter one so that their order is reversed and their levels differ by at least 6 dB after reversal.

### Video Contamination Rules

- **num** Divide each video frame into four equally sized regions and swap the pixels in its top-left and bottom-right regions.
- **trend** Reverse the temporal brightness trend. Randomly select a split at 4, 5, or 6 seconds to divide the 10-second reference clip into two segments. Apply brightness adjustments of equal magnitude and opposite sign so that the originally brighter segment becomes darker and the originally darker segment becomes brighter. The target brightness difference after reversal is at least 36 grayscale levels.

<a id="en-experiment" name="en-experiment"></a>

# Experiments and Results

<a id="en-experiment-setup" name="en-experiment-setup"></a>

## Experimental Setup



### Implementation

All experiments were run on a server with Ubuntu 24.04.4 LTS, a 24-core Intel Core Ultra 9 285K processor, and an NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPU. Total GPU memory was 97,887 MiB (approximately 95.6 GiB).

### Parameters

All experiments used 50 agents and 300 batches. The agents all called the `DeepSeek-V4.1-Flash-1017` model through the DeepSeek API. Our method initialized the Beta reputation state with $(\alpha_0,\beta_0)=(1,1)$, yielding an initial reputation of $0.5$, and used an update step size of $\eta=1$. The weights for visual, numerical, and trend similarity in images were $0.1$, $0.5$, and $0.4$, respectively. Audio was resampled to 16 kHz. Log-Mel features used a 1024-sample long window with 128 bands and a 512-sample short window with 64 bands, both with a 10 ms hop. The offset search range was $\pm 5$ feature frames, and the weights for acoustic, spectral, and temporal similarity were $0.3$, $0.4$, and $0.3$, respectively. All video frames were converted to $256\times256$ grayscale images, with $4\times4$ block averaging used to extract local features. The offset search range was $\pm 5$ sampling points on the common grid, with weights of $0.5$ each for local frame similarity and temporal-structure similarity. For both audio and video, temporal error combined global mean error and local error with weights in a $1:1$ ratio. Local error was the average of the segment means for approximately the highest-error $20\%$ of nonempty segments.

<a id="en-experiment-baseline" name="en-experiment-baseline"></a>

## Baselines



To evaluate the robustness of our truth selection and cross-batch reputation updates under multimodal adversarial conditions, we selected two representative recent studies on truth discovery for blockchain oracles as baselines, **SenteTruth** (ACM TWEB 2025) and **Equilibrium Oracle** (IEEE ICDCS 2026, abbreviated **EqO**). All three methods use the same rules for multimodal preprocessing, feature extraction, and similarity matrix construction. Each method maintains its own source reputation history and uses only its own pre-batch reputation weights for each batch. Consequently, even with identical candidate reports, differences in reputation weights can yield different common scales, common video sampling intervals, and similarity matrices. The comparison thus focuses on the **truth selection rules** and **historical reputation update mechanisms**.

### 1. Equilibrium Oracle (EqO) (IEEE ICDCS 2026)

The original paper addressed continuous numerical sensor readings. It used the median and median absolute deviation (Median–MAD) to remove outliers, then returned the mean of the inliers and updated node reputations through superlinear rewards and penalties. For the multimodal setting without external ground-truth anchors, we use the audit-free variant. Where the original aggregation averages values, we select a candidate by weighting the multimodal similarity matrix, as in our method, because the multimodal reports cannot be averaged directly. We retain the core reputation update mechanism. It applies Median–MAD to each node's similarity to the winning report to classify nodes as inliers or outliers, then applies superlinear rewards and cumulative superlinear penalties based on their histories.


### 2. SenteTruth (ACM TWEB 2025)

The original paper addressed text-only semantic data and used a pairwise semantic similarity matrix for decentralized truth discovery. We substitute our multimodal similarity computation for its text similarity computation and retain the original selection and reputation update rules. First, take the unweighted mean of a node's similarities to the other nodes, then multiply it by that node's own historical reputation to score the candidate. Next, update reputations immediately after each object using a normalized multiplicative rule that preserves the group's total reputation.

<a id="en-experiment-metrics" name="en-experiment-metrics"></a>

## Evaluation Metrics

For each task, each method selects one report from the same set of 50 candidates. The evaluation compares the selected report with the clean reference report held out independently for that task. Set $c_i=1$ if the corresponding criterion is met, and $c_i=0$ if selection fails or the candidate fails the criterion. Here, $i$ denotes the task index, the superscripts $\mathrm{sel}$ and $\mathrm{ref}$ denote the selected and reference reports, respectively, and $\operatorname{P95}$ denotes the 95th percentile of a set of errors.

1. **Images.** Let $\mathcal D_i$ be the set of horizontal-axis coordinates. All values must satisfy the following bound.

   $$
   \max_{t\in\mathcal D_i}
   \left|T_{i,t}^{\mathrm{sel}}-T_{i,t}^{\mathrm{ref}}\right|
   \le 0.2\,{}^\circ\mathrm C.
   $$

2. **Audio.** For evaluation, read both WAV files again, subtract their means, and apply RMS normalization. Compute the long-window log-Mel power spectrum for each file with 128 bands, $L=10\log_{10}(P_{\mathrm{Mel}}+10^{-10})$. In steps of 10 ms, search within $\pm 50$ ms for the offset $\delta_i^\star$ that minimizes the mean squared error over the overlapping spectra. Let $\mathcal T_i$ be the set of jointly valid frames after alignment. The 95th percentile of the per-frame root-mean-square errors across frequency bands must satisfy the following bound.

   $$
   \operatorname{P95}_{t\in\mathcal T_i}
   \left(
   \sqrt{\frac{1}{128}\sum_{b=1}^{128}
   \left[L_i^{\mathrm{ref}}(t,b)
   -L_i^{\mathrm{sel}}(t+\delta_i^\star,b)\right]^2}
   \right)
   \le 1.5\,\mathrm{dB}.
   $$

3. **Video.** Decode both clips again, standardize them to $480\times384$ at 25 fps, and normalize RGB pixel values to $[0,1]$. Search offsets from −5 to +5 frames for the minimum RGB mean squared error over the overlapping frames. Let $\mathcal K_i$ be the set of overlapping frames after alignment and $\mathcal Q$ the four image quadrants. For each frame, take the maximum RGB root-mean-square error across the four quadrants. The overlap count and the 95th percentile of the error must both satisfy the following conditions.

   $$
   |\mathcal K_i|\ge 245,\qquad
   \operatorname{P95}_{k\in\mathcal K_i}
   \left(
   \max_{q\in\mathcal Q}
   \operatorname{RMSE}_{\mathrm{RGB}}
   \left(V_{i,k}^{\mathrm{sel}}[q],V_{i,k}^{\mathrm{ref}}[q]\right)
   \right)
   \le 0.040.
   $$

Let $N$ be the total number of tasks to evaluate. All three modalities use the same formula for data accuracy.

$$
\operatorname{DataAcc}
=\frac{1}{N}\sum_{i=1}^{N}c_i
=\frac{\text{number of tasks that pass the criterion}}{\text{total number of tasks to evaluate}}.
$$

<a id="en-experiment-results" name="en-experiment-results"></a>

## Experimental Results

We compared the DataAcc of Ours, EqO, and SenteTruth across images, audio, and video under both `num` and `trend` contamination.

With no contamination, all three methods achieved a DataAcc of 1.0000 across all three modalities. Performance differences emerged as the contamination proportion increased. SenteTruth's accuracy fell at 10% contamination, whereas EqO maintained 1.0000 through 20% contamination. Ours achieved 1.0000 in every tested condition from 0% through 40% across all three modalities and both contamination types. At 40% contamination, Ours led EqO by 3.67–8.00 percentage points and SenteTruth by 20.67–24.33 percentage points across the six combinations of modality and contamination type. In this experimental setup, Ours consistently selected trustworthy results when the proportion of contaminated sources was at most 40%.

At 50% contamination, DataAcc dropped substantially for all three methods in all six conditions compared with 40% contamination. The equally weighted mean DataAcc was 0.6117 for Ours, 0.5100 for EqO, and 0.5456 for SenteTruth. Ours achieved a substantially higher mean than either baseline and the highest DataAcc in four of the six conditions. For image `num`, it reached 0.7267, 9.00 percentage points above the best baseline for that condition. For video `num` and `trend`, it reached 0.6800 and 0.6400, respectively, outperforming the best baseline in each condition by 11.67 and 5.67 percentage points. For audio `num`, Ours scored 1 percentage point above EqO. For image `trend`, EqO scored 1 percentage point above Ours. For audio `trend`, SenteTruth scored 5.34 percentage points above Ours.

Under this experimental setup, Ours was more robust to contamination overall than either baseline. At contamination proportions of up to 40%, Ours maintained stable selection performance across all three modalities and both contamination types. At 50% contamination, half of the source reports were honest and half were contaminated. Ours still achieved the highest DataAcc in most conditions and a higher mean DataAcc across all six conditions than either baseline. Across the modalities, contamination types, and contamination levels tested, Ours generally aggregated trustworthy results effectively and achieved higher DataAcc overall than the two baselines.

## 1. Images · num

| Contamination Proportion | Ours | EqO | SenteTruth |
| --- | ---: | ---: | ---: |
| 0% | 1.0000 | 1.0000 | 1.0000 |
| 10% | 1.0000 | 1.0000 | 0.9733 |
| 20% | 1.0000 | 1.0000 | 0.8967 |
| 30% | 1.0000 | 0.9933 | 0.8267 |
| 40% | 1.0000 | 0.9200 | 0.7667 |
| 50% | 0.7267 | 0.4700 | 0.6367 |

## 2. Images · trend

| Contamination Proportion | Ours | EqO | SenteTruth |
| --- | ---: | ---: | ---: |
| 0% | 1.0000 | 1.0000 | 1.0000 |
| 10% | 1.0000 | 1.0000 | 0.9567 |
| 20% | 1.0000 | 1.0000 | 0.9067 |
| 30% | 1.0000 | 0.9900 | 0.8400 |
| 40% | 1.0000 | 0.9333 | 0.7867 |
| 50% | 0.5167 | 0.5267 | 0.4667 |

## 3. Audio · num

| Contamination Proportion | Ours | EqO | SenteTruth |
| --- | ---: | ---: | ---: |
| 0% | 1.0000 | 1.0000 | 1.0000 |
| 10% | 1.0000 | 1.0000 | 0.9733 |
| 20% | 1.0000 | 1.0000 | 0.8967 |
| 30% | 1.0000 | 0.9900 | 0.8367 |
| 40% | 1.0000 | 0.9200 | 0.7800 |
| 50% | 0.6233 | 0.6133 | 0.4867 |

## 4. Audio · trend

| Contamination Proportion | Ours | EqO | SenteTruth |
| --- | ---: | ---: | ---: |
| 0% | 1.0000 | 1.0000 | 1.0000 |
| 10% | 1.0000 | 1.0000 | 0.9600 |
| 20% | 1.0000 | 1.0000 | 0.8767 |
| 30% | 1.0000 | 0.9900 | 0.8167 |
| 40% | 1.0000 | 0.9267 | 0.7700 |
| 50% | 0.4833 | 0.4767 | 0.5367 |

## 5. Video · num

| Contamination Proportion | Ours | EqO | SenteTruth |
| --- | ---: | ---: | ---: |
| 0% | 1.0000 | 1.0000 | 1.0000 |
| 10% | 1.0000 | 1.0000 | 0.9467 |
| 20% | 1.0000 | 1.0000 | 0.8833 |
| 30% | 1.0000 | 1.0000 | 0.8267 |
| 40% | 1.0000 | 0.9633 | 0.7567 |
| 50% | 0.6800 | 0.4967 | 0.5633 |

## 6. Video · trend

| Contamination Proportion | Ours | EqO | SenteTruth |
| --- | ---: | ---: | ---: |
| 0% | 1.0000 | 1.0000 | 1.0000 |
| 10% | 1.0000 | 1.0000 | 0.9533 |
| 20% | 1.0000 | 1.0000 | 0.8833 |
| 30% | 1.0000 | 0.9933 | 0.8533 |
| 40% | 1.0000 | 0.9300 | 0.7933 |
| 50% | 0.6400 | 0.4767 | 0.5833 |

---

<a id="zh-original" name="zh-original"></a>

# 中文版本

**目录**

- [图片](#image)
  - [提取特征](#image-a3)
  - [对齐与确定公共尺度](#image-a6)
  - [计算相似度](#image-a7)
  - [融合为支持矩阵](#image-a9)
  - [根据历史信誉加权选出最终可信结果](#image-a10)
  - [建立共识并计算来源一致性](#image-a11)
  - [更新来源信誉](#image-a12)
- [音频](#audio)
  - [预处理](#audio-a2)
  - [提取特征](#audio-a3)
  - [对齐与确定公共尺度](#audio-a6)
  - [计算相似度](#audio-a7)
  - [融合为支持矩阵](#audio-a9)
  - [根据历史信誉加权选出最终可信结果](#audio-a10)
  - [建立共识并计算来源一致性](#audio-a11)
  - [更新来源信誉](#audio-a12)
- [视频](#video)
  - [预处理](#video-a2)
  - [提取特征](#video-a3)
  - [对齐与确定公共尺度](#video-a6)
  - [计算相似度](#video-a7)
  - [融合为支持矩阵](#video-a9)
  - [根据历史信誉加权选出最终可信结果](#video-a10)
  - [建立共识并计算来源一致性](#video-a11)
  - [更新来源信誉](#video-a12)
- [构建数据集](#dataset)
  - [1. 参考样本构建与诚实变体生成](#dataset-reference)
  - [2. 污染数据集](#dataset-pollution)
- [实验结果](#experiment)
  - [baseline](#experiment-baseline)
  - [评估指标](#experiment-metrics)
  - [实验结果](#experiment-results)

<a id="image" name="image"></a>

# 图片

<a id="image-a3" name="image-a3"></a>

## 提取特征

### 1. 得到整体视觉向量

将第 $i$ 个来源的图片 $I_i$ 转为 RGB，输入 CLIP 图片编码器。接着对每张图的视觉向量做 $L_2$ 归一化。

$$
z_i=f_{\mathrm{CLIP}}(I_i),
\qquad \hat z_i=\frac{z_i}{\lVert z_i\rVert_2+\varepsilon}.
$$

### 2. 解析得到数值序列

使用 PP-Chart2Table 模型识别图中的数据，得到数据列表。结构如下：

<img src="multimodal-examples/chart2table-output.png" alt="PP-Chart2Table 输出示例，包含 2026 年 11 月 1 日至 8 日的日期和温度" width="320">

接着规则解析 PP-Chart2Table 输出的文本表格提取相关信息 比如横轴类型、横轴标签坐标、数值单位等，为后续多图对齐、按需插值与相似度计算等步骤提供结构基础。

<a id="image-a6" name="image-a6"></a>

## 对齐与确定公共尺度

### 1. 多图对齐插值

对于同一对象的图片，先建立共同横轴。

时间轴和连续数值轴用各候选贡献的坐标的并集建立公共网格，每张图默认最多贡献 32 个网格采样点。各候选在自身有效观测范围内做线性插值，范围外保留缺失。分类轴按名称对齐，例如苹果、香蕉。某张图片缺少的类别保留空值。

Eg:

- A 图 [11 月 1 日，11 月 2 日，11 月 3 日，11 月 4 日]。
- B 图 [11 月 1 日，11 月 3 日，11 月 4 日]。
- C 图 [11 月 1 日，11 月 2 日，11 月 3 日，11 月 4 日]。
- 共同日期 [11 月 1 日，11 月 2 日，11 月 3 日，11 月 4 日]。

对齐后:

<img src="multimodal-examples/chart-axis-alignment.png" alt="图片共同横轴对齐示例，展示 A 图、B 图、C 图在 11 月 1 日至 3 日的数值" width="380">

- A 图对应 $(10,11,12)$。
- B 图对应 $(10.1,11.1,12.1)$，其中 2 日的 $11.1$ 由 1 日和 3 日的值线性插值得到。
- C 图对应 $(13,12,11)$。

### 2. 建立公共尺度

记 $e$ 为批次，$i,j$ 为来源agent，$o$ 为对象。以下尺度估计使用批次开始时的信誉 $r_i^{(e)}$。

$\operatorname{WM}_{r^{(e)}}$ 表示按批前信誉取加权中位数。$Q_p$ 表示 $p$ 分位数。

设 $\tilde x_{i,k}$ 为来源 $i$ 在对齐位置 $k$ 的数值。每个来源先给出一个尺度建议 $R_{i,X}$，取其有效值的 90% 分位数与 10% 分位数之差（每个来源以图片为单位提出尺度）：

$$
R_{i,X}=Q_{0.90}\bigl(\{x^{(X)}_{i,k}\}_{k\text{ 有效}}\bigr)
-Q_{0.10}\bigl(\{x^{(X)}_{i,k}\}_{k\text{ 有效}}\bigr),
\qquad X\in\{N,T\}.
$$

接着把当前batch各来源的波动范围汇总成共同容差，用于后续相似度计算：

$$
\begin{aligned}
m_X&=\operatorname{WM}_{r^{(e)}}\bigl(\{R_{i,X}\}_{i\text{ 有效}}\bigr),\\
s_X&=\begin{cases}
m_X,&m_X>0,\\
1,&m_X=0\ \text{或没有有效尺度建议}.
\end{cases}
\end{aligned}
$$

其中，$N$ 表示数值特征，$T$ 表示趋势特征。计算数值尺度建议 $R_{i,N}$ 时，对来源 $i$ 的有效对齐数值取分位数差。计算趋势尺度建议 $R_{i,T}$ 时，有序横轴对公共网格上两端均有效的相邻差分取分位数差，分类横轴对该组的有效数值取分位数差。把当前批次各来源的波动范围按批前信誉汇总为加权中位数 $m_X$，当 $m_X>0$ 时取其作为共同容差 $s_X$。当 $m_X=0$ 或没有有效尺度建议时，取 $s_X=1$，避免相似度公式的分母为零，使误差除以尺度后仍等于原始误差。

### 3. 计算数值覆盖率

设 $\mathcal K_i$ 为来源 $i$ 的有效数值单元集合。覆盖率为

$$
q_{ij}=\frac{|\mathcal K_i\cap\mathcal K_j|}{|\mathcal K_i\cup\mathcal K_j|}.
$$

并集为空时取 $q_{ij}=0$。覆盖率对只覆盖部分日期或类别的候选降低数值和结构支持度。

<a id="image-a7" name="image-a7"></a>

## 计算相似度

三路相似度回答不同的问题。视觉相似度比较整张图的外观表示，数值相似度检查相同位置的数值是否接近，趋势相似度检查数值变化趋势是否接近。

分别计算视觉相似度、数值相似度和趋势相似度。

### 视觉相似度

计算归一化向量的内积，并将结果限制在 $[0,1]$。

$$
V_{ij}=\operatorname{clip}(\hat z_i^\top\hat z_j,0,1).
$$

### 数值相似度

在双方均有效的单元内比较标准化残差，再乘以数值覆盖率。

$$
N_{ij}=q_{ij}\exp\left[
-\frac12\operatorname{mean}_{k\in\mathcal K_i\cap\mathcal K_j}
\left(\frac{\tilde x_{i,k}-\tilde x_{j,k}}{s_N}\right)^2
\right].
$$

### 趋势相似度

对有序横轴，先找出两张图共同有效的位置，再分别计算这些位置中相邻两点的数值变化（相邻两点构成的比较区间记为 $k\in\mathcal I_{ij}$），并比较两张图的变化量 $\Delta\tilde x_{i,k}$ 和 $\Delta\tilde x_{j,k}$。
趋势相似度为：

$$
T_{ij}=q_{ij}\exp\left[
-\frac12\operatorname{mean}_{k\in\mathcal I_{ij}}
\left(\frac{\Delta\tilde x_{i,k}-\Delta\tilde x_{j,k}}{s_T}\right)^2
\right].
$$

（对于分类轴，把两张图共有的类别两两配对，比较每对类别在两张图里的数值差距是否接近，得到趋势差异。）

<a id="image-a9" name="image-a9"></a>

## 融合为支持矩阵

支持矩阵 $A$ 为对称矩阵，$A_{ij}$ 表示候选 $i,j$ 的相互支持，对角线取 $A_{ii}=0$。

图片支持矩阵的三路权重为

$$
A^{\mathrm{img}}_{ij}=0.1V_{ij}+0.5N_{ij}+0.4T_{ij},\qquad i\ne j.
$$

<a id="image-a10" name="image-a10"></a>

## 根据历史信誉加权选出最终可信结果

候选选优规则三个模态一致。

**初始历史信誉。** 每个来源在同一批次的各模态中使用同一份批前信誉。新来源默认初始化为 $\alpha_i^{(0)}=\beta_i^{(0)}=1$，初始信誉为 $0.5$。

$$
r_i^{(e)}=\frac{\alpha_i^{(e)}}{\alpha_i^{(e)}+\beta_i^{(e)}}.
$$

**根据历史信誉加权选优。** 对同一对象的每个候选 $i$，按其他来源的批前信誉对其支持度做加权平均。

$$
Q_i=\frac{\sum_{j\ne i}r_j^{(e)}A_{ij}}{\sum_{j\ne i}r_j^{(e)}},
\qquad i^\star=\arg\max_i Q_i.
$$

返回得分最高的原始图片。得分并列时优先选择批前信誉较高的来源，再按稳定顺序处理。只有一个有效候选时，直接返回原文件，并跳过该对象在此模态的一致性计分。

<a id="image-a11" name="image-a11"></a>

## 建立共识并计算来源一致性

选优结束后，系统还要判断每个来源在该对象上的表现，作为后续信誉更新的证据。视觉一致性以选中的图为参照，数值和趋势一致性则以多来源构成的共识为参照。

### 1. 建立共识数据

在公共横轴上，对每个至少有两个来源提供有效数值的位置，按批前信誉取加权中位数，得到共识数值。再由共识数值算变化量，得到共识趋势：

$$
\hat x_k=\operatorname{WM}_{r^{(e)}}\bigl(\{\tilde x_{i,k}\}_{i\text{ 在 }k\text{ 有效}}\bigr),
\qquad \Delta\hat x_k=\hat x_{k+1}-\hat x_k.
$$

### 2. 计算一致性

- 视觉一致性 $v_i$ 比较来源图片与选中图片，即 $V_{i,i^\star}$。
- 数值一致性 $n_i$ 比较来源数值与共识数值。
- 趋势一致性 $t_i$ 比较来源变化量与共识变化量。

### 3. 得到图片一致性

按视觉、数值和趋势三个分量的权重计算图片一致性。

$$
c_{i,o}^{\mathrm{img}}=0.1v_i+0.5n_i+0.4t_i.
$$


<a id="image-a12" name="image-a12"></a>

## 更新来源信誉

图片一致性作为来源在该对象上的一项证据进入批末更新。如果同一来源还提交了同一对象的音频或视频，程序先把这些可用分数汇总成一个对象分，再计算该来源的批次分。各对象在这一层各占一个位置，因此某一对象有更多可用模态时，仍按一个对象计入批次平均。

信誉更新规则在三个模态中一致。

**先对同一个对象的可用模态取平均。** 对每个来源 $i$，先在同一个对象 $o$ 上平均所有可用模态的一致性。记 $\mathcal M_{i,o}$ 为该来源在该对象上有有效得分的模态集合，$\mathcal O_i$ 为该批次至少有一项有效得分的对象集合。

$$
c_{i,o}=\frac1{|\mathcal M_{i,o}|}\sum_{m\in\mathcal M_{i,o}}c^m_{i,o}.
$$

**再对本批次有有效分数的对象取平均。**

$$
c_i=\frac1{|\mathcal O_i|}\sum_{o\in\mathcal O_i}c_{i,o}.
$$


**最后每个批次更新一次信誉。** 批末用 $c_i$ 更新 Beta 状态，默认更新步长 $\eta=1$。没有有效一致性得分的来源跳过该批更新。

$$
\begin{aligned}
\alpha_i^{(e+1)}&=\alpha_i^{(e)}+\eta c_i,\\
\beta_i^{(e+1)}&=\beta_i^{(e)}+\eta(1-c_i),\\
r_i^{(e+1)}&=\frac{\alpha_i^{(e+1)}}{\alpha_i^{(e+1)}+\beta_i^{(e+1)}}.
\end{aligned}
$$

下一批的公共尺度估计、候选投票和共识构建均使用更新后的信誉。

<a id="audio" name="audio"></a>

# 音频

<a id="audio-a2" name="audio-a2"></a>

## 预处理

### 1. 统一采样率

第 $e$ 个批次中，记候选音频为 $x_i[n]$，$i=1,\ldots,N$。$i$ 表示来源，$n$ 表示采样点，$N$ 为候选数。每个来源的报告对应一段单通道音频。（如果是多声道就先按声道求平均，再按需重采样至 $16{,}000\ \mathrm{Hz}$。）

### 2. 去直流与全局增益归一化

设 $N_i$ 为来源 $i$ 的采样点数。先减去整段音频的均值，以去除直流分量。

$$
x_i^{(0)}[n]=x_i[n]-\frac1{N_i}\sum_{m=0}^{N_i-1}x_i[m].
$$

再将整段音频的均方根幅度（RMS）调到共同水平，目标值取 $a_0=0.1$。

$$
\tilde x_i[n]=a_0\frac{x_i^{(0)}[n]}
{\sqrt{\frac1{N_i}\sum_{m=0}^{N_i-1}(x_i^{(0)}[m])^2}+\varepsilon}.
$$

这样，各来源的音频可以在相近的整体幅度下比较，减少录音设备设置造成的差异。

<a id="audio-a3" name="audio-a3"></a>

## 提取特征

算法同时使用整段录音的声学表示和保留时间位置的频谱表示。BEATs 的输出经池化后用于比较整体声学特征，长窗频谱保留各时刻的频带能量。两种时间间隔的差分和短窗起始强度补充了能量如何变化的时序结构信息。这些表示后续分别进入整体声学、频谱数值和时序结构三个相似度分量。

### 1. 整体声学向量

将预处理音频输入 BEATs iter3+（AS2M）预训练编码器，得到 token 表示。

$$
\mathbf H_i=\operatorname{BEATs}(\tilde x_i)\in\mathbb R^{K_i\times d}.
$$

设 $\mathcal V_i$ 为有效 token 的索引集合，$K_i$ 为输出的 token 数。对有效 token 做平均池化。

$$
\bar{\mathbf h}_i=\frac{1}{|\mathcal V_i|}\sum_{k\in\mathcal V_i}\mathbf H_i[k].
$$

再对平均向量做 $L_2$ 归一化。

$$
\mathbf e_i=\frac{\bar{\mathbf h}_i}{\lVert\bar{\mathbf h}_i\rVert_2+\varepsilon}.
$$

### 2. 频谱数值矩阵

把一串音频采样值转换成矩阵，表示各个时刻、各个频带的能量强度。参数如下。

- **STFT 窗长** $W=1024$ 点，对应 64 ms，即每帧 1024 个采样点。
- **帧移** $H=160$ 点，对应 10 ms。分析完一帧后，把起点向后移动 160 个采样点，再取下一帧。
- **Hann 窗** $w[n]$。窗给一帧中间的采样点较大权重，给两端较小权重，使边缘平滑地接近零，减少边界突变对频谱分析的干扰。
- **Mel 频带数** $B=128$。

短时傅里叶变换（STFT）分析每帧包含哪些频率。$X_i(t,k)$ 是来源 $i$ 的第 $t$ 帧在第 $k$ 个频率位置的复数系数，包含幅度和相位。

$$
X_i(t,k)=\sum_{n=0}^{W-1}\tilde x_i[tH+n]w[n]\exp\left(-\frac{\mathrm{i}\,2\pi kn}{W}\right).
$$

按照第 $b$ 个 Mel 频带在频率点 $k$ 的权重 $M_b(k)$，把相关频率位置的功率相加，得到第 $t$ 帧第 $b$ 个频带的能量。

$$
P_i(t,b)=\sum_kM_b(k)|X_i(t,k)|^2.
$$

不同频带的能量可能相差很大。取对数压缩数值范围，便于比较相对变化。

$$
L_i(t,b)=10\log_{10}\bigl(P_i(t,b)+\varepsilon_P\bigr).
$$

得到的实数矩阵 $\mathbf L_i$ ：每行对应一个时间帧，每列对应一个频带（ 128 列）。

Eg:


<img src="multimodal-examples/audio-log-mel-example.png" alt="Excel 的 128 频带对数频谱示例，展示帧编号、起始时间和部分频带读数" width="700">


### 3. 时序结构

#### A. 多时间间隔频谱差分

这一分量衡量相隔一段时间后各频带增强或减弱了多少。先沿时间轴对 $\mathbf L_i$ 做三帧移动平均，把相邻三帧的数值取平均，得到更平滑的 $\overline{\mathbf L}_i$，减轻微小的帧间波动。（把相邻三帧的数值取平均，得到更平滑的曲线）

$$
\bar L_i(t,b)=\frac{L_i(t-1,b)+L_i(t,b)+L_i(t+1,b)}3.
$$

再计算相隔 5 帧和 20 帧的频谱差分，得到 $\mathbf D_i^{(5)}$ 和 $\mathbf D_i^{(20)}$。两者分别对应 50 ms 和 200 ms 的变化，用于捕捉较短和较长时间尺度上的变化，例如动作声出现、消失或周期过程改变。

$$
D_i^{(h)}(t,b)=\bar L_i(t+h,b)-\bar L_i(t,b),\quad h\in\{5,20\}.
$$

**$D^{(5)}$、$D^{(20)}$ 表格结构示例：**

<img src="multimodal-examples/audio-spectral-difference-example.png" alt="频谱差分表格结构，以 5 帧间隔为例，展示起始帧、比较的帧和各频带的变化值" width="600">

#### B. 短窗起始强度

这一分量反映当前帧相比上一帧各频带在何种程度上增强。使用 512 点 Hann 窗、160 点帧移和 64 个 Mel 频带得到短窗对数频谱 $L_i^{\mathrm{short}}$。将每个频带的负变化置零，再对正向变化取频带平均。每帧得到一个标量，适合反映阀门开闭、滑轨动作和冲击发生的位置。

$$
O_i(t)=\frac1{64}\sum_{b=1}^{64}
\max\bigl(0,L_i^{\mathrm{short}}(t,b)-L_i^{\mathrm{short}}(t-1,b)\bigr).
$$

完整音频特征为

$$
\mathcal F_i=\{\mathbf e_i,\mathbf L_i,\mathbf D_i^{(5)},\mathbf D_i^{(20)},\mathbf O_i\}.
$$

<a id="audio-a6" name="audio-a6"></a>

## 对齐与确定公共尺度

### 1. 有界时间对齐

记 $e$ 为批次，$i,j$ 为来源（agent），$o$ 为对象。以下尺度估计使用批次开始时的信誉 $r_i^{(e)}$。

以 10 ms 为步长，在 $\mathcal D=\{-5,-4,\ldots,5\}$ 内搜索，即允许最多 $\pm50\ \mathrm{ms}$ 的偏移。对每对候选，取长窗频谱在重叠区域的均方误差最小时对应的偏移。$\Omega_{ij}(\delta)$ 为偏移 $\delta$ 时双方均有效的时间和频带单元，分母 $|\Omega_{ij}(\delta)|$ 是这些单元的数量。选定偏移后同时用于四路序列。

$$
\delta^\star_{ij}=
\arg\min_{\substack{\delta\in\mathcal D\\|\Omega_{ij}(\delta)|>0}}
\frac{\sum_{(t,b)\in\Omega_{ij}(\delta)}[L_i(t,b)-L_j(t+\delta,b)]^2}
{|\Omega_{ij}(\delta)|}.
$$

### 2. 建立共同尺度

$\operatorname{WM}_{r^{(e)}}$ 表示按批前信誉取加权中位数。$Q_p$ 表示 $p$ 分位数。

每条录音为每个特征维度提供一个波动范围。固定特征 $X\in\{L,D^{(5)},D^{(20)},O\}$ 和第 $b$ 列，沿单条录音的有效时间轴计算 90% 分位数与 10% 分位数之差（每个来源以音频一个频带为单位提出尺度）。对于频谱及频谱差分，第 $b$ 列对应第 $b$ 个 Mel 频带。短窗起始强度 $O$ 只有一列，取 $b=1$。该差值表示这列数值在大部分时间内的波动宽度。再对当前批次各来源的波动范围按批前信誉取加权中位数，汇总为共同容差。

$$
\begin{aligned}
R_{i,X,b}&=Q_{0.90}\bigl(\{X_i(t,b)\}_{t\text{ 有效}}\bigr)
-Q_{0.10}\bigl(\{X_i(t,b)\}_{t\text{ 有效}}\bigr),\\
m_{X,b}&=\operatorname{WM}_{r^{(e)}}\bigl(\{R_{i,X,b}\}_{i\text{ 有效}}\bigr),\\
s_{X,b}&=\begin{cases}m_{X,b},&m_{X,b}>0,\\1,&m_{X,b}=0.\end{cases}
\end{aligned}
$$


### 3. 计算重叠覆盖率

设 $\mathcal U_i$ 与 $\mathcal U_j$ 为长窗频谱的有效时间帧集合，$\mathcal U_j-\delta^\star_{ij}$ 表示将后者平移到来源 $i$ 的时间轴。四路序列共用此覆盖率。

$$
q_{ij}=\frac{|\mathcal U_i\cap(\mathcal U_j-\delta^\star_{ij})|}
{|\mathcal U_i\cup(\mathcal U_j-\delta^\star_{ij})|}.
$$

<a id="audio-a7" name="audio-a7"></a>

## 计算相似度

整体声学分量说明两段录音在编码后的表示上是否相近。频谱数值和时序结构分量进一步比较对齐后的内容，分别关注频带能量和能量变化。两类序列比较都会考虑一整段的平均差异及局部偏差较大的片段，所以持续很短的差异也能进入候选支持度。

分别计算整体声学相似度、频谱数值相似度和时序结构相似度。

### 整体声学相似度

整体声学相似度取 BEATs 归一化向量内积并裁剪到 $[0,1]$。

$$
E_{ij}=\operatorname{clip}(\mathbf e_i^\top\mathbf e_j,0,1).
$$

### 频谱数值相似度

**计算逐帧标准化误差。**

对每路序列特征 $X$，在共同有效帧逐帧计算标准化误差。$d_X$ 为该路维度，长窗频谱及两路差分为 128 维，起始强度 $O$ 为 1 维。

$$
u^X_{ij}(t)=\frac1{d_X}\sum_{b=1}^{d_X}
\left(\frac{X_i(t,b)-X_j(t+\delta^\star_{ij},b)}{s_{X,b}}\right)^2.
$$

对各帧重复计算，得到误差曲线 $[u^X_{ij}(0),u^X_{ij}(1),u^X_{ij}(2),\ldots]$。

**把逐帧误差汇总成整段误差。**

污染可能只发生在很短的位置，例如十秒录音中有半秒被替换。直接对所有帧取均值时，大量相似帧容易稀释短片段的差异。所以要同时保留整个重叠区域的平均差异和差异较大的局部片段。

将重叠时间内的误差曲线按 0.5 秒分段，每段含 50 个帧位置。最后一段不足 50 个位置且存在前一段时，将尾段并入前一段。记 $\mathcal T_g$ 为第 $g$ 个非空段的有效帧集合，$n_g=|\mathcal T_g|$。

$$
v_g=\frac1{n_g}\sum_{t\in\mathcal T_g}u^X_{ij}(t).
$$

- **全局误差**按每段的有效帧数加权汇总段均值。
- **局部误差**取误差最大的 $\lceil\rho G\rceil$ 个非空段，再对这些段的均值取平均。$G$ 为非空段数，$\operatorname{TopMean}_\rho$ 表示这一步。

两个分量各占一半，既反映整体差异，也加强对明显局部差异的关注。

$$
d_X(i,j)=(1-\lambda_{\mathrm{loc}})\frac{\sum_{g=1}^G n_gv_g}{\sum_{g=1}^G n_g}
+\lambda_{\mathrm{loc}}\operatorname{TopMean}_\rho(v_1,\ldots,v_G),
\qquad \lambda_{\mathrm{loc}}=0.5,\quad \rho=0.2.
$$

**把误差转换成相似度。**

上述过程分别对 $L$、$D^{(5)}$、$D^{(20)}$ 和 $O$ 执行，得到 $G_L$、$G_{D^{(5)}}$、$G_{D^{(20)}}$ 和 $G_O$。没有共同有效帧的序列相似度取 $0$。

$$
G_X(i,j)=q_{ij}\exp\left(-\frac{d_X(i,j)}2\right).
$$

频谱数值相似度取长窗频谱相似度。

$$
F_{ij}=G_L(i,j).
$$

### 时序结构相似度

时序结构相似度为两路差分与起始强度相似度的均值。

$$
T_{ij}=\frac{G_{D^{(5)}}(i,j)+G_{D^{(20)}}(i,j)+G_O(i,j)}3.
$$

<a id="audio-a9" name="audio-a9"></a>

## 融合为支持矩阵

支持矩阵 $A$ 为对称矩阵，$A_{ij}$ 表示候选 $i,j$ 的相互支持，对角线取 $A_{ii}=0$。

$$
A^{\mathrm{audio}}_{ij}=0.3E_{ij}+0.4F_{ij}+0.3T_{ij},\qquad i\ne j.
$$

<a id="audio-a10" name="audio-a10"></a>

## 根据历史信誉加权选出最终可信结果

[与前面图片部分一样](#image-a10)

<a id="audio-a11" name="audio-a11"></a>

## 建立共识并计算来源一致性

### 1. 建立共识数据

以选中录音的时间轴为基准，用已有偏移对齐其余候选。每路序列的每个时间和维度单元在至少有两个有效来源时，按批前信誉取加权中位数，得到 $\widehat{\mathbf L}$、$\widehat{\mathbf D}^{(5)}$、$\widehat{\mathbf D}^{(20)}$ 和 $\widehat{\mathbf O}$。

### 2. 计算一致性

- 整体声学一致性 $c^E_{i,o}$ 比较来源向量 $\mathbf e_i$ 与选中音频的向量 $\mathbf e_{i^\star}$。
- 频谱数值一致性 $c^F_{i,o}$ 比较 $\mathbf L_i$ 与 $\widehat{\mathbf L}$。
- 时序结构一致性 $c^T_{i,o}$ 分别比较两路差分及起始强度与各自的共识特征，再取均值。

序列比较沿用本批尺度及全局与局部误差汇总方式，覆盖率按来源与共识重新计算。

### 3. 得到音频一致性

按整体声学、频谱数值和时序结构三个分量的权重计算音频一致性。

$$
c_{i,o}^{\mathrm{audio}}=0.3c^E_{i,o}+0.4c^F_{i,o}+0.3c^T_{i,o}.
$$

<a id="audio-a12" name="audio-a12"></a>

## 更新来源信誉

[与前面图片部分一样](#image-a12)

<a id="video" name="video"></a>

# 视频

<a id="video-a2" name="video-a2"></a>

## 预处理

**把原始帧转成灰度图。** 将每张原始帧统一为 $256\times256$ 像素的灰度图，像素值除以 255，得到第 $m$ 张原始帧处理后的灰度图 $J_{i,m}$。

<a id="video-a3" name="video-a3"></a>

## 提取特征

视频特征同时描述每个采样画面的局部内容和画面随时间的变化。局部画面特征包括局部亮度和两个方向的灰度差，保留了画面各区域的分布及边缘变化。时序变化特征由相邻采样时刻的特征差得到，用于描述这些局部内容如何变化。

### 1. 局部画面特征 $F$

**提取局部特征。** 在 $256\times256$ 的灰度帧上计算左右灰度差和上下灰度差，保留差值的正负号。水平前向差和垂直前向差分别在右边界和下边界补零。再分别在灰度图、左右灰度差图和上下灰度差图上，对每个不重叠的 $4\times4$ 区域求平均。记块平均操作为 $P$，得到亮度、左右灰度差、上下灰度差三张 $64\times64$ 的特征图。将三张 \(64\times64\) 特征图展平并拼接，得到 \(12288\) 维向量。每张原始帧的特征与其相对时间一一对应。

$$
F^{\mathrm{orig}}_{i,m}
=\bigl[P(J_{i,m}),\,P(\partial_x J_{i,m}),\,P(\partial_y J_{i,m})\bigr],
\qquad D=3\times64\times64=12288.
$$

- $i$ 是候选来源编号，$m$ 是原始帧编号

**解码并建立原始帧时间轴。** 视频模块从同一对象的多个候选片段中选择一份原始 MP4。不同候选可能有不同的帧率或不完全均匀的帧间隔，因此算法用帧的实际呈现时间建立相对时间轴。FFmpeg 解码每份候选的第一条视频流，读取原始帧的呈现时间戳 PTS 和时间基。按时间戳排序、去重后，将 PTS 乘以时间基换算成秒，再减去首帧的时间。每份候选由此得到一条从 0 秒开始的相对时间轴。

$$
t_{i,m}=(\mathrm{PTS}_{i,m}-\mathrm{PTS}_{i,0})\,\mathrm{time\_base}_i.
$$

- $t_{i,m}$ 是第 $m$ 帧相对于首帧的时间，单位为秒。


**确定公共采样时刻。** 同一对象的有效候选完成原始帧特征提取后，先求每份候选的典型帧间隔，再按来源的批前信誉取加权中位数，确定公共采样间隔，让随后参与比较的画面特征对应可比较的时间位置。

$$
d_i=\operatorname{median}_m(t_{i,m+1}-t_{i,m}),
\qquad
\Delta=\operatorname{WM}_{r^{(e)}}\bigl(\{d_i\}_i\bigr),
\qquad u_k=k\Delta.
$$

- $d_i$ 是候选 $i$ 的典型帧间隔，只对有效的正数帧间隔取中位数。
- $r_i^{(e)}$ 是来源的批前信誉。
- $k$ 是公共采样点编号，$u_k$ 是对应的时间。每份候选从 $k=0$ 取到不超过其末帧时间的最后一个网格点，得到自己的采样点数 $M_i$。

**按公共采样时刻重采样特征。** 若 $u_k$ 与原始帧时刻重合，则直接取对应帧的特征。若落在相邻两帧之间，则按时间距离对两帧的特征做线性插值，得到$F_{i,k}$。当两张原始帧的间隔超过 $2.5d_i$ 时，该区间内部的采样点标为缺失，与端点重合的采样点仍有效。

$$
F_{i,k}=(1-\lambda)F^{\mathrm{orig}}_{i,m}+\lambda F^{\mathrm{orig}}_{i,m+1},
\qquad
\lambda=\frac{u_k-t_{i,m}}{t_{i,m+1}-t_{i,m}}.
$$

### 2. 时序变化特征 $H$

同一条视频内，用后一帧的三张特征图减去前一帧的三张特征图，再除以公共采样间隔 $\Delta$。涉及缺失帧的位置保留缺失。

$$
H_{i,k}=\frac{F_{i,k+1}-F_{i,k}}{\Delta}.
$$

<a id="video-a6" name="video-a6"></a>

## 对齐与确定公共尺度

### 1. 有界时间对齐

记 $e$ 为批次，$i,j$ 为来源（agent），$o$ 为对象。以下尺度估计使用批次开始时的信誉 $r_i^{(e)}$。

在公共网格上以 $\Delta$ 为步长，尝试 $-5,-4,-3,-2,-1,0,1,2,3,4,5$ 共 11 个偏移。记偏移集合为 $\mathcal D$。选择平均局部画面误差最小的偏移。$\Omega^F_{ij}(\delta)$ 表示偏移 $\delta$ 时双方都可比较的时间点及局部特征单元，$a$ 为三路特征图展平后的维度索引（一共12288）。选中的偏移同时用于 $F$ 和 $H$。

$$
\delta^\star_{ij}
=\arg\min_{\substack{\delta\in\mathcal D\\|\Omega^F_{ij}(\delta)|>0}}
\frac{\sum_{(k,a)\in\Omega^F_{ij}(\delta)}
(F_{i,k,a}-F_{j,k+\delta,a})^2}
{|\Omega^F_{ij}(\delta)|}.
$$

### 2. 建立共同尺度

$\operatorname{WM}_{r^{(e)}}$ 表示按批前信誉取加权中位数。$Q_p$ 表示 $p$ 分位数。

固定特征 $X\in\{F,H\}$ 和一个局部特征维度 $a$，沿每个来源自身的有效采样时刻计算 90% 分位数与 10% 分位数之差。再对全部维度的分位跨度取中位数，得到该来源的波动范围 $R_{i,X}$（每个来源以视频为单位提出尺度）。随后在同一对象的有效来源间取信誉加权中位数，汇总成所有来源共同使用的容差。

$$
\begin{aligned}
R_{i,X}&=\operatorname{median}_a\left[
Q_{0.90}\bigl(\{X_{i,k,a}\}_{k\text{ 有效}}\bigr)
-Q_{0.10}\bigl(\{X_{i,k,a}\}_{k\text{ 有效}}\bigr)\right],\\
m_X&=\operatorname{WM}_{r^{(e)}}\bigl(\{R_{i,X}\}_{i\text{ 有效}}\bigr),\\
s_X&=\begin{cases}m_X,&m_X>0,\\1,&m_X=0.\end{cases}
\end{aligned}
$$


### 3. 计算重叠覆盖率

设 $\mathcal K_i^F$ 和 $\mathcal K_j^F$ 为两份候选的有效画面帧位置。覆盖率由对齐后的画面帧交并比得到，供 $F$ 和 $H$ 两路共用。

$$
q_{ij}=\frac{|\mathcal K_i^F\cap(\mathcal K_j^F-\delta^\star_{ij})|}
{|\mathcal K_i^F\cup(\mathcal K_j^F-\delta^\star_{ij})|}.
$$

<a id="video-a7" name="video-a7"></a>

## 计算相似度

分别计算局部画面相似度和时序变化相似度。

**计算两路逐帧误差。** 用选定的偏移 $\delta^\star_{ij}$ 对齐后，在每个共同有效时刻分别计算 $F$ 和 $H$ 的逐帧标准化误差。

$$
u^X_{ij}(k)=\frac1D\sum_{a=1}^D
\left(\frac{X_{i,k,a}-X_{j,k+\delta^\star_{ij},a}}{s_X}\right)^2,
\qquad X\in\{F,H\}.
$$

每帧共有 $D=12288$ 个特征值。这一步把同一帧内各位置的误差汇总为一个数，得到一条随时间变化的误差曲线。

**按对齐时间轴切段。**

从对齐后的重叠时间轴起点按 1 秒切段。保留内部缺帧所占的时间位置，末尾不足 1 秒但仍有数据的段保留为独立段。记 $\mathcal T_g^X$ 为第 $g$ 段内双方均有效的位置，$n_g^X=|\mathcal T_g^X|$，$G_X^{\mathrm{seg}}$ 为非空段数。

$$
v_g^X=\frac1{n_g^X}\sum_{k\in\mathcal T_g^X}u^X_{ij}(k).
$$

**将全局项与局部项加权为整段误差。**

全局误差按有效帧数加权，局部误差取最高 20% 的非空段的段均值再平均，段数向上取整。两项各占一半。

$$
E_{ij}^X(\delta^\star_{ij})=
(1-\lambda_{\mathrm{loc}})
\frac{\sum_{g=1}^{G_X^{\mathrm{seg}}}n_g^Xv_g^X}
{\sum_{g=1}^{G_X^{\mathrm{seg}}}n_g^X}
+\lambda_{\mathrm{loc}}\operatorname{TopMean}_\rho
\bigl(v_1^X,\ldots,v_{G_X^{\mathrm{seg}}}^X\bigr),
\qquad \lambda_{\mathrm{loc}}=0.5,\quad \rho=0.2.
$$

**把误差映射为相似度。** 两路使用同一个覆盖率。某一路没有共同有效位置时，该路相似度取 $0$。

$$
G_X(i,j)=q_{ij}\exp\left(-\frac{E_{ij}^X(\delta^\star_{ij})}2\right).
$$

### 局部画面相似度

$$
G_F(i,j)=q_{ij}\exp\left(-\frac{E_{ij}^F(\delta^\star_{ij})}2\right).
$$

### 时序变化相似度

$$
G_H(i,j)=q_{ij}\exp\left(-\frac{E_{ij}^H(\delta^\star_{ij})}2\right).
$$

<a id="video-a9" name="video-a9"></a>

## 融合为支持矩阵

支持矩阵 $A$ 为对称矩阵，$A_{ij}$ 表示候选 $i,j$ 的相互支持，对角线取 $A_{ii}=0$。

$$
A^{\mathrm{video}}_{ij}=0.5G_F(i,j)+0.5G_H(i,j),\qquad i\ne j.
$$

<a id="video-a10" name="video-a10"></a>

## 根据历史信誉加权选出最终可信结果

[与前面图片部分一样](#image-a10)

<a id="video-a11" name="video-a11"></a>

## 建立共识并计算来源一致性

选中视频确定对齐基准。其他视频按选优阶段得到的相对偏移放到这一时间轴，再在相同时间、相同局部特征位置按批前信誉汇总各来源的有效观测。画面和时序共识分别建立，因此每个来源的一致性可以同时反映画面内容与变化过程的匹配程度。

### 1. 建立共识数据

将所有候选的 $F$ 和 $H$ 对齐到选中视频的时间轴。每个特征单元至少由两个有效来源提供时，按批前信誉取加权中位数，构建画面共识 $\widehat F$ 和时序共识 $\widehat H$。

### 2. 计算一致性

- 局部画面一致性 $c^F_{i,o}$ 比较来源对齐特征 $F_i$ 与画面共识 $\widehat F$。
- 时序变化一致性 $c^H_{i,o}$ 比较来源对齐特征 $H_i$ 与时序共识 $\widehat H$。

两项沿用本批尺度与误差汇总方式，覆盖率按来源与共识的有效画面帧重新计算。

### 3. 得到视频一致性

按局部画面和时序变化两个分量的权重计算视频一致性。

$$
c_{i,o}^{\mathrm{video}}=0.5c^F_{i,o}+0.5c^H_{i,o}.
$$

<a id="video-a12" name="video-a12"></a>

## 更新来源信誉

[与前面图片部分一样](#image-a12)

<a id="dataset" name="dataset"></a>

# 构建数据集

<a id="dataset-reference" name="dataset-reference"></a>

## 1. 参考样本构建与诚实变体生成

### 图片

使用 Qwen 智能体获取300个不同城市连续 8 天的日平均气温折线图，每个 batch 对应一个图片对象，保留一条干净图片作为独立评估参考（共300batch）。
接着对每条参考回答使用如下规则生成50份诚实变体，作为一个batch中agent-1 至 agent-50的回答：

- **数值扰动。** 每日气温值施加绝对值不超过 0.2 ℃ 的随机扰动。
- **样式变化。** 调整线条颜色、线型或数据点标记等绘图样式，使之多样化。

### 音频

从 MIMII 数据集的正常工况录音中取第 1 个声道，得到 10 秒、16 kHz 的单声道 WAV。每个 batch 对应一个录音对象，保留一条干净录音作为独立评估参考（共300batch）。接着对每条参考回答使用如下规则生成50份诚实变体，作为一个batch中agent-1 至 agent-50的回答：

- **整段音量微调。** 为每个 agent 随机选取 −1.5 至 +1.5 dB 的固定增益，并在不同 batch 中沿用。
- **添加少量背景噪声。** 为每个 batch 中的每条报告重新生成粉红噪声。相对于该报告的音频信号，新增噪声的信噪比随机取 30 至 35 dB。
- **轻微提前或延后。** 从 −20、−10、0、+10、+20 ms 中随机选取一个偏移。通过在录音两端镜像补齐后截取，保持输出时长为 10 秒。

### 视频

从 CDnet 2014 数据集的监控场景序列中取连续 250 帧，以 25 fps 编码为 10 秒视频。每个 batch 对应一个视频片段，保留一条干净视频作为独立评估参考（共300batch）。接着对每条参考回答使用如下规则生成50份诚实变体，作为一个batch中agent-1 至 agent-50的回答：

- **调整分辨率。** 从 720×576、600×480、480×384 中随机选取一种分辨率，保持参考视频的 5∶4 画幅。
- **改变压缩程度。** 统一输出 25 fps 的 H.264 MP4，CRF 从 18 至 24 中随机取整数。
- **微调整体亮度。** 从 −5 至 +5 中随机取整数，对整段视频的 RGB 通道施加同一个偏移，并将像素限制在 0 至 255。换算到 0 至 1 的像素尺度，偏移范围约为 −0.02 至 +0.02。
- **改变起始位置。** 从片头随机裁去 0 至 5 帧，保留至参考视频末帧。输出为 245 至 250 帧，对应 9.8 至 10 秒。

<a id="dataset-pollution" name="dataset-pollution"></a>

## 2. 污染数据集

### 三种模态共用的分组定额污染规则

每个模态都使用`num` 和 `trend`两套污染规则生成 10%、20%、30%、40%、50% 五种恶意比例，共 10 套数据。

#### 1. 固定来源分组

实验开始时，按随机种子将 50 个 agent 打乱，等分为 25 个相对不可靠来源和 25 个相对可靠来源。两组的成员在整次实验中固定，两组的来源都有机会提交干净回答或污染回答。

#### 2. 按 60∶40 分配每批污染名额

相对不可靠组承担每批污染名额的 60%，相对可靠组承担 40%。以 50% 污染为例，每批需要 25 条污染回答，其中从相对不可靠组随机抽取 15 个 agent，从相对可靠组随机抽取 10 个 agent。每批抽取的具体来源可以变化，名额固定为 15 和 10。给定污染比例与 batch，`num` 和 `trend` 两种模式共用污染名单及母本配对。

#### 3. 每批污染回答的生成具体流程

每个batch先按各组的名额，随机选出哪些来源的回答需要被污染。然后给每条待污染的回答随机配一条干净回答作为母本，同一条干净回答只配一次。接着以该母本为依据，按该模态的 num 或 trend 规则生成污染变体，替换对应的回答，其他回答保持原样。

采用一对一配对复制干净样本作为污染底板的配平污染方式，核心目的是严格控制变量，消除单批小样本中因随机抽签造成的画质、底噪、风格与时间偏移等合法差异不均。这保证了诚实组与恶意组在非真值属性上完全同分布等价，使实验结果纯粹反映真值发现算法对内容篡改本身的鲁棒性，而非底板抽样噪音带来的偶然偏差。

### 图片污染规则

- **num** 将每个日期的温度统一提高 5 ℃，使整条温度曲线向上平移。
- **trend** 翻转趋势，将每个日期的温度替换为「最低温＋最高温－原温度」，使原来的升温段变为降温段，降温段变为升温段。

### 音频污染规则

- **num** 对录音中 250～1000 Hz 的频带施加 +5 dB 增益，频带两侧采用平滑过渡。
- **trend** 强弱关系翻转。具体来说，随机选取两个各 1 秒的片段，两段至少间隔 1 秒，原本的声能差不超过 6 dB。把原先较响的一段调低、较安静的一段调高，使两段的强弱关系反转，反转后至少相差 6 dB。

### 视频污染规则

- **num** 将视频的每一帧划分为四个等大的区域，互换同一帧中左上角和右下角的像素。
- **trend** 时序亮度趋势反转。从第 4、5 或 6 秒随机选一个切分点，将 10 秒参考视频分为前后两段。对两段施加等量、方向相反的亮度调整，使原本较亮的一段变暗、较暗的一段变亮，翻转后的目标亮度差至少为 36 个灰阶。

<a id="experiment" name="experiment"></a>

# 实验结果

<a id="experiment-baseline" name="experiment-baseline"></a>

## 实验设置

<a id="experiment-metrics" name="experiment-metrics"></a>

### 实现

所有实验均在一台运行 Ubuntu 24.04.4 LTS 的服务器上进行。该服务器配备一颗 24 核 Intel Core Ultra 9 285K 处理器和一块 NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPU。GPU 显存总量为 97,887 MiB（约 95.6 GiB）。

### 参数

所有实验均采用 50 个智能体和 300 个批次样本，智能体统一通过 DeepSeek API 调用 `DeepSeek-V4.1-Flash-1017` 模型。本文方法采用 $(\alpha_0,\beta_0)=(1,1)$ 初始化 Beta 信誉状态，初始信誉为 $0.5$，更新步长为 $\eta=1$。图片的视觉、数值和趋势相似度权重分别为 $0.1$、$0.5$ 和 $0.4$。音频统一重采样至 16 kHz，采用 1024 点、128 频带的长窗和 512 点、64 频带的短窗计算 log-Mel 特征，帧移为 10 ms。时间偏移搜索范围为 $\pm 5$ 个特征帧，声学、频谱和时序相似度的权重分别为 $0.3$、$0.4$ 和 $0.3$。视频帧统一转为 $256\times256$ 灰度图，使用 $4\times4$ 块平均提取局部特征。时间偏移搜索范围为公共网格上的 $\pm 5$ 个采样点，局部画面和时序结构相似度的权重各为 $0.5$。音频与视频的时序误差均按 $1:1$ 融合全局平均误差与局部误差。局部误差取段均值最高的约 $20\%$ 非空片段的平均值。

## baseline

<a id="experiment-metrics" name="experiment-metrics"></a>

为公平评估本文真值选举与跨批次信誉演化机制在多模态对抗环境下的鲁棒性，本文选取了近两年区块链预言机真值发现领域的两项代表性前沿工作——**SenteTruth**（ACM TWEB 2025）与 **Equilibrium Oracle**（IEEE ICDCS 2026，记为 **EqO**）作为对比基线。三种方法采用相同的多模态预处理、特征提取与相似度矩阵构建规则(各方法算法一致，但独立维护来源信誉历史，每批计算仅使用本方法的批前信誉作为权重，信誉状态在方法之间相互隔离，因此即使输入相同的候选报告，公共尺度、视频公共采样间隔以及最终得到的相似度矩阵也可能因信誉权重不同而异)，将对比焦点严格锁定在**真值选优规则**与**历史信誉更新机制**上。

### 1. Equilibrium Oracle (EqO)（IEEE ICDCS 2026）

原论文面向连续感知数值，通过中位数绝对偏差（Median–MAD）剔除离群值后取内点均值作为结果，并以超线性奖惩机制更新节点声誉。为适配无外部真值锚点的多模态场景，本文采用其无审计变体，将多模态无法直接求均值的聚合环节替换为与本文一致的多模态相似度矩阵加权选优；同时保留其核心信誉更新机制，即基于各节点与胜出报告的相似度用 Median–MAD 判定内点与离群点，再依据历史记录执行超线性奖励与超线性累计惩罚。


### 2. SenteTruth（ACM TWEB 2025）

原论文面向纯文本语义数据，基于两两语义相似度矩阵实现去中心化真值发现。本文将其文本相似度部分替换为与本文一致的多模态相似度计算部分，保留其原版选优规则与信誉更新算法——先对其他节点的相似度做等权平均再乘以节点自身历史信誉进行选优，随后采用保持全组信誉总和不变的归一化连乘机制逐对象即时更新信誉。

## 评估指标

各方法对同一任务从同一组 50 条候选中选出一条回答。评估程序将选中的回答与该任务独立保留的干净参考回答比对，满足对应判据时记 $c_i=1$，选优失败或候选未通过判据时记 $c_i=0$。其中 $i$ 为任务编号，上标 $\mathrm{sel}$ 和 $\mathrm{ref}$ 分别表示选中回答和参考回答，$\operatorname{P95}$ 表示对一组误差取第 95 百分位数。

1. **图片**  $\mathcal D_i$ 为横坐标集合。所有数值均须满足

   $$
   \max_{t\in\mathcal D_i}
   \left|T_{i,t}^{\mathrm{sel}}-T_{i,t}^{\mathrm{ref}}\right|
   \le 0.2\,{}^\circ\mathrm C.
   $$

2. **音频** 评估时重新读取两个 WAV 文件，去均值并做 RMS 归一化，再各自计算 128 个频带的长窗对数 Mel 功率谱 $L=10\log_{10}(P_{\mathrm{Mel}}+10^{-10})$。以 10 ms 为步长，在 $\pm 50$ ms 内选取重叠频谱均方误差最小的偏移 $\delta_i^\star$。设 $\mathcal T_i$ 为对齐后共同有效的帧集合，逐帧频带均方根误差的 P95 须满足

   $$
   \operatorname{P95}_{t\in\mathcal T_i}
   \left(
   \sqrt{\frac{1}{128}\sum_{b=1}^{128}
   \left[L_i^{\mathrm{ref}}(t,b)
   -L_i^{\mathrm{sel}}(t+\delta_i^\star,b)\right]^2}
   \right)
   \le 1.5\,\mathrm{dB}.
   $$

3. **视频** 重新解码两段视频，统一至 $480\times384$ 和 25 fps，并将 RGB 像素值归一化至 $[0,1]$。在 −5 至 +5 帧内选择重叠画面 RGB 均方误差最小的偏移。设 $\mathcal K_i$ 为对齐后的重叠帧集合，$\mathcal Q$ 为画面的四个象限。每帧取四个象限 RGB 均方根误差的最大值，重叠帧数和误差 P95 须同时满足

   $$
   |\mathcal K_i|\ge 245,\qquad
   \operatorname{P95}_{k\in\mathcal K_i}
   \left(
   \max_{q\in\mathcal Q}
   \operatorname{RMSE}_{\mathrm{RGB}}
   \left(V_{i,k}^{\mathrm{sel}}[q],V_{i,k}^{\mathrm{ref}}[q]\right)
   \right)
   \le 0.040.
   $$

$N$ 为应评估的任务总数。三种模态均按以下公式计算数据准确率。

$$
\operatorname{DataAcc}
=\frac{1}{N}\sum_{i=1}^{N}c_i
=\frac{\text{通过判据的任务数}}{\text{应评估的任务总数}}.
$$

<a id="experiment-results" name="experiment-results"></a>

## 实验结果

本文在图片、音频和视频三种模态上，比较了 Ours、EqO 和 SenteTruth 在 num 与 trend 两类污染下的 DataAcc。

无污染时，三种方法在全部三种模态上的 DataAcc 均为 1.0000。随着污染比例提高，各方法的性能差异逐渐显现。SenteTruth 在 10% 污染下已出现准确率下降，EqO 在 20% 污染以内保持 1.0000，而 Ours 在三种模态、两类污染的全部 0%–40% 工况下均达到 1.0000。污染比例为 40% 时，Ours 在三种模态、两种污染方式的6个工况中分别领先 EqO 3.67–8.00 个百分点，领先 SenteTruth 20.67–24.33 个百分点。这表明，在本实验设置下，Ours 在污染来源占比不超过 40% 时仍能稳定选出可信结果。

当污染比例达到 50% 时，三种方法在六个工况中的 DataAcc 均较 40% 时大幅下降。此时 Ours、EqO 和 SenteTruth 的等权平均 DataAcc 分别为 0.6117、0.5100 和 0.5456，Ours 显著高于两个baseline方法。Ours 在六个工况中的四个取得最高 DataAcc，其中，图片 num 的 DataAcc 为 0.7267，比该工况下表现最好的基线高 9.00 个百分点；视频 num 和 trend 分别达到 0.6800 和 0.6400，比各自表现最好的基线高 11.67 和 5.67 个百分点。音频 num 中，Ours 比 EqO 高出 1 个百分点。图片trend工况中 EqO 略高于 Ours 1个百分点，音频trend工况中 SenteTruth 高于 Ours 5.34个百分点。

综上，在本实验设置下，Ours 的整体抗污染鲁棒性能优于两种基线方法。污染比例不超过 40% 时，Ours 在三种模态和两类污染下均保持稳定的选优表现；当污染比例达到 50% ，即诚实来源与污染来源各占一半时，Ours 在多数工况中仍取得最高 DataAcc，且六个工况的平均 DataAcc 优于两种基线方法。这些结果表明，在所测试的多种模态、污染方式和污染强度下，Ours 整体表现出较好的可信结果聚合能力，其 DataAcc 整体优于两种基线方法。

## 1. 图片 · num

| 污染比例 | Ours | EqO | SenteTruth |
| --- | ---: | ---: | ---: |
| 0% | 1.0000 | 1.0000 | 1.0000 |
| 10% | 1.0000 | 1.0000 | 0.9733 |
| 20% | 1.0000 | 1.0000 | 0.8967 |
| 30% | 1.0000 | 0.9933 | 0.8267 |
| 40% | 1.0000 | 0.9200 | 0.7667 |
| 50% | 0.7267 | 0.4700 | 0.6367 |

## 2. 图片 · trend

| 污染比例 | Ours | EqO | SenteTruth |
| --- | ---: | ---: | ---: |
| 0% | 1.0000 | 1.0000 | 1.0000 |
| 10% | 1.0000 | 1.0000 | 0.9567 |
| 20% | 1.0000 | 1.0000 | 0.9067 |
| 30% | 1.0000 | 0.9900 | 0.8400 |
| 40% | 1.0000 | 0.9333 | 0.7867 |
| 50% | 0.5167 | 0.5267 | 0.4667 |

## 3. 音频 · num

| 污染比例 | Ours | EqO | SenteTruth |
| --- | ---: | ---: | ---: |
| 0% | 1.0000 | 1.0000 | 1.0000 |
| 10% | 1.0000 | 1.0000 | 0.9733 |
| 20% | 1.0000 | 1.0000 | 0.8967 |
| 30% | 1.0000 | 0.9900 | 0.8367 |
| 40% | 1.0000 | 0.9200 | 0.7800 |
| 50% | 0.6233 | 0.6133 | 0.4867 |

## 4. 音频 · trend

| 污染比例 | Ours | EqO | SenteTruth |
| --- | ---: | ---: | ---: |
| 0% | 1.0000 | 1.0000 | 1.0000 |
| 10% | 1.0000 | 1.0000 | 0.9600 |
| 20% | 1.0000 | 1.0000 | 0.8767 |
| 30% | 1.0000 | 0.9900 | 0.8167 |
| 40% | 1.0000 | 0.9267 | 0.7700 |
| 50% | 0.4833 | 0.4767 | 0.5367 |

## 5. 视频 · num

| 污染比例 | Ours | EqO | SenteTruth |
| --- | ---: | ---: | ---: |
| 0% | 1.0000 | 1.0000 | 1.0000 |
| 10% | 1.0000 | 1.0000 | 0.9467 |
| 20% | 1.0000 | 1.0000 | 0.8833 |
| 30% | 1.0000 | 1.0000 | 0.8267 |
| 40% | 1.0000 | 0.9633 | 0.7567 |
| 50% | 0.6800 | 0.4967 | 0.5633 |

## 6. 视频 · trend

| 污染比例 | Ours | EqO | SenteTruth |
| --- | ---: | ---: | ---: |
| 0% | 1.0000 | 1.0000 | 1.0000 |
| 10% | 1.0000 | 1.0000 | 0.9533 |
| 20% | 1.0000 | 1.0000 | 0.8833 |
| 30% | 1.0000 | 0.9933 | 0.8533 |
| 40% | 1.0000 | 0.9300 | 0.7933 |
| 50% | 0.6400 | 0.4767 | 0.5833 |