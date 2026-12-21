# Coherence 同調度範例影像集 ($100 \times 100$ 灰階)

本資料夾包含依據二階結構張量（Structure Tensor）幾何定義所建立之 5 個同調度（Coherence $C$）區間範例圖檔，並提供兩種灰階動態範圍的對比組：
1. **標準全階灰階組（0~255）**：標準動態範圍，凸顯高對比原纖束與暗條。
2. **窄階灰階組（90~160）**：模擬太陽色球盤面上典型低對比/微弱起伏區域（灰階集中於 90~160 區間，動態範圍 $\Delta I = 70$）。

---

## 一、結構張量與同調度數學定義

對於 $100 \times 100$ 像素的灰階影像 $I(x, y)$，利用 Sobel 算子計算水平與垂直空間梯度：
$$
I_x = \frac{\partial I}{\partial x}, \quad I_y = \frac{\partial I}{\partial y}
$$

計算二階結構張量 $\mathbf{J}$ 之分量均值：
$$
\mathbf{J} = \begin{bmatrix} J_{xx} & J_{xy} \\ J_{xy} & J_{yy} \end{bmatrix} = \begin{bmatrix} \langle I_x^2 \rangle & \langle I_x I_y \rangle \\ \langle I_x I_y \rangle & \langle I_y^2 \rangle \end{bmatrix}
$$

解析求得兩正交特徵值 $\lambda_1 \ge \lambda_2 \ge 0$：
$$
\lambda_{1, 2} = \frac{(J_{xx} + J_{yy}) \pm \sqrt{(J_{xx} - J_{yy})^2 + 4 J_{xy}^2}}{2}
$$

同調度 $C$ 與能量比值 $r = \frac{\lambda_1}{\lambda_2}$ 定義為：
$$
C = \left( \frac{\lambda_1 - \lambda_2}{\lambda_1 + \lambda_2 + \epsilon} \right)^2 = \left( \frac{r - 1}{r + 1} \right)^2 \quad \in [0, 1]
$$

> **數學關鍵特性**：同調度 $C$ 取決於特徵值的**比值** $r = \lambda_1 / \lambda_2$。當灰階動態範圍從 0~255 縮小至 90~160 時，特徵值絕對大小 $\lambda_1, \lambda_2$ 雖因對比度降低而等比例縮小，但只要各向異性結構比例保持一致，其同調度 $C$ 依然能夠精確落在目標區間內。

---

## 二、兩組灰階範圍之實測數據對照表

| 區間名稱 | 目標區間 | 組別 | 檔案名稱 | 實測 $C$ | 能量比 $r$ | 灰階 Min~Max | 平均值 (Std) | $\lambda_1$ | $\lambda_2$ |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0 ~ 0.025** | 0 ~ 0.025 | **標準 (0~255)** | [`sample_1_c_0.000_0.025.png`](file:///c:/Users/kevin/Desktop/kelvin's/Coding/whole_disk_ana/test/coherence.sample/sample_1_c_0.000_0.025.png) | **0.0118** | **1.24** | 0 ~ 255 | 127.5 (44.8) | 44,604.9 | 35,855.4 |
| | | **窄階 (90~160)** | [`sample_gray90_160_1_c_0.000_0.025.png`](file:///c:/Users/kevin/Desktop/kelvin's/Coding/whole_disk_ana/test/coherence.sample/sample_gray90_160_1_c_0.000_0.025.png) | **0.0118** | **1.24** | 90 ~ 160 | 122.2 (9.4) | 1,978.4 | 1,590.2 |
| **0.025 ~ 0.100** | 0.025 ~ 0.100 | **標準 (0~255)** | [`sample_2_c_0.025_0.100.png`](file:///c:/Users/kevin/Desktop/kelvin's/Coding/whole_disk_ana/test/coherence.sample/sample_2_c_0.025_0.100.png) | **0.0603** | **1.65** | 0 ~ 255 | 127.5 (44.8) | 51,204.9 | 31,020.5 |
| | | **窄階 (90~160)** | [`sample_gray90_160_2_c_0.025_0.100.png`](file:///c:/Users/kevin/Desktop/kelvin's/Coding/whole_disk_ana/test/coherence.sample/sample_gray90_160_2_c_0.025_0.100.png) | **0.0599** | **1.65** | 90 ~ 160 | 126.7 (10.1) | 2,604.4 | 1,580.2 |
| **0.100 ~ 0.300** | 0.100 ~ 0.300 | **標準 (0~255)** | [`sample_3_c_0.100_0.300.png`](file:///c:/Users/kevin/Desktop/kelvin's/Coding/whole_disk_ana/test/coherence.sample/sample_3_c_0.100_0.300.png) | **0.1991** | **2.61** | 0 ~ 255 | 127.5 (44.8) | 63,692.0 | 24,388.4 |
| | | **窄階 (90~160)** | [`sample_gray90_160_3_c_0.100_0.300.png`](file:///c:/Users/kevin/Desktop/kelvin's/Coding/whole_disk_ana/test/coherence.sample/sample_gray90_160_3_c_0.100_0.300.png) | **0.2013** | **2.63** | 90 ~ 160 | 124.3 (9.3) | 2,723.2 | 1,036.4 |
| **0.300 ~ 0.500** | 0.300 ~ 0.500 | **標準 (0~255)** | [`sample_4_c_0.300_0.500.png`](file:///c:/Users/kevin/Desktop/kelvin's/Coding/whole_disk_ana/test/coherence.sample/sample_4_c_0.300_0.500.png) | **0.4016** | **4.46** | 0 ~ 255 | 127.5 (45.0) | 78,151.4 | 17,522.9 |
| | | **窄階 (90~160)** | [`sample_gray90_160_4_c_0.300_0.500.png`](file:///c:/Users/kevin/Desktop/kelvin's/Coding/whole_disk_ana/test/coherence.sample/sample_gray90_160_4_c_0.300_0.500.png) | **0.4019** | **4.46** | 90 ~ 160 | 126.1 (10.2) | 3,990.7 | 894.0 |
| **0.500 ~ 1.000** | 0.500 ~ 1.000 | **標準 (0~255)** | [`sample_5_c_0.500_1.000.png`](file:///c:/Users/kevin/Desktop/kelvin's/Coding/whole_disk_ana/test/coherence.sample/sample_5_c_0.500_1.000.png) | **0.6985** | **11.18** | 7 ~ 255 | 127.5 (45.0) | 95,411.4 | 8,534.6 |
| | | **窄階 (90~160)** | [`sample_gray90_160_5_c_0.500_1.000.png`](file:///c:/Users/kevin/Desktop/kelvin's/Coding/whole_disk_ana/test/coherence.sample/sample_gray90_160_5_c_0.500_1.000.png) | **0.6989** | **11.19** | 90 ~ 160 | 123.5 (12.5) | 7,322.4 | 654.1 |

---

## 三、綜合視覺比對圖

1. **標準與窄階雙對照總覽圖 (10格並列)**：[`coherence_samples_dual_comparison.png`](file:///c:/Users/kevin/Desktop/kelvin's/Coding/whole_disk_ana/test/coherence.sample/coherence_samples_dual_comparison.png)
2. **90~160 灰階組五合一總覽圖**：[`coherence_samples_90_160_comparison.png`](file:///c:/Users/kevin/Desktop/kelvin's/Coding/whole_disk_ana/test/coherence.sample/coherence_samples_90_160_comparison.png)
3. **原標準 0~255 灰階組總覽圖**：[`coherence_samples_comparison.png`](file:///c:/Users/kevin/Desktop/kelvin's/Coding/whole_disk_ana/test/coherence.sample/coherence_samples_comparison.png)
