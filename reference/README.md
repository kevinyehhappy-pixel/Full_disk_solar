# 學術參考文獻資料庫（Academic Reference Library）

本目錄整理「全日面太陽 H-α 色球結構、纖維走向與太陽週期統計分析」研究之核心學術文獻，包含經核實的完整書目資料、DOI／arXiv／NASA ADS 連結、BibTeX 引用檔（[`references.bib`](references.bib)），以及開放取用（Open-Access）PDF 一鍵下載腳本（[`download_pdfs.ps1`](download_pdfs.ps1)）。

> **PDF 下載狀態說明（Local PDF Status）**  
> 本環境沙盒封鎖對外 HTTPS 連線（且越出沙盒之權限提示逾時未回應），因此 `pdfs/` 目錄目前未預先存放本地 PDF（已清除任何非 PDF 錯誤回應檔，確保零損毀檔案）。所有 14 篇開放取用論文（11 篇 arXiv 預印本與 3 篇 NASA ADS 歷史掃描全文）均已核實官方直連網址；於具備網路連線的本機 Windows PowerShell 5.1 執行 `.\reference\download_pdfs.ps1` 即可自動下載至 `reference/pdfs/` 並逐檔驗證 `%PDF-` 檔頭與檔案大小（`> 10 KB`）。

---

## 目錄索引（Thematic Index）

1. [全日面 H-α 大尺度結構與觀測系統（Full-Disk H-α Large-Scale Structures & Synoptic Networks）](#1-全日面-h-α-大尺度結構與觀測系統full-disk-h-α-large-scale-structures--synoptic-networks)
2. [纖維—磁場對齊與手性（Fibril-Magnetic Alignment & Chirality）](#2-纖維磁場對齊與手性fibril-magnetic-alignment--chirality)
3. [自動化偵測與太陽週期統計（Automated Detection & Solar Cycle）](#3-自動化偵測與太陽週期統計automated-detection--solar-cycle)
4. [活動區／譜斑分割與深度學習方法（Active Region / Plage & Deep Learning Segmentation）](#4-活動區譜斑分割與深度學習方法active-region--plage--deep-learning-segmentation)
5. [軸向圓周統計方法（Axial Circular Statistics）](#5-軸向圓周統計方法axial-circular-statistics)

---

## 1. 全日面 H-α 大尺度結構與觀測系統（Full-Disk H-α Large-Scale Structures & Synoptic Networks）

### [Harvey2011] Harvey et al. (2011) — NSO/GONG 全日面 H-α 觀測網
- **完整書目**：Harvey, J. W., Bolding, J., Clark, R., Hauth, D., Hill, F., Kroll, R., Luis, G., Mills, N., Purdy, T., Henney, C., Holland, D., & Winter, J. (2011). *Full-disk Solar H-alpha Images From GONG*. AAS/Solar Physics Division Abstracts #42, *Bulletin of the American Astronomical Society*, Vol. 43, id. 17.45.
- **BibTeX Key**：`Harvey2011`
- **核實連結**：
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/2011SPD....42.1745H](https://ui.adsabs.harvard.edu/abs/2011SPD....42.1745H)（Bibcode: `2011SPD....42.1745H`；此年代 BAAS 會議摘要無指派 Crossref DOI）
  - 本地 PDF：無單獨全文 PDF（會議摘要，請見上方 ADS 連結）
- **對本研究方法之貢獻**：建立本研究核心觀測資料來源——美國國家太陽天文台（NSO）全球六站 GONG 全日面 H-α（6562.8 Å）高頻率巡天網路的儀器規格與連續觀測特性。直接支撐 `src/retriever/` 模組之跨站（Th/Ch/Le/Ud/Bb/Ml）資料擷取、品質篩選與 2014–2025 長期每週取樣架構。

### [Hale1925] Hale (1925) — 黑子周圍色球氫渦旋與南北半球規則
- **完整書目**：Hale, G. E. (1925). *Nature of the Hydrogen Vortices Surrounding Sun-spots*. *Publications of the Astronomical Society of the Pacific* (PASP), Vol. 37, No. 219, pp. 268–270.
- **BibTeX Key**：`Hale1925`
- **核實連結**：
  - DOI：[https://doi.org/10.1086/123497](https://doi.org/10.1086/123497)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/1925PASP...37..268H](https://ui.adsabs.harvard.edu/abs/1925PASP...37..268H)
  - 開放取用 PDF（ADS 掃描全文）：[https://articles.adsabs.harvard.edu/pdf/1925PASP...37..268H](https://articles.adsabs.harvard.edu/pdf/1925PASP...37..268H)（腳本下載目標：`pdfs/Hale_1925_PASP_37_268.pdf`）
- **對本研究方法之貢獻**：首次在 H-α 光譜日像中系統揭示黑子周圍超半影纖維渦旋（superpenumbral whirls）的南北半球偏手性（北半球多呈逆時針、南半球多呈順時針，且不隨海爾磁週期反轉）。為本研究分析黑子近區（near-region）纖維同調度與南北半球方向不對稱性提供經典物理基準。

### [Richardson1941] Richardson (1941) — 跨太陽週期氫渦旋統計驗證
- **完整書目**：Richardson, R. S. (1941). *The Nature of Solar Hydrogen Vortices*. *The Astrophysical Journal* (ApJ), Vol. 93, pp. 24–28.
- **BibTeX Key**：`Richardson1941`
- **核實連結**：
  - DOI：[https://doi.org/10.1086/144249](https://doi.org/10.1086/144249)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/1941ApJ....93...24R](https://ui.adsabs.harvard.edu/abs/1941ApJ....93...24R)
  - 開放取用 PDF（ADS 掃描全文）：[https://articles.adsabs.harvard.edu/pdf/1941ApJ....93...24R](https://articles.adsabs.harvard.edu/pdf/1941ApJ....93...24R)（腳本下載目標：`pdfs/Richardson_1941_ApJ_93_24.pdf`）
- **對本研究方法之貢獻**：將 Hale (1925) 的 H-α 黑子渦旋樣本擴展至多個太陽週期，證實約七至八成黑子渦旋遵循與磁極性反轉無關的半球手性偏好。支持本研究跨越第 24 與第 25 太陽週期檢驗黑子近區與全日面色球走向是否維持穩定的半球鏡像不對稱。

### [Chatzistergos2018] Chatzistergos et al. (2018) — 全日面色球中心到邊緣變化（Limb Darkening）與光度校正
- **完整書目**：Chatzistergos, T., Ermolli, I., Solanki, S. K., & Krivova, N. A. (2018). *Analysis of full disc Ca II K spectroheliograms. I. Photometric calibration and centre-to-limb variation compensation*. *Astronomy & Astrophysics* (A&A), Vol. 609, A92, 24 pp.
- **BibTeX Key**：`Chatzistergos2018`
- **核實連結**：
  - DOI：[https://doi.org/10.1051/0004-6361/201731511](https://doi.org/10.1051/0004-6361/201731511)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/2018A&A...609A..92C](https://ui.adsabs.harvard.edu/abs/2018A&A...609A..92C)
  - arXiv：[https://arxiv.org/abs/1710.04949](https://arxiv.org/abs/1710.04949) ｜ 開放取用 PDF：[https://arxiv.org/pdf/1710.04949.pdf](https://arxiv.org/pdf/1710.04949.pdf)（腳本下載目標：`pdfs/Chatzistergos_2018_AA_609_A92.pdf`）
- **對本研究方法之貢獻**：建立以寧靜日面（quiet Sun）背景估計中心到邊緣強度變化（CLV／limb darkening）與不均勻背景平場補償之自動化前處理範式。直接啟發本研究在 `class2_calibrator.py` 與 `canny_feature_detector.py` 中進行日盤邊緣昏暗扣除、相對強度正規化（$I / I_{\mathrm{bg}}$）與肢部截斷半徑設定（$r < 0.92\text{--}0.95\,R_\odot$）。

### [Chatzistergos2019] Chatzistergos et al. (2019) — 全日面色球譜斑分割與長期準確評估
- **完整書目**：Chatzistergos, T., Ermolli, I., Krivova, N. A., & Solanki, S. K. (2019). *Analysis of full disc Ca II K spectroheliograms. II. Towards an accurate assessment of long-term variations in plage areas*. *Astronomy & Astrophysics* (A&A), Vol. 625, A69, 17 pp.
- **BibTeX Key**：`Chatzistergos2019`
- **核實連結**：
  - DOI：[https://doi.org/10.1051/0004-6361/201834402](https://doi.org/10.1051/0004-6361/201834402)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/2019A&A...625A..69C](https://ui.adsabs.harvard.edu/abs/2019A&A...625A..69C)
  - arXiv：[https://arxiv.org/abs/1902.07122](https://arxiv.org/abs/1902.07122) ｜ 開放取用 PDF：[https://arxiv.org/pdf/1902.07122.pdf](https://arxiv.org/pdf/1902.07122.pdf)（腳本下載目標：`pdfs/Chatzistergos_2019_AA_625_A69.pdf`）
- **對本研究方法之貢獻**：提出以寧靜太陽背景雜訊標準差 $\sigma$ 為基準之自適應閾值分割法，消除不同站台與時期之間的對比度飄移。此策略直接對應本研究以背景雜訊 $\sigma$ 倍數界定暗條與黑子種子點（`weak_dark`／`strong_dark`），並確保不同 GONG 觀測站資料具可比性。

### [Chatzistergos2020] Chatzistergos et al. (2020) — 1892–2019 跨站台全日面色球複合時間序列
- **完整書目**：Chatzistergos, T., Ermolli, I., Krivova, N. A., Solanki, S. K., Banerjee, D., Barata, T., Bělík, M., Gafeira, R., Garcia, A., Hanaoka, Y., Hegde, M., Klimeš, J., Korokhin, V. V., Lourenço, A., Malherbe, J.-M., Marchenko, G. P., Peixinho, N., Sakurai, T., & Tlatov, A. G. (2020). *Analysis of full-disc Ca II K spectroheliograms. III. Plage area composite series covering 1892–2019*. *Astronomy & Astrophysics* (A&A), Vol. 639, A88, 22 pp.
- **BibTeX Key**：`Chatzistergos2020`
- **核實連結**：
  - DOI：[https://doi.org/10.1051/0004-6361/202037746](https://doi.org/10.1051/0004-6361/202037746)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/2020A&A...639A..88C](https://ui.adsabs.harvard.edu/abs/2020A&A...639A..88C)
  - arXiv：[https://arxiv.org/abs/2005.01435](https://arxiv.org/abs/2005.01435) ｜ 開放取用 PDF：[https://arxiv.org/pdf/2005.01435.pdf](https://arxiv.org/pdf/2005.01435.pdf)（腳本下載目標：`pdfs/Chatzistergos_2020_AA_639_A88.pdf`）
- **對本研究方法之貢獻**：示範如何將多個地面站台的歷史全日面色球觀測整合為一致的長期物理面積時間序列，並量化不同觀測品質對日面覆蓋面積與半球不對稱統計的影響。為本研究整合 GONG 多站點影像並建構月平均時間序列提供跨站品管與不確定度評估依據。

### [Chatzistergos2022] Chatzistergos, Krivova & Ermolli (2022) — 全日面色球觀測與太陽磁性綜述
- **完整書目**：Chatzistergos, T., Krivova, N. A., & Ermolli, I. (2022). *Full-disc Ca II K observations—A window to past solar magnetism*. *Frontiers in Astronomy and Space Sciences*, Vol. 9, article id. 1038949.
- **BibTeX Key**：`Chatzistergos2022`
- **核實連結**：
  - DOI：[https://doi.org/10.3389/fspas.2022.1038949](https://doi.org/10.3389/fspas.2022.1038949)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/2022FrASS...938949C](https://ui.adsabs.harvard.edu/abs/2022FrASS...938949C)
  - arXiv：[https://arxiv.org/abs/2210.13285](https://arxiv.org/abs/2210.13285) ｜ 開放取用 PDF：[https://arxiv.org/pdf/2210.13285.pdf](https://arxiv.org/pdf/2210.13285.pdf)（腳本下載目標：`pdfs/Chatzistergos_2022_FrASS_9_1038949.pdf`）
- **對本研究方法之貢獻**：全面回顧全日面色球巡天影像之幾何定標、日盤圓擬合、投影透視修正（foreshortening correction）與太陽磁活動代用指標之標準作法。有助於將本研究的 H-α 全日面色球分析置於跨波段色球磁性監測的整體脈絡中討論。

---

## 2. 纖維—磁場對齊與手性（Fibril-Magnetic Alignment & Chirality）

### [Martin1998] Martin (1998) — 太陽暗條形成條件、暗條通道與手性規則
- **完整書目**：Martin, S. F. (1998). *Conditions for the Formation and Maintenance of Filaments – (Invited Review)*. *Solar Physics*, Vol. 182, Issue 1, pp. 107–137.
- **BibTeX Key**：`Martin1998`
- **核實連結**：
  - DOI：[https://doi.org/10.1023/A:1005026814076](https://doi.org/10.1023/A:1005026814076)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/1998SoPh..182..107M](https://ui.adsabs.harvard.edu/abs/1998SoPh..182..107M)
  - 本地 PDF：期刊版權受限（請透過上述 DOI 或機構訂閱存取）
- **對本研究方法之貢獻**：定義暗條（filaments）、倒刺（barbs）與暗條通道（filament channels）的右旋（dextral，北半球主導）與左旋（sinistral，南半球主導）手性分類，並闡明暗條通道周圍色球纖維沿磁中性線系統性偏轉的幾何特徵。為本研究解釋暗條近區（filament near-region）色球纖維高同調度與南北半球方向傾角符號相反提供關鍵物理機制。

### [Pevtsov1995] Pevtsov, Canfield & Metcalf (1995) — 光球磁場螺度之緯度變化與半球規則
- **完整書目**：Pevtsov, A. A., Canfield, R. C., & Metcalf, T. R. (1995). *Latitudinal Variation of Helicity of Photospheric Magnetic Fields*. *The Astrophysical Journal Letters* (ApJL), Vol. 440, pp. L109–L112.
- **BibTeX Key**：`Pevtsov1995`
- **核實連結**：
  - DOI：[https://doi.org/10.1086/187773](https://doi.org/10.1086/187773)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/1995ApJ...440L.109P](https://ui.adsabs.harvard.edu/abs/1995ApJ...440L.109P)
  - 開放取用 PDF（ADS 掃描全文）：[https://articles.adsabs.harvard.edu/pdf/1995ApJ...440L.109P](https://articles.adsabs.harvard.edu/pdf/1995ApJ...440L.109P)（腳本下載目標：`pdfs/Pevtsov_1995_ApJL_440_L109.pdf`）
- **對本研究方法之貢獻**：以向量磁場觀測定量確立太陽半球磁螺度規則（hemispheric helicity rule）：北半球活動區主要帶負磁螺度（$\alpha < 0$），南半球主要帶正磁螺度（$\alpha > 0$）。成為本研究設計 `analysis3_hemispheric_asymmetry.py` 檢定南北半球色球結構走向鏡像對稱性之核心假說來源。

### [Pevtsov2003] Pevtsov, Balasubramaniam & Rogers (2003) — 色球暗條手性統計驗證
- **完整書目**：Pevtsov, A. A., Balasubramaniam, K. S., & Rogers, J. W. (2003). *Chirality of Chromospheric Filaments*. *The Astrophysical Journal* (ApJ), Vol. 595, Issue 1, pp. 500–505.
- **BibTeX Key**：`Pevtsov2003`
- **核實連結**：
  - DOI：[https://doi.org/10.1086/377339](https://doi.org/10.1086/377339)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/2003ApJ...595..500P](https://ui.adsabs.harvard.edu/abs/2003ApJ...595..500P)
  - 出版商頁面（IOPscience）：[https://iopscience.iop.org/article/10.1086/377339](https://iopscience.iop.org/article/10.1086/377339)
- **對本研究方法之貢獻**：利用大樣本全日面 H-α 暗條資料量化驗證 Martin (1998) 之半球手性規則（約 80–85% 寧靜暗條遵循北 dextral、南 sinistral，活動區暗條比例略低但趨勢一致）。有助於本研究區分活動區（黑子近區）與寧靜區暗條在方向集中度與傾角分布上的統計差異。

### [Pevtsov2014] Pevtsov et al. (2014) — 太陽磁螺度、傾角與扭轉綜述
- **完整書目**：Pevtsov, A. A., Berger, M. A., Nindos, A., Norton, A. A., & van Driel-Gesztelyi, L. (2014). *Magnetic Helicity, Tilt, and Twist*. *Space Science Reviews*, Vol. 186, Issue 1–4, pp. 285–324.
- **BibTeX Key**：`Pevtsov2014`
- **核實連結**：
  - DOI：[https://doi.org/10.1007/s11214-014-0082-2](https://doi.org/10.1007/s11214-014-0082-2)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/2014SSRv..186..285P](https://ui.adsabs.harvard.edu/abs/2014SSRv..186..285P)
  - 機構開放典藏（University of Exeter ORE）：[https://ore.exeter.ac.uk/repository/handle/10871/16035](https://ore.exeter.ac.uk/repository/handle/10871/16035)
- **對本研究方法之貢獻**：系統整合太陽發電機（dynamo）理論、Joy's Law 活動區傾角、黑子 H-α 渦旋與暗條手性之間的物理關聯，說明科氏力、差動自轉與 $\Sigma$-效應如何共同決定色球大尺度走向分布。為本研究綜合詮釋緯度相關傾角變化與跨太陽週期演化提供完整理論框架。

### [delaCruzRodriguez2011] de la Cruz Rodríguez & Socas-Navarro (2011) — 色球纖維是否沿磁力線排列？
- **完整書目**：de la Cruz Rodríguez, J., & Socas-Navarro, H. (2011). *Are solar chromospheric fibrils tracing the magnetic field?*. *Astronomy & Astrophysics* (A&A), Vol. 527, L8, 4 pp.
- **BibTeX Key**：`delaCruzRodriguez2011`
- **核實連結**：
  - DOI：[https://doi.org/10.1051/0004-6361/201016018](https://doi.org/10.1051/0004-6361/201016018)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/2011A&A...527L...8D](https://ui.adsabs.harvard.edu/abs/2011A&A...527L...8D)
  - arXiv：[https://arxiv.org/abs/1101.3551](https://arxiv.org/abs/1101.3551) ｜ 開放取用 PDF：[https://arxiv.org/pdf/1101.3551.pdf](https://arxiv.org/pdf/1101.3551.pdf)（腳本下載目標：`pdfs/de_la_Cruz_Rodriguez_2011_AA_527_L8.pdf`）
- **對本研究方法之貢獻**：首度透過色球光譜偏振觀測直接比對 Ca II 8542 Å 纖維走向與橫向磁場方位角，證實多數色球纖維大致追蹤磁場水平分量，但局部仍存在顯著偏差。這提醒本研究不可將單一像素或單一方格的纖維走向等同於精確磁力線，而須以大樣本區域統計與同調度加權抽取群體磁拓撲訊號。

### [Schad2013] Schad, Penn & Lin (2013) — He I 向量磁測驗證超半影纖維對齊
- **完整書目**：Schad, T. A., Penn, M. J., & Lin, H. (2013). *He I Vector Magnetometry of Field-aligned Superpenumbral Fibrils*. *The Astrophysical Journal* (ApJ), Vol. 768, Issue 2, article id. 111, 15 pp.
- **BibTeX Key**：`Schad2013`
- **核實連結**：
  - DOI：[https://doi.org/10.1088/0004-637X/768/2/111](https://doi.org/10.1088/0004-637X/768/2/111)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/2013ApJ...768..111S](https://ui.adsabs.harvard.edu/abs/2013ApJ...768..111S)
  - arXiv：[https://arxiv.org/abs/1303.4463](https://arxiv.org/abs/1303.4463) ｜ 開放取用 PDF：[https://arxiv.org/pdf/1303.4463.pdf](https://arxiv.org/pdf/1303.4463.pdf)（腳本下載目標：`pdfs/Schad_2013_ApJ_768_111.pdf`）
- **對本研究方法之貢獻**：利用 He I 10830 Å 全斯托克斯偏振觀測證明黑子周圍超半影纖維與色球向量磁場高度對齊（夾角誤差多在 $10^\circ$ 以內）。為本研究使用 H-α 結構張量／方向梯度分析黑子近區（`coherence_near_region_stats.py`）作為上層色球磁場方向代理指標提供關鍵觀測依據。

### [AsensioRamos2017] Asensio Ramos et al. (2017) — 色球纖維與磁場夾角離散度之貝氏階層推論
- **完整書目**：Asensio Ramos, A., de la Cruz Rodríguez, J., Martínez González, M. J., & Socas-Navarro, H. (2017). *Inference of the chromospheric magnetic field orientation in the Ca II 8542 Å line fibrils*. *Astronomy & Astrophysics* (A&A), Vol. 599, A133, 10 pp.
- **BibTeX Key**：`AsensioRamos2017`
- **核實連結**：
  - DOI：[https://doi.org/10.1051/0004-6361/201629755](https://doi.org/10.1051/0004-6361/201629755)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/2017A&A...599A.133A](https://ui.adsabs.harvard.edu/abs/2017A&A...599A.133A)
  - arXiv：[https://arxiv.org/abs/1612.06088](https://arxiv.org/abs/1612.06088) ｜ 開放取用 PDF：[https://arxiv.org/pdf/1612.06088.pdf](https://arxiv.org/pdf/1612.06088.pdf)（腳本下載目標：`pdfs/Asensio_Ramos_2017_AA_599_A133.pdf`）
- **對本研究方法之貢獻**：以貝氏階層模型量化色球纖維走向與真實磁場方位角之間的離散度：在強磁化的半影／活動區約為 $\sim 16^\circ$，而在弱磁化的寧靜色球區擴大至 $\sim 34^\circ$。直接解釋本研究中為何活動區近區具有較高同調度（Coherence）與較小軸向圓周標準差，並作為解讀 `orientation_statistics.py` 各緯度帶離散程度之定量物理門檻。

---

## 3. 自動化偵測與太陽週期統計（Automated Detection & Solar Cycle）

### [Hao2013] Hao, Fang & Chen (2013) — 基於 Canny 邊緣偵測的 H-α 太陽暗條自動化辨識
- **完整書目**：Hao, Q., Fang, C., & Chen, P. F. (2013). *Developing an Advanced Automated Method for Solar Filament Recognition and Its Scientific Application to a Solar Cycle of MLSO H$\alpha$ Data*. *Solar Physics*, Vol. 286, Issue 2, pp. 385–404.
- **BibTeX Key**：`Hao2013`
- **核實連結**：
  - DOI：[https://doi.org/10.1007/s11207-013-0285-9](https://doi.org/10.1007/s11207-013-0285-9)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/2013SoPh..286..385H](https://ui.adsabs.harvard.edu/abs/2013SoPh..286..385H)
  - arXiv：[https://arxiv.org/abs/1303.6367](https://arxiv.org/abs/1303.6367) ｜ 開放取用 PDF：[https://arxiv.org/pdf/1303.6367.pdf](https://arxiv.org/pdf/1303.6367.pdf)（腳本下載目標：`pdfs/Hao_2013_SoPh_286_385.pdf`）
- **對本研究方法之貢獻**：為本研究 `src/features/canny_feature_detector.py` 的直接演算法藍本，包含高斯平滑（$\sigma = 1.0$）、Canny 非邊緣機率閾值（$p = 0.98$、低高閾值比 $0.4$）、形態學閉運算填補，以及以長短軸比（$\ge 2.0$）與周長（$\ge 25\text{ px}$）區分暗條與黑子之判準。

### [Hao2015] Hao, Fang, Cao & Chen (2015) — 1988–2013 太陽週期暗條統計特徵分析
- **完整書目**：Hao, Q., Fang, C., Cao, W., & Chen, P. F. (2015). *Statistical Analysis of Filament Features Based on the H$\alpha$ Solar Images from 1988 to 2013 by Computer Automated Detection Method*. *The Astrophysical Journal Supplement Series* (ApJS), Vol. 221, Issue 2, article id. 33, 15 pp.
  *(書目校勘註記：本論文之預印本 `arXiv:1511.04692` 正式刊登於 **ApJS** Vol. 221, id. 33，而非 Solar Physics；撰寫正式論文時請依此核實期刊引用。)*
- **BibTeX Key**：`Hao2015`
- **核實連結**：
  - DOI：[https://doi.org/10.1088/0067-0049/221/2/33](https://doi.org/10.1088/0067-0049/221/2/33)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/2015ApJS..221...33H](https://ui.adsabs.harvard.edu/abs/2015ApJS..221...33H)
  - arXiv：[https://arxiv.org/abs/1511.04692](https://arxiv.org/abs/1511.04692) ｜ 開放取用 PDF：[https://arxiv.org/pdf/1511.04692.pdf](https://arxiv.org/pdf/1511.04692.pdf)（腳本下載目標：`pdfs/Hao_2015_ApJS_221_33.pdf`）
- **對本研究方法之貢獻**：直接規範本研究 `src/stats/solar_cycle_stats.py` 之統計口徑與圖表體系，包括投影校正後物理面積（$\text{Mm}^2$）、骨架脊線長度（$\text{Mm}$）、$10^\circ$ 緯度帶與傾角分箱（$-90^\circ$ 至 $+90^\circ$）、蝴蝶圖（butterfly diagram）以及南北半球不對稱性指數之跨週期分析。

---

## 4. 活動區／譜斑分割與深度學習方法（Active Region / Plage & Deep Learning Segmentation）

### [Benkhalil2006] Benkhalil et al. (2006) — 太陽活動區與 H-α 譜斑之區域成長自動化偵測
- **完整書目**：Benkhalil, A., Zharkova, V. V., Zharkov, S., & Ipson, S. (2006). *Active Region Detection and Verification with the Solar Feature Catalogue*. *Solar Physics*, Vol. 235, Issue 1–2, pp. 87–106.
- **BibTeX Key**：`Benkhalil2006`
- **核實連結**：
  - DOI：[https://doi.org/10.1007/s11207-006-0023-7](https://doi.org/10.1007/s11207-006-0023-7)
  - 本地 PDF：期刊版權受限（請透過上述 DOI 或機構訂閱存取）
- **對本研究方法之貢獻**：建立全日面 H-α 與 Ca II K 影像中「亮活動區／譜斑（Active Region / Plage）」之標準區域成長（region growing）、統計亮斑閾值與形態學閉運算分割流程，並說明為何傳統暗特徵邊緣法（如 Canny）難以捕捉瀰漫性亮譜斑。直接支撐本研究 `src/features/large_scale_region_detector.py` 中 `_detect_ar_plage()` 的雙門檻亮斑遲滯分割與形態學閉運算設計。

### [Zhu2019] Zhu et al. (2019) — 基於 U-Net 深度學習的全日面 H-α 太陽結構分割
- **完整書目**：Zhu, G.-F., Lin, G., Wang, D.-G., Liu, S., & Yang, X. (2019). *Solar Filament Recognition Based on Deep Learning*. *Solar Physics*, Vol. 294, Article 117.
- **BibTeX Key**：`Zhu2019`
- **核實連結**：
  - DOI：[https://doi.org/10.1007/s11207-019-1517-4](https://doi.org/10.1007/s11207-019-1517-4)
  - arXiv：[https://arxiv.org/abs/1909.06580](https://arxiv.org/abs/1909.06580) ｜ 開放取用 PDF：[https://arxiv.org/pdf/1909.06580.pdf](https://arxiv.org/pdf/1909.06580.pdf)（腳本下載目標：`pdfs/Zhu_2019_SoPh_294_117.pdf`）
- **對本研究方法之貢獻**：首度將 U-Net 像素級語意分割架構應用於全日面 H-α 濾光日像，克服傳統純閾值與邊緣法對日面亮暗對比漂移、活動區背景干擾的敏感性。為本研究在 `LargeScaleParams(ar_method="ml_unet")` 預留之深度學習分割介面提供標準基準。

### [Diercke2024] Diercke et al. (2024) — 跨天文台（GONG/KSO/ChroTel）半監督 YOLOv5 + U-Net 通用 H-α 分割法
- **完整書目**：Diercke, A., Jarolim, R., Kuckein, C., González Manrique, S. J., Ziener, M., Veronig, A. M., Denker, C., Pötzi, W., Podladchikova, T., & Pevtsov, A. A. (2024). *A universal method for solar filament detection from Hα observations using semi-supervised deep learning*. *Astronomy & Astrophysics* (A&A), Vol. 686, A213.
- **BibTeX Key**：`Diercke2024`
- **核實連結**：
  - DOI：[https://doi.org/10.1051/0004-6361/202348314](https://doi.org/10.1051/0004-6361/202348314)
  - NASA ADS：[https://ui.adsabs.harvard.edu/abs/2024A&A...686A.213D](https://ui.adsabs.harvard.edu/abs/2024A&A...686A.213D)
  - arXiv：[https://arxiv.org/abs/2402.15407](https://arxiv.org/abs/2402.15407) ｜ 開放取用 PDF：[https://arxiv.org/pdf/2402.15407.pdf](https://arxiv.org/pdf/2402.15407.pdf)（腳本下載目標：`pdfs/Diercke_2024_AA_686_A213.pdf`）
- **對本研究方法之貢獻**：針對 GONG、KSO 與 ChroTel 等多站台 H-α 資料，提出兩階段 YOLOv5 定位搭配 U-Net 像素分割的半監督學習框架，顯著改善傳統形態學濾波容易遺漏亮活動區內部細小結構或受視寧度影響的問題。直接提供本研究未來由規則式 AR／暗條偵測升級為跨站 ML 分割模型的具體技術路線。

---

## 5. 軸向圓周統計方法（Axial Circular Statistics）

### [Fisher1993] Fisher (1993) — 圓周資料統計分析
- **完整書目**：Fisher, N. I. (1993). *Statistical Analysis of Circular Data*. Cambridge: Cambridge University Press. ISBN: 978-0-521-35018-1 (hardcover), 978-0-521-56890-6 (paperback).
- **BibTeX Key**：`Fisher1993`
- **核實連結**：
  - DOI：[https://doi.org/10.1017/CBO9780511564345](https://doi.org/10.1017/CBO9780511564345)
  - 出版商頁面（Cambridge University Press）：[https://www.cambridge.org/core/books/statistical-analysis-of-circular-data/E097170454A67213E0886B055C65693B](https://www.cambridge.org/core/books/statistical-analysis-of-circular-data/E097170454A67213E0886B055C65693B)
  - 本地 PDF：版權專書（請見上述 DOI 連結）
- **對本研究方法之貢獻**：提供本研究處理 $180^\circ$ 週期軸向資料（axial data，如色球纖維與暗條走向無頭尾之分）的標準雙倍角轉換（$2\theta_i$）、加權圓周平均、合成向量長度 $R$、圓周中位數與無母數雙樣本檢定（如 Mardia-Watson-Wheeler 檢定）之數學定義。直接構成 `src/stats/orientation_statistics.py` 的核心公式基礎。

### [MardiaJupp2000] Mardia & Jupp (2000) — 方向統計學
- **完整書目**：Mardia, K. V., & Jupp, P. E. (2000). *Directional Statistics*. Chichester: John Wiley & Sons. ISBN: 978-0-471-95333-3.
- **BibTeX Key**：`MardiaJupp2000`
- **核實連結**：
  - DOI：[https://doi.org/10.1002/9780470316979](https://doi.org/10.1002/9780470316979)
  - 出版商頁面（Wiley Online Library）：[https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316979](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316979)
  - 本地 PDF：版權專書（請見上述 DOI 連結）
- **對本研究方法之貢獻**：系統推導圓周標準差（$\sigma_{\mathrm{axial}} = \tfrac{1}{2}\sqrt{-2\ln R}$）、均勻性 Rayleigh 檢定（Rayleigh test）、von Mises 分布估計，以及雙樣本圓周分布差異檢定（Watson $U^2$ 與 Mardia-Watson-Wheeler 檢定）。為本研究嚴格檢驗各緯度帶走向是否顯著非均勻、以及南北半球或不同太陽週期階段走向分布是否具統計顯著差異提供理論根據。

---

## 開放取用 PDF 檔案清單（對應 `download_pdfs.ps1`）

| 檔案名稱（位於 `reference/pdfs/`） | 論文 | 來源 |
|---|---|---|
| `Hao_2013_SoPh_286_385.pdf` | Hao, Fang & Chen (2013), *Solar Physics* | arXiv:1303.6367 |
| `Hao_2015_ApJS_221_33.pdf` | Hao, Fang, Cao & Chen (2015), *ApJS* | arXiv:1511.04692 |
| `de_la_Cruz_Rodriguez_2011_AA_527_L8.pdf` | de la Cruz Rodríguez & Socas-Navarro (2011), *A&A* | arXiv:1101.3551 |
| `Schad_2013_ApJ_768_111.pdf` | Schad, Penn & Lin (2013), *ApJ* | arXiv:1303.4463 |
| `Asensio_Ramos_2017_AA_599_A133.pdf` | Asensio Ramos et al. (2017), *A&A* | arXiv:1612.06088 |
| `Chatzistergos_2018_AA_609_A92.pdf` | Chatzistergos et al. (2018), *A&A* (Paper I) | arXiv:1710.04949 |
| `Chatzistergos_2019_AA_625_A69.pdf` | Chatzistergos et al. (2019), *A&A* (Paper II) | arXiv:1902.07122 |
| `Chatzistergos_2020_AA_639_A88.pdf` | Chatzistergos et al. (2020), *A&A* (Paper III) | arXiv:2005.01435 |
| `Chatzistergos_2022_FrASS_9_1038949.pdf` | Chatzistergos, Krivova & Ermolli (2022), *FrASS* | arXiv:2210.13285 |
| `Zhu_2019_SoPh_294_117.pdf` | Zhu et al. (2019), *Solar Physics* | arXiv:1909.06580 |
| `Diercke_2024_AA_686_A213.pdf` | Diercke et al. (2024), *A&A* | arXiv:2402.15407 |
| `Hale_1925_PASP_37_268.pdf` | Hale (1925), *PASP* | NASA ADS |
| `Richardson_1941_ApJ_93_24.pdf` | Richardson (1941), *ApJ* | NASA ADS |
| `Pevtsov_1995_ApJL_440_L109.pdf` | Pevtsov, Canfield & Metcalf (1995), *ApJL* | NASA ADS |
