# Residual Reinforcement Learning for Contact-Rich Robotic Assembly

**讓 Sawyer 機械臂把積木插進窄槽，殘差強化學習能幫上什麼忙？**

機械臂夾著一塊寬 16 mm 的積木，要在 5 秒內插進兩塊積木之間。槽寬 22 mm，對準時每側只剩 3 mm。從側面靠近時，直接往目標移動可能會卡在入口。

這是用 MuJoCo 和 robosuite 獨立重現的[機械臂插入實驗](https://arxiv.org/abs/1812.03201)。比例微分控制器（PD）根據位置誤差和速度，把手臂帶向目標。強化學習演算法 TD3 則學習每一步該往哪個方向修正幾毫米。這個額外的修正量就是「殘差」。

[下載七個起點的對照影片（MP4，45.5 秒）](https://raw.githubusercontent.com/yuanyifan0625/residual-rl-robotic-assembly/main/results/videos/overview.mp4) · [互動報告開啟方式](#watch) · [實驗結果](#results) · [重跑驗證與訓練](#reproduce-the-environment) · [專案架構](#code-and-provenance)

[![從 +55° 出發，左側的固定 PD 卡在入口，中央與右側加入 TD3 補償後完成插入。](results/comparison.png)](results/videos/angle_pos55.mp4)

**左欄是固定 PD，中、右兩欄都加上了學習到的補償。** 訓練時，中欄的模型（Phase 9）在插入後繼續控制積木，右欄的模型（Phase 14A）一完成就結束該回合。影片中三組都跑滿 5 秒。

<a id="watch"></a>
## 怎麼看影片和互動報告？

**只看成果，有瀏覽器就夠了。** [下載公開版 ZIP](https://github.com/yuanyifan0625/residual-rl-robotic-assembly/archive/refs/heads/main.zip) → 解壓縮 → 進入 `results` 資料夾 → 雙擊 **`index.html`**。網頁可以離線播放，不需要 Docker、GPU 或重新訓練。

在 GitHub 點 [results/index.html](results/index.html) 會看到原始碼。請保留解壓後的目錄結構，網頁會從旁邊的 `videos/` 資料夾載入影片。

**已下載專案**　使用 Ubuntu 桌面時，在專案根目錄（放有 `README.md` 和 `run.sh` 的資料夾）開啟終端，執行這一行。

```bash
xdg-open results/index.html
```

**第一次用 Git 下載**　在 Ubuntu 桌面執行以下三行。

```bash
git clone --depth 1 https://github.com/yuanyifan0625/residual-rl-robotic-assembly.git
cd residual-rl-robotic-assembly
xdg-open results/index.html
```

macOS 可用 `open results/index.html`，Windows PowerShell 可用 `Start-Process .\results\index.html`。只想在 Ubuntu 看總覽影片，可用 `xdg-open results/videos/overview.mp4`。

**第一次看，建議把播放速度調成 0.5×，比較兩個起點。**

1. 選 **+55°**，按播放。左欄的積木卡在右側入口，中、右兩欄都成功插入。
2. 切到 **0°**，再按播放。三組都能插入，單用 PD 的積木中心反而最接近目標，最後只差 **0.92 mm**。

<details>
<summary>直接查看七支單獨影片與 +55° 的量測值</summary>

[−55°](results/videos/angle_neg55.mp4) · [−45°](results/videos/angle_neg45.mp4) · [−30°](results/videos/angle_neg30.mp4) · [0°](results/videos/angle_000.mp4) · [+30°](results/videos/angle_pos30.mp4) · [+45°](results/videos/angle_pos45.mp4) · [+55°](results/videos/angle_pos55.mp4) · [七角總覽](results/videos/overview.mp4)

| +55° 原始起點 | 左欄 · 固定 PD | 中欄 · Phase 9 | 右欄 · Phase 14A |
|---|---:|---:|---:|
| 首次確認完成 | 未完成 | 1.90 秒 | 2.00 秒 |
| 結束時距目標 | 24.30 mm | 1.35 mm | 3.68 mm |
| 整回合側塊峰力 | 20.71 N | 0.39 N | 0.00 N |

影片上的 `STEP PEAK` 是當下 50 毫秒內的側塊峰力，影片下方列的是整個回合的峰力。七支影片使用未加擾動的起點。[影片對應數據](results/nominal.csv)與下方的擾動測試分開計算。

</details>

<a id="results"></a>
## 補償在哪些起點有用？

**固定 PD 在七個訓練角度加上微小偏移後完成 30/70 次，加入兩個模型中的任一個，都能完成 70/70 次。** 這裡使用的是從訓練途中[選出的兩份權重](#what-changed-during-training)。機械臂必須連續五次符合[插入與穩定條件](#completion)，才算完成。

角度決定夾爪從哪裡出發，兩側積木起初都直立。每個角度測十次，每次只對準備位置的 X 目標加上 ±1 mm 以內的隨機偏移。三種策略從相同的物理狀態出發，使用相同的 PD 增益。

| 策略 | 訓練角度完成數 | 內插角度完成數 | 平均末拍誤差（mm） | 平均峰力（N） |
|---|---:|---:|---:|---:|
| 固定 PD | 30/70 | 23/60 | 11.65 ／ 11.23 | 14.49 ／ 12.53 |
| PD + [Phase 9 第 6 組](pretrained/phase9_194k.pt) | **70/70** | **60/60** | **1.81 ／ 1.90** | 1.27 ／ 0.27 |
| PD + [Phase 14A](pretrained/phase14a_475k.pt) | **70/70** | **60/60** | 3.26 ／ 3.21 | **0.13 ／ 0.13** |

誤差與峰力依序列出「訓練角度 ／ 內插角度」，平均包含未完成和零受力的回合。訓練角度是 0°、±30°、±45°、±55°，內插角度是 ±15°、±40°、±50°。

- **完成率**　PD 在訓練角度有 40 個起點未完成，在內插角度有 37 個。兩個模型都能完成這些起點。
- **定位精度**　在 PD 自己能完成的起點，單用 PD 每次都最準。只比較兩個模型時，Phase 9 在全部 130 個起點都更接近目標。
- **接觸力**　Phase 14A 的平均峰力較低，但兩側受力隨時間累積的衝量較大。只看最高瞬間受力，會漏掉接觸持續多久的差異。

**這些結果適用到哪裡？** 兩份模型都從訓練種子 3 選出。訓練角度參與選模，內插角度也曾用於先前實驗。這次驗證的是小幅起點偏移下的表現，還無法推論換一個訓練種子、全新場景或真實機械臂也能達到相同結果。

[逐回合數據](results/evaluation.csv) · [分角摘要](results/summary.csv) · [配對設定](configs/paired_evaluation.yaml) · [驗收紀錄](results/verification.json) · [解讀限制與反例](docs/assumptions.md#limits)

<a id="how-the-arm-learns"></a>
## 機械臂怎麼決定下一步？

Sawyer 七軸機械臂從已夾住積木的狀態開始。控制器每秒決策 20 次，每次稱為一拍。每拍由 MuJoCo 推進 25 個物理步，每步 2 毫秒。

```text
位置誤差、末端速度 → PD 基本位移（每軸最多 10 mm）
位置、手腕力與力矩 → TD3 三軸補償（每軸最多 5 mm）

基本位移 + 補償 → 底層位置控制器 OSC_POSITION → MuJoCo → 下一次觀測
```

例如 PD 要向下移 8 mm，模型建議往右移 2 mm、往上修正 1 mm，合成指令就是往右 2 mm、向下 7 mm。實際移動量還取決於手臂動態與接觸。只用 PD 時，三軸補償都設為零。

TD3 的策略網路（Actor）根據 21 維觀測輸出補償。訓練時加入探索雜訊，將狀態、正規化後的補償動作、獎勵、下一個狀態與終止訊號存入經驗回放緩衝區，供兩個價值網路（Critic）學習。評估時固定模型、關閉探索，每回合跑滿 100 拍（5 秒）。[神經網路與資料流](docs/td3_networks.md)

<a id="completion"></a>
### 怎樣算完成一次插入？

以下條件必須同時連續成立五拍，才記為首次完成。另查第 96–100 拍是否全部合格，記為末五拍保持。上表這批模型的完成數與保持數相同。

- 兩根指尖都量到正法向力，插入塊底面中心位於兩側積木之間。
- 插入深度至少 15 mm，積木中心與目標的三維距離不超過 5 mm。
- 每塊側邊積木的傾角不超過 5°，水平位移不超過 5 mm。

全程維持閉爪指令，未測試放手後積木能否站穩。

<a id="what-changed-during-training"></a>
## 最佳模型和訓練結束時的表現差多少？

兩組各訓練 50 萬步，都沒有額外的成功獎勵。主要差別是**完成後是否繼續收集這一回合的動作**。Phase 9 繼續到第 100 拍，Phase 14A 在首次確認完成時結束訓練回合。

![兩組模型在 50 萬步訓練中的七角首次完成率與平均回報](results/training_curves.png)

| 訓練方式 | 選出的最佳模型（Best） | 50 萬步完成數 | 50 萬步保持數 | 七角全過的評估輪數 |
|---|---:|---:|---:|---:|
| Phase 9 · 完成後繼續 | 第 194,000 步 | 4/7 | 4/7 | 63/500 |
| Phase 14A · 完成即結束 | 第 475,000 步 | 1/7 | 0/7 | 6/500 |

**影片展示的是訓練途中選出的模型。** 訓練到最後一步（Final）時，兩組在原始七個角度都未能維持全數完成。最佳時刻的成績不能代表整段訓練的穩定性。

<details>
<summary>選模規則、曲線與原始資料</summary>

每 1,000 步關閉探索，從相同七個起點評估。依序比較首次完成數、末五拍保持數、平均未折扣回報，仍同分則取較早的模型。圖上每點平均連續十輪評估，排除第 0 步。相鄰評估來自同一次訓練，七角全過的輪數代表出現頻率。[兩組共 1,002 輪評估，含初始化](pretrained/panels.csv)

</details>

<a id="reproduce-the-environment"></a>
## 如何重跑驗證或從零訓練？

只想看影片可直接回到[互動報告的開啟方式](#watch)。執行模擬需要 Linux x86-64、Bash、Docker Engine、Docker Compose、支援 CUDA 12.6 的 NVIDIA GPU 與 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)。首次建置映像需要網路，後續工作在斷網容器中執行。

### 用隨附的兩份模型重跑驗證

在專案根目錄執行以下指令。程式會自動建置缺少的映像，載入兩份模型，並與固定 PD 比較。若解壓 ZIP 後沒有執行權限，可改用 `bash run.sh evaluate`。

```bash
./run.sh evaluate
```

共執行 411 回合，包含 130 個擾動起點 × 3 種策略，以及 7 個影片起點 × 3 種策略。終端會印出此次輸出目錄 `runs/phase15/evaluate/<UTC>/`。開啟該目錄的 `index.html` 查看新結果，原本的 `results/index.html` 保持不變。

`job_status.txt` 顯示 `COMPLETE` 代表流程完成。再看 `verification.json` 的 `reference.identical`，數值為 411 才表示所有回合與隨附紀錄逐欄及檔案指紋相符。不同硬體若有數值差異，另見 `differing` 和 `first_difference`。

### 從零訓練

建議先跑短測。兩組各執行 2,100 步，確認訓練、權重重載和七角評估可以串起來。

```bash
./run.sh reproduce --check
```

| 想做的事 | 在專案根目錄執行 |
|---|---|
| 單獨檢查環境、CUDA 和 MuJoCo | `./run.sh setup` |
| 重錄七個角度與總覽影片（需 EGL） | `./run.sh demo` |
| 訓練 Phase 9，固定每回合 100 拍 | `./run.sh train phase9` |
| 訓練 Phase 14A，完成即結束該回合 | `./run.sh train phase14a` |
| 依序訓練兩組，分別評估新選出的 Best 與 Final | `./run.sh reproduce` |

正式訓練從全新網路和空的經驗回放緩衝區開始。單組至少預留 8 GiB，兩組至少 18 GiB，另計 Docker 映像。隨附的[兩份模型](pretrained/manifest.json)僅供推論。這次公開版已驗證兩組短測與完整的凍結模型評估，50 萬步結果來自先前訓練。[重現指南、輸出與排錯](docs/reproduction.md#release) · [驗證範圍](docs/reproduction.md#checks)

**查看進度**　啟動後終端會顯示輸出目錄與即時進度。也可以另開終端，進入該次輸出目錄後執行 `tail -f console.log`。

<a id="code-and-provenance"></a>
## 專案架構與程式入口

從 [run.sh](run.sh) 進入 Docker 後，[scripts/reproduce.py](scripts/reproduce.py) 會依指令選擇驗證、錄影或訓練。三者共用相同的模擬環境與 PD 控制器。

```text
residual-rl-robotic-assembly/
├── results/index.html         直接看影片與三方數據
├── pretrained/                兩份推論權重、選模表與設定
├── run.sh                     重現入口
├── scripts/reproduce.py       分派工作、核對結果
├── configs/                   場景、控制器、訓練與配對驗證設定
├── src/residual_assembly/
│   ├── environments/          Sawyer、積木、接觸與觀測
│   ├── controllers/           固定 PD 控制器
│   ├── algorithms/            TD3 與 rlkit 整合
│   ├── training/              從零訓練與選模
│   ├── evaluation/            同起點比較與成功判定
│   └── visualization/         報告與影片
├── tests/                     自動化測試
└── runs/phase15/              執行後在本機產生，每批獨立保存
```

**讀驗證流程**　[起點與模型](configs/paired_evaluation.yaml) → [載入權重、逐一比較](src/residual_assembly/evaluation/release.py) → [確認完成與保持](src/residual_assembly/evaluation/success.py) → [分角統計](results/summary.csv)。

**讀訓練流程**　[選擇訓練設定](src/residual_assembly/training/config.py) → [與環境互動](src/residual_assembly/training/insertion.py) → [更新網路](src/residual_assembly/training/learner.py)。想查指令差異可看[重現指南](docs/reproduction.md#entry-points)。

<details>
<summary>更多程式與設定檔</summary>

| 想了解的部分 | 檔案或模組 |
|---|---|
| Docker 與版本 | [Dockerfile](docker/Dockerfile) · [Compose](compose.yaml) · [套件鎖](requirements/lock.txt) |
| 幾何、控制與訓練參數 | [設定檔](configs) · [參數來源](configs/sources.csv) |
| 建立場景、量測接觸、計算 PD 位移 | [模擬環境](src/residual_assembly/environments) · [控制器](src/residual_assembly/controllers) |
| TD3 網路與訓練迴圈 | [演算法](src/residual_assembly/algorithms) · [兩組訓練流程](src/residual_assembly/training/portable.py) |
| 對齊起點、計分與核對結果 | [三方驗證](src/residual_assembly/evaluation/release.py) · [測試](tests) |
| 產生離線報告與影片 | [視覺化](src/residual_assembly/visualization) |

</details>

## 論文、實作差異與授權

本專案是**獨立重現（Independent Reimplementation）**。控制量相加與距離、傾角獎勵分別依據原論文的式 (5) 和式 (6)，補償策略使用 TD3 學習。

- Johannink 等人，[Residual Reinforcement Learning for Robot Control](https://arxiv.org/abs/1812.03201)，ICRA 2019。
- Fujimoto 等人，[Addressing Function Approximation Error in Actor-Critic Methods](https://proceedings.mlr.press/v80/fujimoto18a.html)，ICML 2018。

場景幾何、預先夾持、PD 微分項、起點、成功判準、較新的 rlkit 實作、CUDA 訓練與步數預算均為[本專案的設計選擇](docs/assumptions.md#phase15)。本次改變夾爪起點，尚未重做原論文的側塊初始旋轉範圍實驗。

主要相依套件為 [rlkit 固定版本](https://github.com/rail-berkeley/rlkit/tree/ac45a9db24b89d97369bef302487273bcc3e3d84)、[MuJoCo 3.3.7](https://github.com/google-deepmind/mujoco/tree/3.3.7)、[robosuite 1.5.2](https://github.com/ARISE-Initiative/robosuite/tree/v1.5.2) 與 [PyTorch 2.6.0 + CUDA 12.6](requirements/lock.txt)。

原創程式碼採 [MIT 授權](LICENSE)。**模型權重與影片保留所有權利**，第三方程式與模擬資產依各自的授權條款使用。詳見 [NOTICE](NOTICE) 與[引用資訊](CITATION.cff)。
