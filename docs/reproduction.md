# 重現指南

<a id="release"></a>
## 先選擇要驗證的內容

只想看現有結果，請用瀏覽器開啟 [results/index.html](../results/index.html)。保留同層的 `videos/`，不需要安裝模擬器。想了解數據的適用範圍，可讀[實驗條件與反例](assumptions.md)。

以下指令在含有 `run.sh` 的專案根目錄執行。環境需求見 [README](../README.md#reproduce-the-environment)。首次建置需要網路。每次啟動會檢查映像並在前景執行。`setup` 只在終端顯示結果，其餘工作各建一個獨立輸出目錄。若從 ZIP 解壓後無執行權限，將 `./run.sh` 換成 `bash run.sh`。

<a id="entry-points"></a>
## 依目的選一條指令

| 指令 | 實際工作 |
|---|---|
| `./run.sh setup` | 檢查套件、rlkit 版本、CUDA 計算與 MuJoCo 步進 |
| `./run.sh evaluate` | 固定 PD 與隨附兩份模型。跑 390 個擾動回合和 21 個原始回合，產生報告並逐回對照 |
| `./run.sh demo` | 只重跑 21 個原始回合，使用 EGL 重錄七支同步三欄影片和一支總覽 |
| `./run.sh reproduce --check` | 兩組各訓練 2,100 步，再以各自的 Best、Final 重跑七個原始起點 |
| `./run.sh train phase9` 或 `./run.sh train phase14a` | 單組短測後從零訓練 500,000 步。只做短測可在尾端加 `--check` |
| `./run.sh reproduce` | 先短測兩組，再各自從零訓練 500,000 步，最後對 Best 和 Final 各做 411 回合三方評估 |

執行期間請保留前景終端。另開終端，在畫面印出的輸出目錄內用 `tail -f console.log` 追蹤。單組正式訓練至少留 8 GiB，雙組完整重現至少留 18 GiB，均不含 Docker 映像。短測權重不會帶到正式訓練。

<a id="checks"></a>
## 如何核對輸出

1. 找到 `runs/phase15/<指令>/<UTC>/`。先讀 `job_status.txt`。正常結束為 `COMPLETE`，失敗時查 `console.log`。命令、原始碼清單和套件版本分別在 `commands.sh`、`source.sha256`、`versions.txt`。
2. **隨附模型驗證** 開啟新產生的 `index.html`。對照 `verification.json` 的 `reference.identical`，完整驗證應為 411，錄影為 21。執行完成與逐回一致是兩項檢查。若有差異，先核對 `differing`、`first_difference`、環境版本及起始狀態。不同 GPU 或軟體環境可能出現數值差異。
3. **重新訓練** 進入 `phase9/` 或 `phase14a/`。短測用 `checks/`，正式訓練用 `training/`。讀取各自的 `status.txt`、`resolved_config.yaml`、`train.csv`、`eval.csv` 和 `verification.json`。短測狀態為 `CHECK_PASSED`，正式訓練為 `TRAINING_COMPLETE`。使用 `reproduce` 時，另有 `best/index.html` 和 `final/index.html`。
4. **確認權重** 以 `verification.json` 的 `selection.best` 對應 `checkpoints/step_*.pt`。訓練器內的 `best.pt` 依末五拍保持數優先，另記為 `selection.historical`。公開比較採[首次完成優先的選模規則](assumptions.md#phase14)。隨附模型僅用於推論。

[配對設定](../configs/paired_evaluation.yaml)中的 `run` 是原始實驗的出處。執行時只讀隨附模型、設定和參考表，不需要原始訓練目錄。若模型、表格或生效設定與登錄指紋不符，請還原同一版檔案。原始設定中的 `check_steps: 128` 保留於正式紀錄，公開短測長度由 [profile](../src/residual_assembly/training/config.py) 取 2,000 步暖機加 100 步更新。

## 測試與排錯

在有 Docker 的主機可單獨執行 CPU 測試。第一次建置需要網路，測試階段關閉網路。

```bash
docker compose build train
docker compose run --rm --no-deps -T train
```

- 若 GPU 檢查失敗，先確認主機的 `nvidia-smi` 與 Docker 的 GPU 存取。正式重現會要求 CUDA。
- 若套件鎖或 rlkit 版本不一致，執行 `docker compose build train` 後再跑 `./run.sh setup`。
- 錄影另外需要 EGL 和 NVIDIA 圖形驅動。隨附影片可離線播放。短測能驗證環境、網路更新和重載流程，無法證明從頭訓練 500,000 步會得到完全相同的策略。
