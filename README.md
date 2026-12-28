# 工位人員分析：人形偵測、人員追蹤、骨架偵測

對應《單一工位作業順序檢查 PoC 規格》的全身鏡頭部分。輸出的骨架紀錄是下一步時序模型（LSTM／TCN／ST-GCN）的輸入。

目前**不包含**：動作辨識、SOP 順序判斷、檯面零件偵測、NX Witness 串接。

## 安裝

需要 Python 3.12，以及 Microsoft Visual C++ 執行元件（x64）。缺少後者時，PyTorch 會出現 `DLL load failed`，可用 `winget install --id Microsoft.VCRedist.2015+.x64 -e` 安裝。

在專案資料夾內執行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\yolo.exe settings sync=False
```

- 有 NVIDIA 顯示卡時，先依 [PyTorch 官網](https://pytorch.org) 安裝 CUDA 版的 torch 和 torchvision，再裝 `requirements.txt`。
- 最後一行會關閉 Ultralytics 預設開啟的使用統計回傳。
- 第一次執行時會自動從 GitHub 下載官方模型（`yolo26s.pt` 約 20 MB、`yolo26s-pose.pt` 約 23 MB）。現場不能連外網時，先下載好放在專案資料夾。

## 執行

1. 在 `config/stations.yaml` 設定每個工位的影像來源和地面範圍（`zone`）。
2. 用環境變數提供影像來源。帳號密碼只放在環境變數，不要寫進設定檔。

```powershell
$env:STATION_1_SOURCE = "videos\station1.mp4"
.\.venv\Scripts\python.exe run.py --mode pose --station station_1 --show
```

| 模式 | 功能 | 使用的模型 |
|---|---|---|
| `--mode detect` | 人形偵測 | `yolo26s.pt` |
| `--mode track` | 人形偵測＋追蹤編號＋鎖定作業員 | `yolo26s.pt` |
| `--mode pose` | 以上全部＋骨架 | `yolo26s-pose.pt` 或自訓模型 |

正式使用只需要 `pose`，骨架模型本身就會輸出人框。另外兩種模式用來分開檢查是哪一段出問題。

其他選項：`--save-video` 另存畫上結果的影片、`--max-seconds 60` 只跑前 60 秒、不加 `--station` 就同時執行所有工位。

### 畫面怎麼看

- 綠色是已鎖定的作業員，灰色是其他人，橘色多邊形是工位範圍。
- 腳邊的橘點代表系統認為人站的位置。**實心**是用腳算的；**空心**代表腳被擋住，改用人框底部，位置較不準。
- 左上角是狀態：`locked` 已鎖定、`holding` 短暫看不到、`confirming` 確認中、`ambiguous` 有多人分不清楚、`empty` 沒有人。
- 工位範圍要比作業員實際走動的範圍大一點。畫得太剛好，人站在邊緣時會反覆進出，一直無法鎖定。

### 速度參考

沒有 GPU 的 Xeon Silver 4208 上，`yolo26s-pose` 每張約 0.25 秒（約 4 fps），同時跑兩個工位約 0.4～0.5 秒，只夠功能測試。要達到每個工位 15 fps 需要 NVIDIA GPU。

### 結果檔

`output/<工位>_<模式>_<時間>.jsonl`，第一行是說明，之後每張畫面一行：時間、狀態、作業員編號，以及每個人的框、站立位置和關節點（像素座標與信心值）。

## 自訓 21 點骨架模型

官方 17 點，加上左右手掌中心和左右腳尖。

### 1. 抽圖並預標

```powershell
.\.venv\Scripts\python.exe label_tool.py extract videos\station1_op1.mp4 --batch b01 --station station_1 --person op1 --preview
```

- 每 2 秒看一張，姿勢和已選畫面太像的會略過，每段影片最多選 200 張。可用 `--every`、`--min-change`、`--max-images` 調整。
- `--person` 是作業員的**匿名代號**，用來區分訓練和驗證資料，不要填姓名或工號。同一批可以分次加入不同影片。
- 預設用官方最大的 `yolo26x-pose.pt`（約 120 MB，第一次使用時自動下載）。沒有 GPU 時較慢，可改用 `--weights yolo26s-pose.pt`。有了自訓模型後，用它預標下一批會更省力。
- `--preview` 會另存畫上結果的圖片：白點是模型有把握的，橘圈是待確認的。

結果在 `labeling/b01`。官方模型沒有手掌和腳尖，這 4 點只是放在大概的位置，**一定要人工拖到正確的地方**。

### 2. 在 CVAT 修正

[CVAT](https://github.com/cvat-ai/cvat) 是開源標註軟體，可以架在自己的主機。圖片裡看得到作業員的臉，沒有客戶同意時不要上傳到雲端版。

1. 建立工作，在標籤的 **Raw** 分頁貼上 `cvat_labels.json` 的內容，再上傳 `images` 裡的所有圖片。
2. 在工作選單選 **Upload annotations**，格式選 **Ultralytics YOLO Pose 1.0**，檔案選 `cvat_annotations.zip`。這會蓋掉工作裡已有的標註，所以只在開始修正前做一次。
3. 逐張修正。待確認的點會標成「遮住」（occluded）：
   - 位置不對就拖到正確的地方；位置剛好正確就取消「遮住」。
   - 完全沒動過的待確認點，匯回時不列入訓練。
   - 畫面裡每個人都要標，漏掉的人要新增，誤判的要刪除。
   - 左右以作業員本人為準，不是畫面的左右。
4. 選 **Export task dataset**，格式同樣選 **Ultralytics YOLO Pose 1.0**，不必勾選儲存圖片。

### 3. 匯回資料集

```powershell
.\.venv\Scripts\python.exe label_tool.py import exports\b01.zip --batch b01 --val op3
```

`--val` 後面是放進驗證資料的作業員，其他人都進訓練資料；這一批都不放驗證時，只寫 `--val`。訓練和驗證要用**不同作業員**，否則成績會偏高，同一人出現在兩邊時程式會拒絕。

程式會還原人框（CVAT 匯出的人框只包住關節點），並列出略過的點和圖片。沒有修正過的圖不會放進資料集，全部改好後再匯出、匯入一次即可。

資料集的格式如下，用其他工具標註時照這個格式放即可：

```text
images/train/*.jpg    labels/train/*.txt
images/val/*.jpg      labels/val/*.txt
```

每人一行，共 68 個數值：`0 中心x 中心y 寬 高`，接著 21 組 `x y 可見度`。座標換算成 0～1，順序見 `config/pose21.yaml`。

### 4. 檢查並訓練

先檢查，再訓練（建議顯示記憶體 16 GB 以上的 NVIDIA 顯示卡）：

```powershell
.\.venv\Scripts\python.exe train_pose.py --check-only
.\.venv\Scripts\python.exe train_pose.py --epochs 100 --batch 16 --device 0
```

把 `best.pt` 的路徑填到 `config/stations.yaml` 的 `model.pose`。程式會自動辨認 17 點或 21 點。

追蹤器不需要訓練。要比較時，把 `model.tracker` 改成 `bytetrack.yaml`。

## 測試

```powershell
.\.venv\Scripts\python.exe -m unittest discover tests
```

這些測試用假模型檢查邏輯，不代表實際偵測準確率。

## 版本紀錄

程式用 Git 管理。改完並通過測試後，存成一筆紀錄：

```powershell
git status
git add -A
git commit -m "說明這次改了什麼"
```

`git log --oneline` 列出所有紀錄，`git restore <檔案>` 把檔案還原成上一筆紀錄的內容（還沒存的修改會消失）。

作業員影像、骨架資料、標註資料和模型檔都不會存進 Git（見 `.gitignore`），需要另外備份。

## 注意事項

- **授權**：Ultralytics 採 AGPL-3.0。交付給客戶或不公開原始碼時需要企業授權，[官方說明](https://www.ultralytics.com/license)也把內部研發列在範圍內。
- **隱私**：不做人臉辨識；結果檔只有骨架座標和匿名編號。`--save-video` 會留下看得到人的影片，需依和客戶約定的期限刪除。`labeling` 和 `datasets` 裡的圖片也看得到臉，同樣要依期限刪除。
- **編號不是身分**：人離開再回來時編號可能改變，不能用來統計個人績效。
