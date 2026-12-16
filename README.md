# 停車場車牌即時掃描（原型）

執勤人員用手機打開網頁，按一次「開始掃描」並允許相機權限後，將鏡頭對準車牌，
畫面即時顯示 **會員車（綠）／非會員車（紅）／掃描中（黃）**，不需要拍照動作。

## 操作方式

1. 用手機瀏覽器開啟本頁（需 HTTPS，GitHub Pages 即符合），輸入存取碼進入
   （可勾選記住這台手機，之後不用再輸入）。
2. 等狀態列顯示「模型就緒」後，按「開始掃描」並允許相機權限。
3. 將車牌對準畫面中央框框、保持穩定約 1 秒，結果會自動鎖定並震動提示。
4. 車輛離開畫面後自動重置，可直接掃下一台。
5. 辨識不確定時，可按「手動查詢」輸入車牌末四碼（或完整車牌）查詢。
6. 夜間若手機支援，畫面會出現「手電筒」按鈕（iPhone Safari 多半不支援）。
7. 偵測到非會員車時，「拍照存證」按鈕會變紅閃爍；按下即擷取目前畫面，
   燒上時間與車牌結果後存到手機（分享選單選「儲存影像」，或自動下載），
   不需離開網頁，掃描會繼續進行。

## 白名單與存取碼

白名單以存取碼加密（PBKDF2 + AES-GCM）存放在 `whitelist.enc.json`，
repo 中看不到原始車牌；輸入正確存取碼後才在手機記憶體中解密比對。

更新名單或更換存取碼：準備一行一台車牌的文字檔，執行

```bash
node tools/encrypt-whitelist.mjs <存取碼> --file plates.txt
```

重新產生 `whitelist.enc.json` 後推送即可。原始名單檔案請勿放進 repo。

## 隱私

- **影格不儲存、不上傳**：鏡頭影格只在瀏覽器記憶體中即時分析，
  分析完即被下一格覆蓋，伺服器不會收到影像。只有執勤人員主動按
  「拍照存證」時，才會把該張照片存到自己的手機。
- 辨識模型與白名單會下載到手機執行，之後可由瀏覽器快取。
- 本頁不蒐集任何個人資料；白名單僅含車牌號碼。

## 技術與模型來源

- 推論引擎：[onnxruntime-web](https://github.com/microsoft/onnxruntime) 1.23.2（CDN 載入），
  優先 WebGPU、備援 WASM，全部在手機瀏覽器內執行，零伺服器成本。
- 車牌偵測模型：YOLOv9-t 384（yolo-v9-t-384-license-plates-end2end）
  來自 [ankandrew/open-image-models](https://github.com/ankandrew/open-image-models)，MIT 授權
  （見 `models/LICENSE-open-image-models.txt`）。
- 車牌 OCR 模型：fast-plate-ocr cct-s-v2-global-model
  來自 [ankandrew/fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr)，MIT 授權
  （見 `models/LICENSE-fast-plate-ocr.txt`），
  設定檔 `models/plate_config.yaml`（輸入 128×64 RGB、10 字元槽、字元集 0-9A-Z 與 pad `_`）。
- 模型檔（合計約 13 MB）放在本 repo 的 `models/` 目錄，由 GitHub Pages 提供。
  已核對 SHA-256 與官方 GitHub Release 檔案完全相同：
  偵測 `888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8`、
  OCR `384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b`。
- 授權備註：OCR 模型權重為 MIT；偵測模型專案為 MIT，但其 YOLOv9 訓練來源為 GPL，權重授權有灰色地帶（作者公開說明）。本工具為內部使用，授權檔與來源標示均保留於 repo。
- 後處理：台灣車牌格式校正（位置感知字元修正）、連續影格投票、
  白名單完全比對與差 1 碼接近比對；非會員判定採較高信心門檻，避免誤判會員。

## 已知限制

- 夜間、強反光、車牌髒污或角度過斜時辨識率會下降，請靠近並正對車牌。
- 舊式車牌、機車車牌格式已盡量容忍，但仍以新式汽車車牌（前三碼英文後四碼數字）最準。
- iPhone Safari 不支援網頁手電筒控制；相機權限需在 HTTPS 下開啟。
- 連續掃描會耗電，長時間執勤建議接行動電源；頁面切到背景會自動暫停推論。
- 存取碼保護的是白名單內容與頁面使用；知道存取碼的人即可使用，請妥善保管並定期更換。
