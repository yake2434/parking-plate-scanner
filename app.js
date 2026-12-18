'use strict';
/* 停車場車牌即時掃描（原型）
 * 影格只在瀏覽器記憶體中分析：不拍照、不儲存、不上傳。
 * 偵測：YOLOv9-t 384 車牌偵測 ONNX（open-image-models, MIT）
 * OCR ：fast-plate-ocr cct-s-v2-global-model（MIT）
 *       輸入 [1,64,128,3] uint8 NHWC；輸出 plate [1,10,37] 機率、region [1,66]（不使用）
 */
const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/';
// 模型放在本 repo 的 models/ 目錄（與官方 GitHub Release 逐位元相同，
// SHA-256 已核對：偵測 888397b9…、OCR 384bbbd2…，見 README）。
const DET_URL = 'models/yolo-v9-t-384-license-plates-end2end.onnx';
const OCR_URL = 'models/cct_s_v2_global.onnx';
const ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_'; // plate_config.yaml
const PAD = '_';
const DET_SIZE = 384;
const DET_CONF_MIN = 0.35;      // 偵測信心門檻（官方預設 0.25，現場取稍嚴）
const SCAN_INTERVAL_MS = 220;   // 約每秒 4-5 格，控制耗電
const VOTE_WINDOW = 5;          // 最近幾次 OCR 結果參與投票
const LOCK_VOTES = 3;           // 同一車牌出現次數達門檻才鎖定
const MEMBER_CONF_MIN = 0.72;   // 會員鎖定的平均信心門檻
const NON_CONF_MIN = 0.86;      // 非會員判定更保守
const NEAR_CONF_MIN = 0.80;     // 差 1 碼接近比對的信心門檻
const UNLOCK_NO_PLATE_MS = 2500;

const $ = (id) => document.getElementById(id);
const video = $('camera'), banner = $('banner'), bTitle = $('banner-title'),
      bPlate = $('banner-plate'), bNote = $('banner-note'), statusEl = $('status');
const btnStart = $('btn-start'), btnStop = $('btn-stop'),
      btnTorch = $('btn-torch'), btnManual = $('btn-manual'),
      btnCapture = $('btn-capture');

let detSession = null, ocrSession = null, whitelist = [];
let stream = null, scanning = false, busy = false, timer = null;
let history = [];               // [{plate, raw, conf, at}]
let locked = null;              // {plate, kind, at}
let lastPlateSeenAt = 0, torchOn = false;

const detCanvas = document.createElement('canvas');
detCanvas.width = detCanvas.height = DET_SIZE;
const cropCanvas = document.createElement('canvas');
cropCanvas.width = 128; cropCanvas.height = 64;

function setStatus(t) { statusEl.textContent = t; }
function setBanner(state, title, plate, note) {
  banner.className = 'state-' + state;
  bTitle.textContent = title;
  bPlate.textContent = plate || '';
  bNote.textContent = note || '';
}
// 比對前一律去掉「-」等符號，只比英文與數字（微型電動車牌無連字號，名單輸入位置不一）
function normalize(s) { return (s || '').toUpperCase().replace(/[^A-Z0-9]/g, ''); }
function displayPlate(p) {
  // ABC1234 -> ABC-1234；其餘格式原樣顯示
  return /^[A-Z]{3}\d{4}$/.test(p) ? p.slice(0, 3) + '-' + p.slice(3) : p;
}
function editDistance(a, b) {
  const dp = Array.from({ length: a.length + 1 }, (_, i) => [i, ...Array(b.length).fill(0)]);
  for (let j = 0; j <= b.length; j++) dp[0][j] = j;
  for (let i = 1; i <= a.length; i++)
    for (let j = 1; j <= b.length; j++)
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
                          dp[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
  return dp[a.length][b.length];
}

/* ---------- 台灣車牌格式校正（保守，保留原始結果） ---------- */
const TO_LETTER = { '0': 'O', '1': 'I', '5': 'S', '8': 'B', '2': 'Z', '6': 'G' };
const TO_DIGIT  = { 'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'Z': '2',
                    'S': '5', 'G': '6', 'B': '8', 'A': '4' };
// 常見格式 L=英文 D=數字：新式汽車/機車 LLLDDDD、機車 LLLDDD、
// 舊式汽車 LLDDDD、舊式 DDDDLL、大型重機 LLDDD 等
const PATTERNS = {
  7: ['LLLDDDD', 'LLDDDDD', 'DLLDDDD', 'DDLLDDD'], // LLDDDDD=微型電動車新式牌（如 AL91519，無連字號）
  6: ['LLLDDD', 'LLDDDD', 'DDDLLL', 'DLLDDD', 'DDLLDD', 'DDDDLL'],
  5: ['LLDDD', 'LLLDD', 'DLLDD', 'DDDLL'],
};
function correctPlate(raw) {
  const p = normalize(raw);
  const pats = PATTERNS[p.length];
  if (!pats) return { plate: p, valid: false, fixes: 99 };
  let best = null;
  for (const pat of pats) {
    let out = '', fixes = 0, ok = true;
    for (let i = 0; i < p.length; i++) {
      const c = p[i];
      if (pat[i] === 'L') {
        if (/[A-Z]/.test(c)) out += c;
        else if (TO_LETTER[c]) { out += TO_LETTER[c]; fixes++; }
        else { ok = false; break; }
      } else {
        if (/\d/.test(c)) out += c;
        else if (TO_DIGIT[c]) { out += TO_DIGIT[c]; fixes++; }
        else { ok = false; break; }
      }
    }
    if (ok && (!best || fixes < best.fixes)) best = { plate: out, valid: true, fixes };
  }
  return best || { plate: p, valid: false, fixes: 99 };
}

/* ---------- 白名單比對 ---------- */
function matchWhitelist(plate, conf, raw) {
  // 先比對原始辨識結果：舊車牌格式（如 6GR-786）不應被格式校正改掉
  const rawNorm = raw ? normalize(raw) : '';
  if (rawNorm && whitelist.includes(rawNorm))
    return { kind: 'member', matched: rawNorm, near: false };
  if (whitelist.includes(plate)) return { kind: 'member', matched: plate, near: false };
  // 差 1 碼接近比對：信心夠高、候選唯一、且與次接近候選拉開距離
  if (conf >= NEAR_CONF_MIN && plate.length >= 6) {
    const scored = whitelist.map(w => ({ w, d: editDistance(plate, w) }))
                            .sort((a, b) => a.d - b.d);
    if (scored.length && scored[0].d === 1 &&
        (scored.length === 1 || scored[1].d >= 3))
      return { kind: 'member', matched: scored[0].w, near: true };
  }
  return { kind: 'non', matched: null, near: false };
}

/* ---------- 模型載入 ---------- */
const IS_ANDROID = /Android/i.test(navigator.userAgent);
async function createSession(url) {
  // Android 的 WebGPU 支援參差不齊（部分機型會異常緩慢或結果不穩），
  // 直接用 WASM；其他平台優先 WebGPU、失敗退回 WASM。
  const providers = IS_ANDROID ? ['wasm'] : ['webgpu', 'wasm'];
  try {
    return await ort.InferenceSession.create(url,
      { executionProviders: providers });
  } catch (e) {
    return await ort.InferenceSession.create(url,
      { executionProviders: ['wasm'] });
  }
}
/* ---------- 存取碼與白名單解密 ----------
 * 白名單以存取碼衍生金鑰（PBKDF2 + AES-GCM）加密存放在 whitelist.enc.json，
 * repo 裡看不到原始車牌；輸入正確存取碼才在手機記憶體中解密。
 * 存取碼錯誤時 AES-GCM 驗證會失敗，無法取得名單。 */
const b64ToBytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
async function decryptWhitelist(code) {
  const enc = await (await fetch('whitelist.enc.json')).json();
  const keyMaterial = await crypto.subtle.importKey(
    'raw', new TextEncoder().encode(code), 'PBKDF2', false, ['deriveKey']);
  const key = await crypto.subtle.deriveKey(
    { name: 'PBKDF2', salt: b64ToBytes(enc.salt), iterations: enc.iterations,
      hash: 'SHA-256' },
    keyMaterial, { name: 'AES-GCM', length: 256 }, false, ['decrypt']);
  const plain = await crypto.subtle.decrypt(
    { name: 'AES-GCM', iv: b64ToBytes(enc.iv) }, key, b64ToBytes(enc.data));
  const plates = JSON.parse(new TextDecoder().decode(plain));
  return plates.map(normalize).filter(Boolean);
}
async function tryUnlock(code, remember) {
  const errEl = $('lock-error');
  errEl.textContent = '驗證中…';
  try {
    whitelist = await decryptWhitelist(code);
  } catch (e) {
    errEl.textContent = '存取碼錯誤，請再試一次';
    localStorage.removeItem('plate-scanner-code');
    return false;
  }
  if (remember) localStorage.setItem('plate-scanner-code', code);
  $('lock').hidden = true;
  loadAll();
  return true;
}
$('btn-unlock').addEventListener('click', () =>
  tryUnlock($('lock-input').value.trim(), $('lock-remember').checked));
$('lock-input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') $('btn-unlock').click();
});

async function loadAll() {
  try {
    ort.env.wasm.wasmPaths = ORT_CDN;
    ort.env.wasm.numThreads = 1; // GitHub Pages 無 COOP/COEP，單執行緒最穩定
    setStatus('載入車牌偵測模型（約 7.8 MB）…');
    detSession = await createSession(DET_URL);
    setStatus('載入車牌辨識模型（約 5.3 MB）…');
    ocrSession = await createSession(OCR_URL);
    setStatus('模型就緒，白名單 ' + whitelist.length + ' 台。按「開始掃描」。');
  } catch (e) {
    console.error(e);
    setStatus('模型載入失敗，請檢查網路後重新整理。');
    setBanner('idle', '載入失敗', '', '請檢查網路後重新整理頁面');
  }
}

/* ---------- 偵測 ---------- */
async function detectPlate() {
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh) return null;
  const scale = Math.min(DET_SIZE / vw, DET_SIZE / vh);
  const nw = Math.round(vw * scale), nh = Math.round(vh * scale);
  const ox = (DET_SIZE - nw) / 2, oy = (DET_SIZE - nh) / 2;
  const ctx = detCanvas.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = 'rgb(114,114,114)';
  ctx.fillRect(0, 0, DET_SIZE, DET_SIZE);
  ctx.drawImage(video, ox, oy, nw, nh);
  const px = ctx.getImageData(0, 0, DET_SIZE, DET_SIZE).data;
  const input = new Float32Array(3 * DET_SIZE * DET_SIZE);
  const plane = DET_SIZE * DET_SIZE;
  for (let i = 0; i < plane; i++) {
    input[i] = px[i * 4] / 255;
    input[plane + i] = px[i * 4 + 1] / 255;
    input[2 * plane + i] = px[i * 4 + 2] / 255;
  }
  const out = await detSession.run({
    [detSession.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, DET_SIZE, DET_SIZE])
  });
  const data = out[detSession.outputNames[0]].data; // rows x 7: class,x1,y1,x2,y2,?,conf
  let best = null;
  for (let r = 0; r + 6 < data.length; r += 7) {
    const conf = data[r + 6];
    if (conf < DET_CONF_MIN) continue;
    const x1 = (data[r + 1] - ox) / scale, y1 = (data[r + 2] - oy) / scale;
    const x2 = (data[r + 3] - ox) / scale, y2 = (data[r + 4] - oy) / scale;
    const w = x2 - x1, h = y2 - y1;
    if (w < vw * 0.12 || h < 12) continue;              // 太小：太遠或誤偵測
    const ratio = w / h;
    if (ratio < 1.4 || ratio > 6.5) continue;           // 車牌長寬比過濾
    const cx = (x1 + x2) / 2 / vw - 0.5, cy = (y1 + y2) / 2 / vh - 0.5;
    const score = conf * Math.min(1, w / (vw * 0.6)) - 0.25 * Math.hypot(cx, cy);
    if (!best || score > best.score) best = { x1, y1, x2, y2, conf, score };
  }
  return best;
}

/* ---------- OCR ---------- */
async function readPlate(box) {
  const vw = video.videoWidth, vh = video.videoHeight;
  const padX = (box.x2 - box.x1) * 0.08, padY = (box.y2 - box.y1) * 0.08;
  const sx = Math.max(0, box.x1 - padX), sy = Math.max(0, box.y1 - padY);
  const sw = Math.min(vw, box.x2 + padX) - sx, sh = Math.min(vh, box.y2 + padY) - sy;
  if (sw < 20 || sh < 8) return null;
  const ctx = cropCanvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(video, sx, sy, sw, sh, 0, 0, 128, 64); // keep_aspect_ratio=false
  const px = ctx.getImageData(0, 0, 128, 64).data;
  const input = new Uint8Array(128 * 64 * 3);
  for (let i = 0, j = 0; i < px.length; i += 4, j += 3) {
    input[j] = px[i]; input[j + 1] = px[i + 1]; input[j + 2] = px[i + 2];
  }
  const out = await ocrSession.run({
    [ocrSession.inputNames[0]]: new ort.Tensor('uint8', input, [1, 64, 128, 3])
  });
  const probs = out[ocrSession.outputNames[0]].data; // [10,37]，已為機率
  let raw = '', confSum = 0, chars = 0;
  for (let slot = 0; slot < 10; slot++) {
    let bi = 0, bv = -Infinity;
    for (let c = 0; c < 37; c++) {
      const v = probs[slot * 37 + c];
      if (v > bv) { bv = v; bi = c; }
    }
    const ch = ALPHABET[bi];
    if (ch !== PAD) { raw += ch; confSum += Math.min(1, Math.max(0, bv)); chars++; }
  }
  if (!chars) return null;
  return { raw, conf: confSum / chars };
}

/* ---------- 投票與鎖定 ---------- */
function evaluate() {
  const now = Date.now();
  history = history.filter(h => now - h.at < 4000).slice(-VOTE_WINDOW);
  if (!history.length) return;
  const groups = {};
  for (const h of history) {
    (groups[h.plate] = groups[h.plate] || []).push(h);
  }
  let top = null;
  for (const [plate, items] of Object.entries(groups)) {
    const avgConf = items.reduce((s, i) => s + i.conf, 0) / items.length;
    if (!top || items.length > top.count ||
        (items.length === top.count && avgConf > top.avgConf))
      top = { plate, count: items.length, avgConf, raw: items[items.length - 1].raw,
              valid: items[items.length - 1].valid };
  }
  if (!top || !top.valid || top.count < LOCK_VOTES) {
    if (!locked) setBanner('scan', '掃描中', displayPlate(top ? top.plate : ''),
      '請將車牌對準框內、保持穩定');
    return;
  }
  const m = matchWhitelist(top.plate, top.avgConf, top.raw);
  if (m.kind === 'member' && top.avgConf >= MEMBER_CONF_MIN) {
    lockResult('member', m.matched,
      m.near ? '接近比對（辨識 ' + displayPlate(top.plate) + '）' : '白名單內車輛');
  } else if (m.kind === 'non' && top.avgConf >= NON_CONF_MIN) {
    lockResult('non', /^\d/.test(normalize(top.raw || '')) ? normalize(top.raw) : top.plate,
      '不在白名單內，請確認身分');
  } else if (!locked) {
    setBanner('scan', '掃描中', displayPlate(top.plate), '辨識信心不足，請靠近一點');
  }
}
function lockResult(kind, plate, note) {
  if (locked && locked.plate === plate && locked.kind === kind) return;
  locked = { plate, kind, at: Date.now() };
  btnCapture.classList.toggle('alert', kind === 'non');
  setBanner(kind, kind === 'member' ? '會員車' : '非會員車', displayPlate(plate),
    kind === 'non' ? note + '，可按「拍照存證」' : note);
  if (navigator.vibrate) navigator.vibrate(kind === 'member' ? [90] : [90, 70, 90]);
}

/* ---------- 掃描迴圈 ---------- */
async function scanOnce() {
  if (!scanning || busy || document.hidden) return;
  busy = true;
  try {
    const t0 = performance.now();
    const box = await detectPlate();
    if (box) {
      lastPlateSeenAt = Date.now();
      const ocr = await readPlate(box);
      if (ocr) {
        const c = correctPlate(ocr.raw);
        if (c.plate.length >= 5) {
          history.push({ plate: c.plate, raw: ocr.raw, conf: ocr.conf,
                         valid: c.valid, at: Date.now() });
          evaluate();
          setStatus('掃描中｜辨識 ' + displayPlate(c.plate) +
            ' 信心 ' + Math.round(ocr.conf * 100) + '%｜' +
            Math.round(performance.now() - t0) + 'ms/格');
        }
      }
    } else if (locked && Date.now() - lastPlateSeenAt > UNLOCK_NO_PLATE_MS) {
      locked = null; history = [];
      btnCapture.classList.remove('alert');
      setBanner('scan', '掃描中', '', '請將車牌對準框內');
    } else if (!locked) {
      setBanner('scan', '掃描中', '', '請將車牌對準框內');
      setStatus('掃描中｜未偵測到車牌｜' +
        Math.round(performance.now() - t0) + 'ms/格');
    }
  } catch (e) {
    console.error(e);
  } finally {
    busy = false;
  }
}
function schedule() {
  clearTimeout(timer);
  if (scanning) timer = setTimeout(async () => { await scanOnce(); schedule(); },
                                   SCAN_INTERVAL_MS);
}

/* ---------- 相機控制 ---------- */
async function startScan() {
  if (!detSession || !ocrSession) { setStatus('模型還在載入，請稍候…'); return; }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' },
               width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false
    });
  } catch (e) {
    console.error(e);
    setBanner('idle', '無法開啟相機', '', '請允許相機權限，或改用手動查詢');
    return;
  }
  video.srcObject = stream;
  await video.play().catch(() => {});
  scanning = true; locked = null; history = [];
  btnStart.hidden = true; btnStop.hidden = false; btnCapture.hidden = false;
  const track = stream.getVideoTracks()[0];
  const caps = track.getCapabilities ? track.getCapabilities() : {};
  btnTorch.hidden = !caps.torch;
  setBanner('scan', '掃描中', '', '請將車牌對準框內');
  setStatus('即時掃描中（影格不儲存；按拍照存證才會存照片）');
  schedule();
}
function stopScan() {
  scanning = false; clearTimeout(timer);
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null; video.srcObject = null; torchOn = false;
  btnTorch.classList.remove('on'); btnTorch.hidden = true;
  btnCapture.classList.remove('alert'); btnCapture.hidden = true;
  btnStart.hidden = false; btnStop.hidden = true;
  locked = null; history = [];
  setBanner('idle', '已停止', '', '按下「開始掃描」重新開始');
  setStatus('已停止掃描');
}
btnStart.addEventListener('click', startScan);
btnStop.addEventListener('click', stopScan);
btnTorch.addEventListener('click', async () => {
  if (!stream) return;
  torchOn = !torchOn;
  try {
    await stream.getVideoTracks()[0].applyConstraints({ advanced: [{ torch: torchOn }] });
    btnTorch.classList.toggle('on', torchOn);
  } catch (e) { console.error(e); torchOn = !torchOn; }
});
document.addEventListener('visibilitychange', () => {
  // 頁面隱藏時 scanOnce 會直接跳過；回到前景自動繼續
  if (!document.hidden && scanning) schedule();
});

/* ---------- 拍照存證 ----------
 * 按下才擷取目前鏡頭畫面，燒上時間與辨識結果後存到手機。
 * 優先用系統分享（可選「儲存影像」進相簿），不支援時改為下載檔案。 */
async function captureEvidence() {
  if (!stream || !video.videoWidth) return;
  const w = video.videoWidth, h = video.videoHeight;
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d');
  ctx.drawImage(video, 0, 0, w, h);
  const now = new Date();
  const pad = (n) => String(n).padStart(2, '0');
  const stamp = now.getFullYear() + '/' + pad(now.getMonth() + 1) + '/' +
    pad(now.getDate()) + ' ' + pad(now.getHours()) + ':' + pad(now.getMinutes()) +
    ':' + pad(now.getSeconds());
  const label = locked
    ? (locked.kind === 'member' ? '會員車 ' : '非會員車 ') + displayPlate(locked.plate)
    : '未鎖定車牌';
  const fs = Math.max(22, Math.round(w / 26));
  ctx.font = 'bold ' + fs + 'px sans-serif';
  const text = stamp + '  ' + label;
  const tw = ctx.measureText(text).width;
  ctx.fillStyle = locked && locked.kind === 'non'
    ? 'rgba(185,28,28,.92)' : 'rgba(0,0,0,.72)';
  ctx.fillRect(0, h - fs * 2, Math.min(w, tw + fs), fs * 2);
  ctx.fillStyle = '#fff';
  ctx.fillText(text, fs / 2, h - fs * 0.65);
  const blob = await new Promise((r) => c.toBlob(r, 'image/jpeg', 0.92));
  if (!blob) return;
  const fname = 'plate-' +
    (locked ? locked.plate : 'unknown') + '-' +
    now.getFullYear() + pad(now.getMonth() + 1) + pad(now.getDate()) + '-' +
    pad(now.getHours()) + pad(now.getMinutes()) + pad(now.getSeconds()) + '.jpg';
  const file = new File([blob], fname, { type: 'image/jpeg' });
  if (navigator.canShare && navigator.canShare({ files: [file] })) {
    try {
      await navigator.share({ files: [file], title: '車牌存證 ' + label });
      setStatus('已開啟分享，請選「儲存影像」存入相簿');
      return;
    } catch (e) {
      if (e && e.name === 'AbortError') return; // 使用者取消分享
    }
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = fname;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  setStatus('照片已下載：' + fname);
}
btnCapture.addEventListener('click', captureEvidence);

/* ---------- 手動查詢備援 ---------- */
const manualBox = $('manual'), manualInput = $('manual-input'),
      manualResult = $('manual-result');
btnManual.addEventListener('click', () => {
  manualBox.hidden = !manualBox.hidden;
  if (!manualBox.hidden) manualInput.focus();
});
$('btn-manual-close').addEventListener('click', () => { manualBox.hidden = true; });
function manualQuery() {
  const q = normalize(manualInput.value);
  manualResult.className = '';
  if (q.length < 4) {
    manualResult.textContent = '請至少輸入末四碼';
    manualResult.classList.add('uncertain'); return;
  }
  const hits = whitelist.filter(w => w === q || w.endsWith(q));
  if (hits.length === 1) {
    manualResult.textContent = '會員車：' + displayPlate(hits[0]);
    manualResult.classList.add('member');
  } else if (hits.length > 1) {
    manualResult.textContent = '多台符合：' + hits.map(displayPlate).join('、') +
                               '，請輸入完整車牌';
    manualResult.classList.add('uncertain');
  } else {
    manualResult.textContent = '非會員車（白名單內查無此號）';
    manualResult.classList.add('non');
  }
}
$('btn-manual-go').addEventListener('click', manualQuery);
manualInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') manualQuery(); });

// 啟動：這台手機記住過存取碼就自動解鎖，否則等輸入
const savedCode = localStorage.getItem('plate-scanner-code');
if (savedCode) tryUnlock(savedCode, true);
else $('lock-input').focus();
