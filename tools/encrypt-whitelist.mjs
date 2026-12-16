// 用存取碼加密白名單：node tools/encrypt-whitelist.mjs <存取碼> <車牌1> <車牌2> ...
// 或從檔案讀：node tools/encrypt-whitelist.mjs <存取碼> --file plates.txt（一行一台）
import { readFileSync, writeFileSync } from 'node:fs';
import { webcrypto as crypto } from 'node:crypto';

const [code, ...rest] = process.argv.slice(2);
if (!code || rest.length === 0) {
  console.error('用法: node tools/encrypt-whitelist.mjs <存取碼> <車牌...> | --file plates.txt');
  process.exit(1);
}
let plates;
if (rest[0] === '--file') {
  plates = readFileSync(rest[1], 'utf8').split(/\r?\n/);
} else {
  plates = rest;
}
plates = plates.map((p) => p.trim().toUpperCase().replace(/[^A-Z0-9]/g, '')).filter(Boolean);
plates = [...new Set(plates)];

const iterations = 200000;
const salt = crypto.getRandomValues(new Uint8Array(16));
const iv = crypto.getRandomValues(new Uint8Array(12));
const keyMaterial = await crypto.subtle.importKey(
  'raw', new TextEncoder().encode(code), 'PBKDF2', false, ['deriveKey']);
const key = await crypto.subtle.deriveKey(
  { name: 'PBKDF2', salt, iterations, hash: 'SHA-256' },
  keyMaterial, { name: 'AES-GCM', length: 256 }, false, ['encrypt']);
const data = await crypto.subtle.encrypt(
  { name: 'AES-GCM', iv }, key, new TextEncoder().encode(JSON.stringify(plates)));
const b64 = (buf) => Buffer.from(buf).toString('base64');
const out = {
  _comment: '白名單已用存取碼加密（PBKDF2 + AES-GCM），原始車牌不在 repo 中。更新名單請用 tools/encrypt-whitelist.mjs 重新產生。',
  iterations, salt: b64(salt), iv: b64(iv), data: b64(data),
};
writeFileSync(new URL('../whitelist.enc.json', import.meta.url),
  JSON.stringify(out, null, 2) + '\n');
console.log(`已加密 ${plates.length} 台車牌 -> whitelist.enc.json`);
