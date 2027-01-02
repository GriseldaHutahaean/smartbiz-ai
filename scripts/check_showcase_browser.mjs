// Exercise the rendered Gradio UI using a disposable Chrome profile and private CDP pipes.
import { spawn } from "node:child_process";
import { mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";

const profile = await mkdtemp(join(tmpdir(), "smartbiz-browser-"));
const chrome = spawn(process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe",
  ["--headless=new", "--no-first-run", "--remote-debugging-pipe", "--user-data-dir=" + profile],
  { stdio: ["ignore", "ignore", "ignore", "pipe", "pipe"], windowsHide: true });
const pending = new Map();
let next = 0, buffer = "", sessionId;
chrome.stdio[4].setEncoding("utf8").on("data", data => {
  buffer += data;
  let end;
  while ((end = buffer.indexOf("\0")) >= 0) {
    const msg = JSON.parse(buffer.slice(0, end));
    buffer = buffer.slice(end + 1);
    if (pending.has(msg.id)) {
      const {resolve, reject} = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(Error(msg.error.message)); else resolve(msg.result);
    }
  }
});
function call(method, params = {}, session = sessionId) {
  const id = ++next;
  return new Promise((resolve, reject) => {
    pending.set(id, {resolve, reject});
    chrome.stdio[3].write(JSON.stringify({id, method, params, sessionId: session}) + "\0");
  });
}
async function evaluate(expression) {
  const result = await call("Runtime.evaluate", {expression, returnByValue: true});
  if (result.exceptionDetails) throw Error(result.exceptionDetails.exception.description);
  return result.result.value;
}
async function waitFor(expression) {
  const start = performance.now();
  while (performance.now() - start < 85000) {
    const value = await evaluate(expression);
    if (value) return value;
    await sleep(35);
  }
  throw Error("Timed out: " + expression);
}
const cases = [
  ["berikan aku insight penjualan yang terdata pada sistem smartbiz ai", /omzet.*Rp/i],
  ["Gimana performa jualan usaha saya?", /omzet.*Rp/i],
  ["tampilkan list product", /P001[\s\S]*P030/],
  ["berapa harga cheesecake slice", /Rp20\.000/],
  ["berapa harga cheesecake slice jika diskon 50%", /Rp10\.000/],
];
const workflows = [
  ["berapa harga cheesecake slicenya?", /Rp20\.000/],
  ["kalau dapat diskon 20% jadi berapa yah harga cheesecake slicenya?", /Rp16\.000/],
  ["nasi ayam sambal masih tersedia brp porsi?", /Nasi Ayam Sambal[^.]*\d+ unit/i],
  ["apa produk terlaris dalam usaha saya dan bagaimana kondisi stok nya?", /stok[^.]*\d+ unit/i],
  ["Berdasarkan data penjualan dan stok, produk mana yang sebaiknya saya prioritaskan untuk restock?", /ambang|threshold|stok minimum/i],
  ["Identifikasi produk terlaris, periksa stoknya, dan berikan rekomendasi pengadaan berdasarkan SOP.", /pengadaan/i],
  ["Berapa harga Cheesecake Slice?", /Rp20\.000/],
  ["Kalau diskon 50%?", /Rp10\.000/],
  ["Kalau diskon 30%?", /Rp14\.000/],
  ["kalau 20%?", /Rp16\.000/],
  ["berapa stok produk tersebut", /Cheesecake Slice[^.]*\d+ unit/i],
];
try {
  const target = await call("Target.createTarget", {url:"about:blank"});
  ({sessionId} = await call("Target.attachToTarget", {...target, flatten:true}));
  await call("Page.navigate", {url:"http://127.0.0.1:7860"});
  const box = "document.querySelector('#message-input textarea')";
  const button = "document.querySelector('#send-message')";
  const chat = "document.querySelector('#workspace-chat')";
  await waitFor(box);
  await waitFor("document.querySelector('#conversation-history input')?.value");
  const samples = [];
  const extended = process.argv.includes("--workflows");
  for (let round = 0; round < (extended ? 1 : 5); round++) {
    for (const [q, expected] of extended ? workflows : cases) {
      await evaluate(`(${box}.value=${JSON.stringify(q)},${box}.dispatchEvent(new Event('input',{bubbles:true})))`);
      const started = performance.now();
      await evaluate(button + ".click()");
      await waitFor(button + ".disabled || " + box + ".disabled");
      await waitFor(chat + "?.innerText.toLowerCase().includes(" + JSON.stringify(q.toLowerCase()) + ")");
      await waitFor("!" + button + ".disabled && !" + box + ".disabled && " + box + ".value === ''");
      const seconds = (performance.now()-started)/1000;
      const transcript = await evaluate(chat + ".innerText");
      const answer = transcript.slice(transcript.toLowerCase().lastIndexOf(q.toLowerCase()) + q.length);
      const pass = expected.test(answer) && !/\[(STOPPED|REFUSED|ERROR|TIMEOUT)\]/i.test(answer);
      console.log(JSON.stringify({round,q,seconds,pass,...((extended || !pass) && {answer:answer.slice(-1200)})}));
      if (!pass) process.exitCode = 1;
      if (round) samples.push(seconds);
    }
  }
  if (extended) process.exitCode ||= 0;
  if (!extended) {
  samples.sort((a,b)=>a-b);
  console.log(JSON.stringify({warm_n:samples.length, median:(samples[9]+samples[10])/2,
    p95:samples[Math.ceil(.95*samples.length)-1]}));
  for (const label of ["Business SOPs","Product Pricing","Inventory","Sales Insights","Calculate Discounts","Business Records"]) {
    await evaluate("document.querySelector('#new-chat').click()");
    await waitFor("!" + chat + "?.innerText?.trim()");
    const selector = "Array.from(document.querySelectorAll('button.sidebar-shortcut')).find(b=>b.textContent.trim()===" + JSON.stringify(label) + ")";
    const started = performance.now();
    await evaluate(selector + ".click()");
    await waitFor(chat + "?.innerText.trim() && " + button + ".disabled");
    await waitFor("!" + button + ".disabled && !" + box + ".disabled");
    const transcript = await evaluate(chat + ".innerText");
    const pass = /Diproses dalam/.test(transcript) && !/\[(STOPPED|REFUSED|ERROR|TIMEOUT|CLARIFICATION)\]/i.test(transcript);
    console.log(JSON.stringify({shortcut:label,seconds:(performance.now()-started)/1000,pass}));
    if (!pass) process.exitCode = 1;
  }
  }
} finally {
  chrome.kill();
}
