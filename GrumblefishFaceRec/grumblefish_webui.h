// grumblefish_webui.h
// ====================
// Minimal on-device web UI for enroll / identify / list / remove / clear.
// [Rebuilt from scratch] This file was missing from the whole project
// history -- GrumblefishFaceRec.ino #include's it but no copy was ever
// uploaded. Rebuilt here to match exactly the routes GrumblefishFaceRec.ino
// registers in setup():
//   GET /                 -> this page                    (handle_root)
//   GET /identify         -> {match,name,similarity,scores} (no auth)
//   GET /enroll_add_frame?name=X -> {success,captured,total} (auth)
//   GET /enroll_finalize  -> {success,kept,captured}         (auth)
//   GET /enroll_reset     -> {success}                       (auth)
//   GET /list             -> {people:[...]}                 (no auth)
//   GET /remove?name=X    -> {success}                       (auth)
//   GET /clear            -> {success}                       (auth)
//   MJPEG stream on a SEPARATE port 81 at /stream (stream_server, not
//   the port-80 `server` this page is served from) -- referenced below
//   via location.hostname so it works regardless of the device's IP.
//
// Endpoints marked "(auth)" are behind server.authenticate(HTTP_USER,
// HTTP_PASS) in the firmware -- the browser will show its own native
// basic-auth popup the first time one of those is called (only needs to
// happen once per browser session).
//
// Kept deliberately plain (no build step, no external JS/CSS CDN -- this
// device usually has no internet route from the LAN, and even if it did,
// pulling a CDN script for a local device UI is unnecessary risk/latency).
#pragma once

const char INDEX_HTML[] PROGMEM = R"HTMLPAGE(
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Grumblefish Face Recognition</title>
<style>
  body { font-family: -apple-system, Helvetica, Arial, sans-serif; max-width: 640px;
         margin: 0 auto; padding: 16px; background: #111; color: #eee; }
  h1 { font-size: 1.25rem; }
  h2 { font-size: 1rem; color: #9ad; margin-top: 1.5em; }
  #stream { width: 100%; max-width: 480px; border: 1px solid #444; display: block; margin-bottom: 1em; }
  button { background: #2a5; color: #fff; border: none; padding: 8px 14px; border-radius: 4px;
           font-size: 0.95rem; margin: 4px 4px 4px 0; cursor: pointer; }
  button.danger { background: #a33; }
  button:disabled { background: #555; cursor: default; }
  input[type=text] { padding: 8px; font-size: 0.95rem; border-radius: 4px; border: 1px solid #555;
                      background: #222; color: #eee; }
  #log { white-space: pre-wrap; background: #000; border: 1px solid #333; border-radius: 4px;
         padding: 8px; font-size: 0.85rem; max-height: 220px; overflow-y: auto; }
  ul#people { padding-left: 1.2em; }
  .row { display: flex; align-items: center; gap: 8px; margin: 4px 0; }
</style>
</head>
<body>
<h1>Grumblefish Face Recognition</h1>
<img id="stream" alt="camera stream">

<h2>Enroll</h2>
<div class="row">
  <input type="text" id="enrollName" placeholder="Name">
  <button id="btnCapture" onclick="captureFrame()">Capture frame</button>
  <button id="btnFinalize" onclick="finalize()">Finalize</button>
  <button id="btnReset" onclick="resetEnroll()">Reset</button>
</div>
<div id="enrollStatus">Not started (0 frames)</div>

<h2>Identify</h2>
<button onclick="identify()">Identify now</button>
<div id="identifyResult"></div>

<h2>Enrolled people</h2>
<ul id="people"></ul>
<button onclick="refreshList()">Refresh list</button>
<button class="danger" onclick="clearAll()">Clear all</button>

<h2>Log</h2>
<div id="log"></div>

<script>
const streamImg = document.getElementById('stream');
streamImg.src = 'http://' + location.hostname + ':81/stream';

function log(msg) {
  const el = document.getElementById('log');
  const line = new Date().toLocaleTimeString() + '  ' + msg;
  el.textContent = line + '\n' + el.textContent;
}

async function getJSON(url) {
  const res = await fetch(url, { cache: 'no-store' });
  return res.json();
}

async function captureFrame() {
  const name = document.getElementById('enrollName').value.trim();
  if (!name) { log('Enter a name first'); return; }
  document.getElementById('btnCapture').disabled = true;
  try {
    const data = await getJSON('/enroll_add_frame?name=' + encodeURIComponent(name));
    if (data.success) {
      document.getElementById('enrollStatus').textContent =
        'Captured ' + data.captured + ' / ' + data.total + ' frames for "' + name + '"';
      log('Frame captured: ' + data.captured + '/' + data.total);
    } else {
      log('Capture failed: ' + data.error);
    }
  } catch (e) {
    log('Capture error: ' + e);
  } finally {
    document.getElementById('btnCapture').disabled = false;
  }
}

async function finalize() {
  try {
    const data = await getJSON('/enroll_finalize');
    if (data.success) {
      log('Enrollment finalized: kept ' + data.kept + '/' + data.captured + ' frames');
      document.getElementById('enrollStatus').textContent = 'Not started (0 frames)';
      refreshList();
    } else {
      log('Finalize failed: ' + data.error);
    }
  } catch (e) {
    log('Finalize error: ' + e);
  }
}

async function resetEnroll() {
  try {
    await getJSON('/enroll_reset');
    document.getElementById('enrollStatus').textContent = 'Not started (0 frames)';
    log('Enrollment session reset');
  } catch (e) {
    log('Reset error: ' + e);
  }
}

async function identify() {
  const el = document.getElementById('identifyResult');
  el.textContent = 'Identifying...';
  try {
    const data = await getJSON('/identify');
    if (data.error) {
      el.textContent = 'Error: ' + data.error;
    } else if (data.match) {
      el.textContent = 'Match: ' + data.name + '  (similarity ' + data.similarity.toFixed(3) + ')';
    } else {
      el.textContent = 'No match  (best similarity ' + data.similarity.toFixed(3) + ')';
    }
    log('Identify -> ' + JSON.stringify(data));
  } catch (e) {
    el.textContent = 'Request failed';
    log('Identify error: ' + e);
  }
}

async function refreshList() {
  try {
    const data = await getJSON('/list');
    const ul = document.getElementById('people');
    ul.innerHTML = '';
    (data.people || []).forEach(name => {
      const li = document.createElement('li');
      li.className = 'row';
      const span = document.createElement('span');
      span.textContent = name;
      const btn = document.createElement('button');
      btn.className = 'danger';
      btn.textContent = 'Remove';
      btn.onclick = () => removePerson(name);
      li.appendChild(span);
      li.appendChild(btn);
      ul.appendChild(li);
    });
  } catch (e) {
    log('List error: ' + e);
  }
}

async function removePerson(name) {
  try {
    const data = await getJSON('/remove?name=' + encodeURIComponent(name));
    log('Remove ' + name + ' -> ' + JSON.stringify(data));
    refreshList();
  } catch (e) {
    log('Remove error: ' + e);
  }
}

async function clearAll() {
  if (!confirm('Remove ALL enrolled people?')) return;
  try {
    const data = await getJSON('/clear');
    log('Clear -> ' + JSON.stringify(data));
    refreshList();
  } catch (e) {
    log('Clear error: ' + e);
  }
}

refreshList();
</script>
</body>
</html>
)HTMLPAGE";
