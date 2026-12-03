// Asset Viewer: pick one of four generated assets, orbit its GLB, play its Isaac Sim action tests,
// download the SimReady USD (usdz).
import { SimPlayer } from './sim-player.js?v=20261201e';
(function () {
  var TESTS = {
    pick: 'Grasp & lift', drop: 'Drop', stretch: 'Stretch', rod_root_hold: 'Hold by one end',
    hang: 'Hang', fold: 'Fold', cloth_drape: 'Drape', open_close: 'Open & close', squeeze: 'Squeeze',
    gravity_hold: 'Gravity hold', joint_sweep: 'Joint sweep', liquid_carry_pour: 'Carry & pour'
  };
  var ASSETS = [
    { key: 'teapot', name: 'Ceramic teapot', types: ['rigid', 'liquid'], size: '24 × 14 × 15 cm', lines: 39,
      prompt: 'A white ceramic teapot about 15 cm tall with a curved spout, a side handle and a lid on a small hinge, half full of tea. The pot, lid and handle are hard glazed ceramic. A hand lifts it by the handle, tips it to pour tea from the spout and flips the lid open to refill it, and it rests upright on a table.',
      clips: ['liquid_carry_pour', 'open_close'],
      passed: ['pick', 'open_close', 'drop', 'gravity_hold', 'joint_sweep', 'liquid_carry_pour'] },
    { key: 'dress', name: 'Summer dress', types: ['shell'], size: '82 × 95 cm', lines: 42,
      prompt: 'A knee-length cotton summer dress about 95 cm long with a fitted bodice and a gathered skirt. The thin woven cotton is soft and flexible throughout, and a small plastic zipper runs down the back seam with a tiny metal hook at the neckline. A hand grasps it by the shoulder straps to lift or fold it, and it rests laid flat on a table with the skirt spread out.',
      clips: ['hang', 'fold'],
      passed: ['pick', 'hang', 'fold', 'drop', 'cloth_drape'] },
    { key: 'purse', name: 'Kiss-lock coin purse', types: ['rigid', 'shell'], size: '10 × 8.5 cm', lines: 60,
      prompt: 'A red leather kiss-lock coin purse about 10 x 8 cm in size, shown as one standalone object. Its body is soft leather with a thin lining, which stays soft and flexible and bends under a light touch, while two metal clasp balls stay hard and rigid. A hand presses the sides to open and drops coins in; at rest it lies closed with the clasp sprung.',
      clips: ['open_close', 'squeeze'],
      passed: ['pick', 'open_close', 'squeeze', 'drop', 'gravity_hold', 'joint_sweep'] },
    { key: 'cable', name: 'Coiled USB-C cable', types: ['rigid', 'rod'], size: '30 × 3 × 3 cm', lines: 57,
      prompt: 'A black coiled spiral USB-C cable, 30 cm relaxed and 80 cm stretched, 4 mm thick. The thin springy plastic-jacketed wire is wound into a helix that stretches and recoils, while the plugs at both ends are rigid. A hand pulls the coil out to reach a port, and at rest it is compressed into a short tight spring.',
      clips: ['stretch', 'rod_root_hold'],
      passed: ['pick', 'stretch', 'drop', 'rod_root_hold'] }
  ];
  var NAMES = { rigid: 'Rigid', rod: 'Rod', shell: 'Shell', volume: 'Volume', liquid: 'Liquid' };

  var root = document.querySelector('[data-viewer]');
  if (!root) return;
  var $ = function (sel) { return root.querySelector(sel); };
  var mv = $('.mv-3d'), list = $('.mv-list'), testsBox = $('.mv-tests');
  var tabs = Array.prototype.slice.call(root.querySelectorAll('.mv-tabs button'));
  var mode = 'model', current = null, clip = null;
  var base = function (a) { return 'static/viewer/' + a.key + '/'; };
  var esc = function (t) { return String(t).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); };

  function setMode(m) {
    mode = m;
    tabs.forEach(function (b) { var on = b.getAttribute('data-mode') === m; b.classList.toggle('active', on); b.setAttribute('aria-selected', on); });
    $('.mv-model').classList.toggle('active', m === 'model');
    $('.mv-sim').classList.toggle('active', m === 'sim');
    if (m === 'sim') { ensurePlayer(); if (clip) loadClip(); } else if (player) player.setPlaying(false);
  }

  var player = null, loaded = null;
  function ensurePlayer() {
    if (player) return;
    player = new SimPlayer($('.mv-canvas'), {
      play: $('.mv-play'), scrub: $('.mv-scrub'), time: $('.mv-time'), speed: $('.mv-speed'), reset: $('.mv-reset'), status: $('.mv-status')
    });
  }
  function loadClip() {
    var id = current.key + '/' + clip;
    if (!player || loaded === id) return;
    loaded = id;
    player.load(base(current) + 'replay.glb', base(current) + 'sim/' + clip).catch(function (e) {
      loaded = null; $('.mv-status').textContent = 'Replay unavailable'; console.error(e);
    });
  }
  function setClip(t) {
    clip = t;
    Array.prototype.forEach.call(testsBox.children, function (b) { b.classList.toggle('active', b.getAttribute('data-test') === t); });
    if (mode === 'sim') loadClip();
  }

  function select(i) {
    var a = ASSETS[i]; current = a;
    Array.prototype.forEach.call(list.children, function (b, j) { b.classList.toggle('active', j === i); b.setAttribute('aria-selected', j === i); });
    mv.src = base(a) + 'model.glb';
    mv.poster = base(a) + 'thumb.jpg';
    $('.mv-size').textContent = a.size;
    $('.mv-title h3').textContent = a.name;
    $('.mv-dots').innerHTML = a.types.map(function (t) { return '<i class="dot ' + t + '" title="' + NAMES[t] + '"></i>'; }).join('');
    $('.mv-prompt').textContent = a.prompt;
    $('.mv-stats').innerHTML =
      '<div><dt>Physics</dt><dd>' + a.types.map(function (t) { return NAMES[t]; }).join(' + ') + '</dd></div>' +
      '<div><dt>Action tests</dt><dd>' + a.passed.length + ' / ' + a.passed.length + '</dd></div>';
    $('.mv-pass').innerHTML = a.passed.map(function (t) { return '<span>' + esc(TESTS[t] || t) + '</span>'; }).join('');
    $('.mv-dl').innerHTML =
      '<a class="primary" href="' + base(a) + 'model.usdz" download="' + a.key + '.usdz">Download USD<small>SimReady .usdz · physics included</small></a>';
    testsBox.innerHTML = a.clips.map(function (t) { return '<button type="button" data-test="' + t + '">' + esc(TESTS[t] || t) + '</button>'; }).join('');
    setClip(a.clips[0]);
  }

  list.innerHTML = ASSETS.map(function (a, i) {
    return '<button type="button" class="mv-item" role="option" aria-label="' + esc(a.name) + '" title="' + esc(a.name) + '"><img src="' + base(a) + 'thumb.jpg" alt="" loading="lazy"/></button>';
  }).join('');
  Array.prototype.forEach.call(list.children, function (b, i) { b.addEventListener('click', function () { select(i); }); });
  testsBox.addEventListener('click', function (e) { var b = e.target.closest('button'); if (b) setClip(b.getAttribute('data-test')); });
  tabs.forEach(function (b) { b.addEventListener('click', function () { setMode(b.getAttribute('data-mode')); }); });
  select(0);
})();
