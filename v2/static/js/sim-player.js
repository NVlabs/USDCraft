// Interactive replay of a stored Isaac Sim (PhysX) eval run, in the format of
// usdcraft.simulation.playback (playback.json + playback.bin, asset frame, Z up, metres).
// Rigid links are posed from their recorded position/quaternion; deformable render meshes follow
// the recorded simulation nodes (barycentric or offset embedding); liquids are drawn as particles.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { splatParticleField, isosurfaceGeometry, smoothSurface } from './liquid-surface.js?v=1';

// the Viewer's liquid mesh: one particle spacing per cell, two smoothing passes
function liquidGeometry(positions, spacing) {
  const grid = splatParticleField(positions, spacing, { cell: spacing });
  if (!grid) return null;
  const g = isosurfaceGeometry(grid);
  if (!g.index || g.index.count === 0) return null;
  smoothSurface(g, 2);
  return g;
}

const sanitize = (n) => THREE.PropertyBinding.sanitizeNodeName(n);

function block(buf, b) {
  const n = b.shape.reduce((a, c) => a * c, 1);
  if (b.dtype === 'float32') return new Float32Array(buf, b.offset, n);
  if (b.dtype === 'int16') return new Int16Array(buf, b.offset, n);
  if (b.dtype === 'uint32') return new Uint32Array(buf, b.offset, n);
  throw new Error('dtype ' + b.dtype);
}

// int16 track -> positions of one frame (origin + (q + 32767) * scale)
function quantFrame(track, data, f, out) {
  const n = track.shape[1], o = track.origin, s = track.scale, base = f * n * 3;
  for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) out[i * 3 + a] = o[a] + (data[base + i * 3 + a] + 32767) * s[a];
}

export class SimPlayer {
  constructor(container, ui) {
    this.el = container; this.ui = ui;
    const r = this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    r.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.toneMapping = THREE.ACESFilmicToneMapping; r.toneMappingExposure = 1.0;
    r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(r.domElement);
    const scene = this.scene = new THREE.Scene();
    scene.background = new THREE.Color(0xeef2ef);
    const pmrem = new THREE.PMREMGenerator(r);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    const sun = this.sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.01;
    scene.add(sun, sun.target);
    scene.add(new THREE.HemisphereLight(0xffffff, 0xd8ded9, 0.5));
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.005, 50);
    this.controls = new OrbitControls(this.camera, r.domElement);
    this.controls.enableDamping = true;
    // asset frame is Z up
    this.root = new THREE.Group(); this.root.rotation.x = -Math.PI / 2; scene.add(this.root);
    this.loader = new GLTFLoader();
    this.glbCache = new Map();
    this.playing = false; this.t = 0; this.speed = 1; this.pb = null; this.token = 0;
    new ResizeObserver(() => this.resize()).observe(container); this.resize();
    this.clock = new THREE.Clock();
    r.setAnimationLoop(() => this.tick());
    this.bindUI();
  }

  resize() {
    const w = this.el.clientWidth || 1, h = this.el.clientHeight || 1;
    this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }

  bindUI() {
    const u = this.ui;
    u.play.addEventListener('click', () => this.setPlaying(!this.playing));
    u.scrub.addEventListener('input', () => { this.t = Number(u.scrub.value) / 1000 * (this.pb ? this.pb.duration : 0); this.apply(); });
    u.speed.addEventListener('click', () => {
      const s = [0.5, 1, 2]; this.speed = s[(s.indexOf(this.speed) + 1) % s.length]; u.speed.textContent = this.speed + '×';
    });
    u.reset.addEventListener('click', () => { this.frame(); });
  }

  setPlaying(p) {
    this.playing = p; this.ui.play.textContent = p ? 'Ⅱ' : '▶';
    this.ui.play.setAttribute('aria-label', p ? 'Pause' : 'Play');
  }

  async loadModel(url) {
    if (!this.glbCache.has(url)) {
      this.glbCache.set(url, Promise.all([
        this.loader.loadAsync(url),
        fetch(url + '.json').then((r) => r.json()),
      ]));
    }
    return this.glbCache.get(url);
  }

  async load(glbUrl, base) {
    const token = ++this.token;
    this.setPlaying(false); this.ui.status.textContent = 'Loading…'; this.el.classList.add('loading');
    const [[gltf, side], doc, buf] = await Promise.all([
      this.loadModel(glbUrl),
      fetch(base + '.json').then((r) => r.json()),
      fetch(base + '.bin').then((r) => r.arrayBuffer()),
    ]);
    if (token !== this.token) return;
    if (this.model) this.root.remove(this.model);
    for (const o of this.extras || []) this.root.remove(o);
    this.extras = [];
    const model = this.model = gltf.scene.clone(true);
    model.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; o.frustumCulled = false; } });
    this.root.add(model);

    const F = doc.frame_count;
    const pb = this.pb = { doc, F, times: block(buf, doc.frames), duration: doc.duration_s, bodies: [], parts: [], liquids: [], grip: null };
    for (const b of doc.bodies) {
      const node = model.getObjectByName(sanitize(b.path));
      if (node) pb.bodies.push({ node, pos: block(buf, b.position), quat: block(buf, b.quaternion_xyzw) });
    }
    for (const d of doc.deformables) {
      const nodes = block(buf, d.nodes), N = d.node_count;
      const rest = new Float32Array(N * 3); quantFrame(d.nodes, nodes, 0, rest);
      const part = { d, nodes, N, rest, a: new Float32Array(N * 3), b: new Float32Array(N * 3), cur: new Float32Array(N * 3), meshes: [] };
      for (const m of d.meshes) {
        const full = '/Asset/' + d.path + (m.path ? '/' + m.path : '');
        const k = m.indices.shape[1];
        const entry = { m, k, idx: block(buf, m.indices), w: block(buf, m.weights), restPts: block(buf, m.rest_points), pts: new Float32Array(m.point_count * 3), targets: [] };
        for (const [name, src] of Object.entries(side.src)) {
          if (name.split('#')[0] !== full) continue;
          const obj = model.getObjectByName(sanitize(name));
          if (obj) { obj.geometry = obj.geometry.clone(); entry.targets.push({ obj, src }); }
        }
        part.meshes.push(entry);
      }
      pb.parts.push(part);
    }
    for (const l of doc.liquids || []) {
      const data = block(buf, l.particles), P = l.particle_count;
      const mesh = new THREE.Mesh(new THREE.BufferGeometry(),
        new THREE.MeshPhysicalMaterial({ color: 0x9a5418, roughness: 0.06, clearcoat: 1, transparent: true, opacity: 0.82, side: THREE.DoubleSide }));
      mesh.frustumCulled = false; mesh.castShadow = true;
      this.root.add(mesh); this.extras.push(mesh);
      pb.liquids.push({ l, data, P, mesh, buf: new Float32Array(P * 3), cache: new Map(), spacing: l.spacing_m || 0.005 });
    }
    if (doc.grip) {
      pb.grip = block(buf, doc.grip.position);
      const g = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), new THREE.MeshStandardMaterial({ color: 0x1fae7c, emissive: 0x0d5c40, transparent: true, opacity: 0.85 }));
      this.root.add(g); this.extras.push(g); pb.gripMesh = g;
    }
    // table
    const T = doc.table, size = T.size_m || 2;
    const table = new THREE.Mesh(new THREE.BoxGeometry(size, size, 0.02), new THREE.MeshStandardMaterial({ color: 0xdfe4e1, roughness: 0.9 }));
    const n = new THREE.Vector3(...T.normal);
    table.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), n);
    table.position.set(...T.center_m).addScaledVector(n, -0.01);
    table.receiveShadow = true; this.root.add(table); this.extras.push(table); this.table = table;
    for (const p of doc.props || []) {
      const mat = new THREE.MeshStandardMaterial({ color: 0x8b9490, roughness: 0.4, metalness: 0.3 });
      let o;
      if (p.kind === 'cylinder') {
        o = new THREE.Mesh(new THREE.CylinderGeometry(p.radius, p.radius, p.length, 24), mat);
        o.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(...p.axis).normalize());
      } else if (p.kind === 'box') {
        o = new THREE.Mesh(new THREE.BoxGeometry(...p.size), new THREE.MeshStandardMaterial({ color: 0xc9d3ce, roughness: 0.6, transparent: true, opacity: 0.55 }));
      } else if (p.kind === 'copy') {
        // the resting copy of a liquid test: the asset at its rest pose, not animated
        o = gltf.scene.clone(true);
        o.traverse((c) => { if (c.isMesh) { c.castShadow = c.receiveShadow = true; } });
        o.position.set(...p.translation); o.quaternion.set(...p.quaternion_xyzw);
        this.root.add(o); this.extras.push(o); continue;
      } else if (p.kind === 'sphere') {
        o = new THREE.Mesh(new THREE.SphereGeometry(p.radius, 48, 32), mat);
      } else continue;
      o.position.set(...p.center); o.castShadow = o.receiveShadow = true;
      this.root.add(o); this.extras.push(o);
    }
    pb.bounds = this.bounds();
    pb.gripR = Math.max(0.003, pb.bounds.getSize(new THREE.Vector3()).length() * 0.007);
    if (pb.gripMesh) pb.gripMesh.scale.setScalar(pb.gripR);
    this.t = 0; this.apply(); this.frame();
    this.el.classList.remove('loading'); this.ui.status.textContent = '';
    this.setPlaying(true);
  }

  // bounds of everything the run moves, sampled over the frames (asset frame -> world via root)
  bounds() {
    const box = new THREE.Box3(), pb = this.pb, v = new THREE.Vector3();
    const step = Math.max(1, Math.floor(pb.F / 12));
    for (let f = 0; f < pb.F; f += step) {
      this.t = pb.times[f]; this.apply();
      this.model.updateMatrixWorld(true);
      box.expandByObject(this.model);
      if (pb.grip) box.expandByPoint(v.set(pb.grip[f * 3], pb.grip[f * 3 + 1], pb.grip[f * 3 + 2]).applyMatrix4(this.root.matrixWorld));
    }
    for (const o of this.extras) if (o !== pb.gripMesh && o !== this.table && !pb.liquids.some((L) => L.mesh === o)) box.expandByObject(o);
    return box;
  }

  frame() {
    const b = this.pb.bounds, c = b.getCenter(new THREE.Vector3()), s = b.getSize(new THREE.Vector3());
    const r = Math.max(s.length() / 2, 0.06);
    const dist = r / Math.sin(THREE.MathUtils.degToRad(this.camera.fov / 2)) * 1.05;
    const dir = new THREE.Vector3(0.75, 0.55, 1.0).normalize();
    this.camera.position.copy(c).addScaledVector(dir, dist);
    this.camera.near = dist / 100; this.camera.far = dist * 20; this.camera.updateProjectionMatrix();
    this.controls.target.copy(c); this.controls.update();
    this.sun.position.copy(c).add(new THREE.Vector3(r * 3, r * 6, r * 4));
    this.sun.target.position.copy(c);
    const sc = this.sun.shadow.camera; sc.left = sc.bottom = -r * 2.5; sc.right = sc.top = r * 2.5; sc.near = 0.01; sc.far = r * 20; sc.updateProjectionMatrix();
  }

  tick() {
    const dt = this.clock.getDelta();
    if (this.pb && this.playing) {
      this.t += dt * this.speed;
      if (this.t > this.pb.duration) this.t = 0;
      this.apply();
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  apply() {
    const pb = this.pb; if (!pb) return;
    const times = pb.times, F = pb.F;
    let i = 0; while (i < F - 2 && times[i + 1] <= this.t) i++;
    const j = Math.min(i + 1, F - 1);
    const a = j > i ? Math.min(1, Math.max(0, (this.t - times[i]) / (times[j] - times[i]))) : 0;
    const q1 = new THREE.Quaternion(), q2 = new THREE.Quaternion();
    for (const b of pb.bodies) {
      const p = b.pos, q = b.quat;
      b.node.position.set(p[i * 3] + (p[j * 3] - p[i * 3]) * a, p[i * 3 + 1] + (p[j * 3 + 1] - p[i * 3 + 1]) * a, p[i * 3 + 2] + (p[j * 3 + 2] - p[i * 3 + 2]) * a);
      q1.set(q[i * 4], q[i * 4 + 1], q[i * 4 + 2], q[i * 4 + 3]); q2.set(q[j * 4], q[j * 4 + 1], q[j * 4 + 2], q[j * 4 + 3]);
      b.node.quaternion.copy(q1).slerp(q2, a);
    }
    for (const part of pb.parts) {
      quantFrame(part.d.nodes, part.nodes, i, part.a); quantFrame(part.d.nodes, part.nodes, j, part.b);
      const cur = part.cur, A = part.a, B = part.b, R = part.rest;
      for (let n = 0; n < cur.length; n++) cur[n] = A[n] + (B[n] - A[n]) * a;
      for (const e of part.meshes) {
        const { k, idx, w, restPts, pts } = e, off = e.m.follow === 'offset';
        for (let p = 0; p < e.m.point_count; p++) {
          let x = 0, y = 0, z = 0;
          for (let s = 0; s < k; s++) {
            const ww = w[p * k + s], n = idx[p * k + s] * 3;
            if (off) { x += ww * (cur[n] - R[n]); y += ww * (cur[n + 1] - R[n + 1]); z += ww * (cur[n + 2] - R[n + 2]); }
            else { x += ww * cur[n]; y += ww * cur[n + 1]; z += ww * cur[n + 2]; }
          }
          if (off) { x += restPts[p * 3]; y += restPts[p * 3 + 1]; z += restPts[p * 3 + 2]; }
          pts[p * 3] = x; pts[p * 3 + 1] = y; pts[p * 3 + 2] = z;
        }
        for (const t of e.targets) {
          const attr = t.obj.geometry.attributes.position, arr = attr.array, src = t.src;
          for (let v = 0; v < src.length; v++) { const s = src[v] * 3; arr[v * 3] = pts[s]; arr[v * 3 + 1] = pts[s + 1]; arr[v * 3 + 2] = pts[s + 2]; }
          attr.needsUpdate = true; t.obj.geometry.computeVertexNormals(); t.obj.geometry.computeBoundingSphere();
        }
      }
    }
    for (const L of pb.liquids) {
      const f = a < 0.5 ? i : j;
      if (L.frame === f) continue;
      let g = L.cache.get(f);
      if (g === undefined) {
        quantFrame(L.l.particles, L.data, f, L.buf);
        g = liquidGeometry(L.buf, L.spacing);
        L.cache.set(f, g);
      }
      L.frame = f;
      L.mesh.visible = !!g;
      if (g) L.mesh.geometry = g;
    }
    if (pb.grip) {
      const g = pb.grip;
      pb.gripMesh.position.set(g[i * 3] + (g[j * 3] - g[i * 3]) * a, g[i * 3 + 1] + (g[j * 3 + 1] - g[i * 3 + 1]) * a, g[i * 3 + 2] + (g[j * 3 + 2] - g[i * 3 + 2]) * a);
      pb.gripMesh.visible = Number.isFinite(pb.gripMesh.position.x);
    }
    this.ui.scrub.value = String(Math.round(this.t / pb.duration * 1000));
    this.ui.time.textContent = this.t.toFixed(1) + ' / ' + pb.duration.toFixed(1) + ' s';
  }
}
