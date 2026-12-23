const $ = id => document.getElementById(id);
const info = await (await fetch('/api/server')).json();
const {width: W, height: H} = info;
const canvas = $('world');

// the world: one texel for each cell, smoothed and lit by the shader
const gl = canvas.getContext('webgl2', {alpha: false, preserveDrawingBuffer: true});
const shader = (type, source) => { const s = gl.createShader(type); gl.shaderSource(s, source); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
const program = gl.createProgram();
gl.attachShader(program, shader(gl.VERTEX_SHADER, `#version 300 es
out vec2 at;
void main() { vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.; at = vec2(p.x, 1. - p.y); gl_Position = vec4(p * 2. - 1., 0, 1); }`));
gl.attachShader(program, shader(gl.FRAGMENT_SHADER, `#version 300 es
precision highp float;
in vec2 at; out vec4 color;
uniform sampler2D cells; uniform vec2 size, knife; uniform float radius, dots;
vec4 smoothly(vec2 p) { // cubic, from four linear samples
  p -= .5; vec2 f = fract(p); p -= f;
  vec2 w0 = (1. - f) * (1. - f) * (1. - f) / 6., w1 = (4. - 6. * f * f + 3. * f * f * f) / 6., w3 = f * f * f / 6., w2 = 1. - w0 - w1 - w3;
  vec2 a = w0 + w1, b = w2 + w3, l = (p - .5 + w1 / a) / size, h = (p + 1.5 + w3 / b) / size;
  return texture(cells, l) * a.x * a.y + texture(cells, vec2(h.x, l.y)) * b.x * a.y + texture(cells, vec2(l.x, h.y)) * a.x * b.y + texture(cells, h) * b.x * b.y;
}
void main() {
  vec2 p = at * size;
  vec3 ground = mix(vec3(.05, .075, .11), vec3(.025, .035, .06), length(at - .5) * 1.4);
  vec2 g = abs(fract(p) - .5);
  ground += .012 * smoothstep(.12, .0, min(.5 - g.x, .5 - g.y));
  float shade = smoothly(p - vec2(1., 2.2)).a; ground *= 1. - .55 * shade;
  vec3 glow = vec3(0);
  for (int i = 0; i < 12; i++) { float t = float(i) * 2.4, r = 1.5 + float(i) * .55; glow += texture(cells, (p + r * vec2(cos(t), sin(t))) / size).rgb; }
  vec4 c = smoothly(p);
  float edge = smoothstep(.18, .62, c.a);
  vec3 body = c.rgb / max(c.a, .3);
  color.rgb = mix(ground + glow / 12. * .22, body, edge);
  if (dots > .5) { vec4 n = texelFetch(cells, ivec2(p), 0); float d = smoothstep(.5, .38, length(fract(p) - .5)); color.rgb = mix(ground * .7, n.rgb / max(n.a, .4), d * step(.1, n.a)); }
  if (radius > 0.) { float d = abs(length(p - knife) - radius); color.rgb = mix(color.rgb, vec3(1., .55, .55), smoothstep(.45, .15, d) * .9); }
  color.a = 1.;
}`));
gl.linkProgram(program); gl.useProgram(program);
gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4 * W * H));
const set = name => gl.getUniformLocation(program, name);
gl.uniform2f(set('size'), W, H);
const uniforms = {knife: set('knife'), radius: set('radius'), dots: set('dots')};
new ResizeObserver(() => { const r = canvas.getBoundingClientRect(), d = Math.min(2, devicePixelRatio); canvas.width = r.width * d; canvas.height = r.height * d; }).observe(canvas);

let newest = null, tool = 'cut', pointer = null, down = false, showDots = false, socket;
const RADIUS = 5;
function frame() {
  if (newest) { gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, newest); newest = null; }
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.uniform2f(uniforms.knife, ...(pointer ?? [0, 0]));
  gl.uniform1f(uniforms.radius, pointer && tool === 'cut' ? RADIUS : 0);
  gl.uniform1f(uniforms.dots, showDots ? 1 : 0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

const send = text => { if (socket?.readyState === WebSocket.OPEN) socket.send(text); };
const at = e => { const r = canvas.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * W, (e.clientY - r.top) / r.height * H]; };
const cut = (from, to) => { // no gaps when the mouse is fast
  const count = Math.max(1, Math.ceil(Math.hypot(to[0] - from[0], to[1] - from[1]) / 3));
  for (let i = 1; i <= count; i++) send(`cut ${(from[0] + (to[0] - from[0]) * i / count).toFixed(1)} ${(from[1] + (to[1] - from[1]) * i / count).toFixed(1)} ${RADIUS}`);
};
canvas.onpointerdown = e => {
  canvas.setPointerCapture(e.pointerId); pointer = at(e); hint('');
  if (tool === 'cut') { down = true; cut(pointer, pointer); } else send(`plant ${tool} ${Math.round(pointer[0])} ${Math.round(pointer[1])}`);
};
canvas.onpointermove = e => { const next = at(e); if (down) cut(pointer, next); pointer = next; };
canvas.onpointerup = canvas.onpointercancel = () => { down = false; };
canvas.onpointerleave = () => { if (!down) pointer = null; };

const choose = (next, button) => { tool = next; document.querySelectorAll('#tools button').forEach(b => { b.ariaPressed = String(b === button); }); };
$('knife').onclick = () => { choose('cut', $('knife')); hint('Drag through a creature'); };
info.creatures.forEach((name, kind) => {
  const b = document.createElement('button'), image = new Image();
  image.src = `/api/creatures/${name}`; image.alt = name; b.title = name; b.ariaPressed = 'false'; b.append(image);
  b.onclick = () => { choose(kind, b); hint(`Click free ground to plant a ${name}, or a creature to turn it into one`); };
  $('tools').append(b);
});
const hint = text => { if (text) $('hint').textContent = text; $('hint').className = text ? '' : 'gone'; };
const toggle = (id, act) => { $(id).onclick = () => { const on = $(id).ariaPressed !== 'true'; $(id).ariaPressed = String(on); act(on); }; };
const speed = () => send(`speed ${$('pause').ariaPressed === 'true' ? 0 : $('fast').ariaPressed === 'true' ? 4 : 1}`);
toggle('pause', speed); toggle('fast', speed); toggle('dots', on => { showDots = on; });
$('all').onclick = () => send('all'); $('clear').onclick = () => { send('clear'); hint('Pick a creature and click the ground'); };

// how this start went; the GPU's part comes a little later
let started = false;
async function facts() {
  const server = await (await fetch('/api/server')).json(), s = ms => (ms / 1000).toFixed(2);
  started = server.gpuMillis > 0;
  $('server-facts').textContent = `Java ${server.java}, page after ${s(server.startMillis)} s, ${started ? `GPU after ${s(server.gpuMillis)} s` : 'GPU starting'}, ${server.aotCache ? 'with' : 'without'} Leyden AOT cache`;
  return server;
}

function connect() {
  socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/world`);
  socket.binaryType = 'arraybuffer';
  socket.onopen = async () => {
    const {version} = await facts();
    $('server').className = 'server'; $('server-name').textContent = `Quarkus ${version} is running`; speed();
  };
  socket.onmessage = ({data}) => { newest = new Uint8Array(data); };
  socket.onclose = () => { $('server').className = 'server down'; $('server-name').textContent = 'Quarkus has stopped'; $('server-facts').textContent = 'waiting for it to come back'; $('speed').textContent = ''; setTimeout(connect, 1500); };
}
connect();
let ready = false;
setInterval(async () => {
  if (socket.readyState !== WebSocket.OPEN) return;
  try {
    if (!started) await facts();
    const s = await (await fetch('/api/status')).json();
    if (s.ready && !ready) { ready = true; hint('Drag through a creature and watch it heal'); }
    if (s.problem) hint(`It cannot run here: ${s.problem}`);
    $('speed').textContent = s.ready && s.millis ? `${(W * H).toLocaleString('en')} cells, ${s.millis.toFixed(1)} ms a step on the ${s.device}` : '';
  } catch { /* the socket tells when the server is gone */ }
}, 500);

const escape = s => s.replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'})[c]);
const highlight = text => escape(text).replace(
  /(\/\*[\s\S]*?\*\/|\/\/.*)|("[^"\n]*")|(@\w+)|\b(static|final|void|float|int|long|for|while|if|else|return|new|var|private|char|boolean|class|extends)\b|\b(\d[\w.]*)/g,
  (all, comment, string, annotation, keyword) => `<span class="${comment ? 'c' : string || annotation ? 'a' : keyword ? 'k' : 'n'}">${all}</span>`);
let code;
const select = tab => { document.querySelectorAll('[data-tab]').forEach(b => { b.ariaSelected = String(b.dataset.tab === tab); }); $('code').innerHTML = highlight(code[tab]); $('code').scrollTop = 0; };
document.querySelectorAll('[data-tab]').forEach(b => { b.onclick = () => select(b.dataset.tab); });
toggle('show', async on => { if (on) { code = await (await fetch('/api/code')).json(); select('rule'); } $('panel').hidden = !on; });
