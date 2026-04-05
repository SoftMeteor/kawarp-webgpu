/**
 * Kawarp - Fluid Animated Background Renderer
 *
 * Creates a fluid, animated background effect similar to Apple Music's album art visualization.
 * Uses WebGPU with Kawase blur and domain warping techniques.
 *
 * Optimized architecture:
 * - Blur runs on small textures (128x128) only when image changes
 * - Smooth crossfade transitions between images
 * - Per-frame work is minimal: just blend + warp + output
 */

export interface KawarpOptions {
  warpIntensity?: number;
  blurPasses?: number;
  animationSpeed?: number;
  transitionDuration?: number;
  saturation?: number;
  tintColor?: [number, number, number];
  tintIntensity?: number;
  dithering?: number;
  scale?: number;
}

interface GPUFramebuffer {
  texture: GPUTexture;
  view: GPUTextureView;
}

// Size for blur operations (small = fast)
const BLUR_SIZE = 128;
const INTERMEDIATE_FORMAT: GPUTextureFormat = "rgba16float";

// ── WGSL Shaders ─────────────────────────────────────────────────────────────

const VERTEX_WGSL = /* wgsl */`
struct VertIn  { @location(0) pos: vec2f, @location(1) uv: vec2f }
struct VertOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn main(v: VertIn) -> VertOut {
  return VertOut(vec4f(v.pos, 0.0, 1.0), v.uv);
}
`;

const KAWASE_BLUR_WGSL = /* wgsl */`
struct U { res: vec2f, off: f32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;
@fragment fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let s = 1.0 / u.res;
  return (
    textureSample(tex, smp, uv + vec2f(-u.off, -u.off) * s) +
    textureSample(tex, smp, uv + vec2f( u.off, -u.off) * s) +
    textureSample(tex, smp, uv + vec2f(-u.off,  u.off) * s) +
    textureSample(tex, smp, uv + vec2f( u.off,  u.off) * s)
  ) * 0.25;
}
`;

const BLEND_WGSL = /* wgsl */`
struct U { blend: f32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var t1: texture_2d<f32>;
@group(0) @binding(2) var t2: texture_2d<f32>;
@group(0) @binding(3) var smp: sampler;
@fragment fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  return mix(textureSample(t1, smp, uv), textureSample(t2, smp, uv), u.blend);
}
`;

const TINT_WGSL = /* wgsl */`
struct U { tintColor: vec3f, tintIntensity: f32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;
@fragment fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  var c = textureSample(tex, smp, uv);
  let mask = 1.0 - smoothstep(0.0, 0.5, dot(c.rgb, vec3f(0.299, 0.587, 0.114)));
  return vec4f(mix(c.rgb, u.tintColor, mask * u.tintIntensity), c.a);
}
`;

const DOMAIN_WARP_WGSL = /* wgsl */`
struct U { time: f32, intensity: f32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;

fn m289v3(x: vec3f) -> vec3f { return x - floor(x * (1.0/289.0)) * 289.0; }
fn m289v2(x: vec2f) -> vec2f { return x - floor(x * (1.0/289.0)) * 289.0; }
fn perm(x: vec3f) -> vec3f   { return m289v3(((x*34.0)+1.0)*x); }

fn snoise(v: vec2f) -> f32 {
  let C  = vec4f(0.211324865405187, 0.366025403784439, -0.577350269189626, 0.024390243902439);
  let i  = floor(v + dot(v, C.yy));
  let x0 = v - i + dot(i, C.xx);
  let i1 = select(vec2f(0.0,1.0), vec2f(1.0,0.0), x0.x > x0.y);
  var x12 = x0.xyxy + C.xxzz;
  x12 = vec4f(x12.xy - i1, x12.zw);
  let im = m289v2(i);
  let p  = perm(perm(im.y + vec3f(0.0,i1.y,1.0)) + im.x + vec3f(0.0,i1.x,1.0));
  var m  = max(0.5 - vec3f(dot(x0,x0), dot(x12.xy,x12.xy), dot(x12.zw,x12.zw)), vec3f(0.0));
  m = m*m; m = m*m;
  let x  = 2.0*fract(p*C.www) - 1.0;
  let h  = abs(x) - 0.5;
  let a0 = x - floor(x+0.5);
  m *= 1.79284291400159 - 0.85373472095314*(a0*a0 + h*h);
  let g = vec3f(a0.x*x0.x+h.x*x0.y, a0.y*x12.x+h.y*x12.y, a0.z*x12.z+h.z*x12.w);
  return 130.0 * dot(m, g);
}

@fragment fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let t  = u.time * 0.05;
  let cw = 1.0 - smoothstep(0.0, 0.7, length(uv - 0.5));
  let n1 = snoise(uv*0.35 + vec2f(t,       t*0.7));
  let n2 = snoise(uv*0.35 + vec2f(-t*0.8,  t*0.5) + vec2f(50.0, 50.0));
  let n3 = snoise(uv*0.9  + vec2f(t*1.2,  -t)     + vec2f(100.0, 0.0));
  let n4 = snoise(uv*0.9  + vec2f(-t,      t*1.1)  + vec2f(0.0,  100.0));
  let warp = vec2f(n1*0.65+n3*0.35, n2*0.65+n4*0.35) * cw;
  return textureSample(tex, smp, clamp(uv + warp*u.intensity, vec2f(0.0), vec2f(1.0)));
}
`;

const OUTPUT_WGSL = /* wgsl */`
struct U { sat: f32, dither: f32, time: f32, scale: f32, res: vec2f }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;
fn hash(p: vec3f) -> f32 {
  var q = fract(p * 0.1031); q += dot(q, q.zyx + 31.32);
  return fract((q.x + q.y) * q.z);
}
@fragment fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
  var c = textureSample(tex, smp, clamp((uv - 0.5) / u.scale + 0.5, vec2f(0.0), vec2f(1.0)));
  c = vec4f(c.rgb * (1.0 - dot(uv - 0.5, uv - 0.5) * 0.3), c.a);
  let gray = dot(c.rgb, vec3f(0.299, 0.587, 0.114));
  c = vec4f(mix(vec3f(gray), c.rgb, u.sat), c.a);
  let noise = hash(vec3f(floor(uv * u.res), floor(u.time * 60.0)));
  return vec4f(c.rgb + (noise - 0.5) * u.dither, c.a);
}
`;

export class Kawarp {
  private canvas: HTMLCanvasElement;
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private canvasFormat: GPUTextureFormat;

  // Pipelines
  private blurPipeline!: GPURenderPipeline;
  private blendPipeline!: GPURenderPipeline;
  private tintPipeline!: GPURenderPipeline;
  private warpPipeline!: GPURenderPipeline;
  private outputPipeline!: GPURenderPipeline;

  // Buffers
  private vertexBuffer!: GPUBuffer;
  // Blur pass uniform buffers: indices 0–39 hold offset=(i+0.5), index 40 holds offset=0 (final copy)
  private blurPassBuffers!: GPUBuffer[];
  private tintUniforms!: GPUBuffer;
  private blendUniforms!: GPUBuffer;
  private warpUniforms!: GPUBuffer;
  private outputUniforms!: GPUBuffer;

  // Sampler
  private sampler!: GPUSampler;

  // Source texture (original image)
  private sourceTexture!: GPUTexture;
  private sourceTextureView!: GPUTextureView;

  // Small FBOs for blur (BLUR_SIZE × BLUR_SIZE)
  private blurFBO1!: GPUFramebuffer;
  private blurFBO2!: GPUFramebuffer;

  // Album FBOs for crossfade
  private currentAlbumFBO!: GPUFramebuffer;
  private nextAlbumFBO!: GPUFramebuffer;

  // Full-res FBO for warp output
  private warpFBO!: GPUFramebuffer;

  // Animation state
  private animationId: number | null = null;
  private lastFrameTime = 0;
  private accumulatedTime = 0;
  private isPlaying = false;

  // Transition state
  private isTransitioning = false;
  private transitionStartTime = 0;
  private _transitionDuration: number;

  // Options
  private _warpIntensity: number;
  private _blurPasses: number;
  private _animationSpeed: number;
  private _targetAnimationSpeed: number;
  private _saturation: number;
  private _tintColor: [number, number, number];
  private _tintIntensity: number;
  private _dithering: number;
  private _scale: number;
  private hasImage = false;

  static async create(
    canvas: HTMLCanvasElement,
    options: KawarpOptions = {},
  ): Promise<Kawarp> {
    if (!navigator.gpu) throw new Error("WebGPU not supported");
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("No WebGPU adapter found");
    const device = await adapter.requestDevice();
    return new Kawarp(canvas, device, options);
  }

  private constructor(
    canvas: HTMLCanvasElement,
    device: GPUDevice,
    options: KawarpOptions,
  ) {
    this.canvas = canvas;
    this.device = device;
    this.canvasFormat = navigator.gpu.getPreferredCanvasFormat();

    const ctx = canvas.getContext("webgpu") as GPUCanvasContext | null;
    if (!ctx) throw new Error("WebGPU context unavailable");
    this.context = ctx;
    ctx.configure({ device, format: this.canvasFormat, alphaMode: "opaque" });

    this._warpIntensity = options.warpIntensity ?? 1.0;
    this._blurPasses = options.blurPasses ?? 8;
    this._animationSpeed = options.animationSpeed ?? 1.0;
    this._targetAnimationSpeed = this._animationSpeed;
    this._transitionDuration = options.transitionDuration ?? 1000;
    this._saturation = options.saturation ?? 1.5;
    this._tintColor = options.tintColor ?? [0.157, 0.157, 0.235];
    this._tintIntensity = options.tintIntensity ?? 0.15;
    this._dithering = options.dithering ?? 0.008;
    this._scale = options.scale ?? 1.0;

    this.initGPU(device);
    this.resize();
  }

  private initGPU(device: GPUDevice): void {
    // Interleaved vertex buffer: [x, y, u, v] × 6 vertices
    // V coordinate is flipped: WebGPU textures have y=0 at top while NDC y=1 maps to top,
    // so flip V so the image renders right-side up.
    const verts = new Float32Array([
      -1, -1,  0, 1,
       1, -1,  1, 1,
      -1,  1,  0, 0,
      -1,  1,  0, 0,
       1, -1,  1, 1,
       1,  1,  1, 0,
    ]);
    this.vertexBuffer = device.createBuffer({
      size: verts.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.vertexBuffer, 0, verts);

    const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    this.tintUniforms   = device.createBuffer({ size: 16, usage: U });
    this.blendUniforms  = device.createBuffer({ size: 16, usage: U });
    this.warpUniforms   = device.createBuffer({ size: 16, usage: U });
    // OutputUniforms: { sat, dither, time, scale, res } → 24 bytes; allocate 32
    this.outputUniforms = device.createBuffer({ size: 32, usage: U });

    // Pre-allocate one uniform buffer per blur pass so all passes can be
    // recorded into a single command encoder (each pass needs a distinct offset).
    // Index i (0–39): offset = i + 0.5; index 40: offset = 0.0 (final copy pass).
    this.blurPassBuffers = [];
    for (let i = 0; i <= 40; i++) {
      const buf = device.createBuffer({ size: 16, usage: U });
      const off = i < 40 ? i + 0.5 : 0.0;
      device.queue.writeBuffer(buf, 0, new Float32Array([BLUR_SIZE, BLUR_SIZE, off, 0]));
      this.blurPassBuffers.push(buf);
    }

    this.sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });

    this.sourceTexture = this.makeSourceTexture(1, 1);
    this.sourceTextureView = this.sourceTexture.createView();

    // Bind group layouts
    const singleBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: {} },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
      ],
    });
    const doubleBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: {} },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: {} },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
      ],
    });

    const vtxLayout: GPUVertexBufferLayout = {
      arrayStride: 16,
      attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x2" },
        { shaderLocation: 1, offset: 8, format: "float32x2" },
      ],
    };

    const vert = device.createShaderModule({ code: VERTEX_WGSL });
    const singleLayout = device.createPipelineLayout({ bindGroupLayouts: [singleBGL] });
    const doubleLayout = device.createPipelineLayout({ bindGroupLayouts: [doubleBGL] });

    const mkPipe = (
      fragCode: string,
      format: GPUTextureFormat,
      layout: GPUPipelineLayout,
    ): GPURenderPipeline =>
      device.createRenderPipeline({
        layout,
        vertex: { module: vert, entryPoint: "main", buffers: [vtxLayout] },
        fragment: {
          module: device.createShaderModule({ code: fragCode }),
          entryPoint: "main",
          targets: [{ format }],
        },
        primitive: { topology: "triangle-list" },
      });

    this.blurPipeline   = mkPipe(KAWASE_BLUR_WGSL, INTERMEDIATE_FORMAT, singleLayout);
    this.tintPipeline   = mkPipe(TINT_WGSL,         INTERMEDIATE_FORMAT, singleLayout);
    this.warpPipeline   = mkPipe(DOMAIN_WARP_WGSL,  INTERMEDIATE_FORMAT, singleLayout);
    this.blendPipeline  = mkPipe(BLEND_WGSL,        INTERMEDIATE_FORMAT, doubleLayout);
    this.outputPipeline = mkPipe(OUTPUT_WGSL,       this.canvasFormat,   singleLayout);

    this.blurFBO1        = this.createFBO(BLUR_SIZE, BLUR_SIZE);
    this.blurFBO2        = this.createFBO(BLUR_SIZE, BLUR_SIZE);
    this.currentAlbumFBO = this.createFBO(BLUR_SIZE, BLUR_SIZE);
    this.nextAlbumFBO    = this.createFBO(BLUR_SIZE, BLUR_SIZE);
    this.warpFBO         = this.createFBO(1, 1); // resized in resize()
  }

  // ── Getters and setters ────────────────────────────────────────────────────

  get warpIntensity(): number { return this._warpIntensity; }
  set warpIntensity(value: number) {
    this._warpIntensity = Math.max(0, Math.min(1, value));
  }

  get blurPasses(): number { return this._blurPasses; }
  set blurPasses(value: number) {
    const v = Math.max(1, Math.min(40, Math.floor(value)));
    if (v !== this._blurPasses) {
      this._blurPasses = v;
      if (this.hasImage) this.reblurCurrentImage();
    }
  }

  get animationSpeed(): number { return this._targetAnimationSpeed; }
  set animationSpeed(value: number) {
    this._targetAnimationSpeed = Math.max(0.1, Math.min(5, value));
  }

  get transitionDuration(): number { return this._transitionDuration; }
  set transitionDuration(value: number) {
    this._transitionDuration = Math.max(0, Math.min(5000, value));
  }

  get saturation(): number { return this._saturation; }
  set saturation(value: number) {
    this._saturation = Math.max(0, Math.min(3, value));
  }

  get tintColor(): [number, number, number] { return this._tintColor; }
  set tintColor(value: [number, number, number]) {
    const v = value.map((x) => Math.max(0, Math.min(1, x))) as [number, number, number];
    if (v.some((x, i) => x !== this._tintColor[i])) {
      this._tintColor = v;
      if (this.hasImage) this.reblurCurrentImage();
    }
  }

  get tintIntensity(): number { return this._tintIntensity; }
  set tintIntensity(value: number) {
    const v = Math.max(0, Math.min(1, value));
    if (v !== this._tintIntensity) {
      this._tintIntensity = v;
      if (this.hasImage) this.reblurCurrentImage();
    }
  }

  get dithering(): number { return this._dithering; }
  set dithering(value: number) {
    this._dithering = Math.max(0, Math.min(0.1, value));
  }

  get scale(): number { return this._scale; }
  set scale(value: number) {
    this._scale = Math.max(0.01, Math.min(4, value));
  }

  setOptions(options: Partial<KawarpOptions>): void {
    if (options.warpIntensity  !== undefined) this.warpIntensity  = options.warpIntensity;
    if (options.blurPasses     !== undefined) this.blurPasses     = options.blurPasses;
    if (options.animationSpeed !== undefined) this.animationSpeed = options.animationSpeed;
    if (options.transitionDuration !== undefined) this.transitionDuration = options.transitionDuration;
    if (options.saturation     !== undefined) this.saturation     = options.saturation;
    if (options.tintColor      !== undefined) this.tintColor      = options.tintColor;
    if (options.tintIntensity  !== undefined) this.tintIntensity  = options.tintIntensity;
    if (options.dithering      !== undefined) this.dithering      = options.dithering;
    if (options.scale          !== undefined) this.scale          = options.scale;
  }

  getOptions(): Required<KawarpOptions> {
    return {
      warpIntensity:      this._warpIntensity,
      blurPasses:         this._blurPasses,
      animationSpeed:     this._targetAnimationSpeed,
      transitionDuration: this._transitionDuration,
      saturation:         this._saturation,
      tintColor:          this._tintColor,
      tintIntensity:      this._tintIntensity,
      dithering:          this._dithering,
      scale:              this._scale,
    };
  }

  // ── Image loading ──────────────────────────────────────────────────────────

  loadImage(src: string): Promise<void> {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        createImageBitmap(img)
          .then((bitmap) => {
            this.uploadBitmap(bitmap);
            bitmap.close();
            this.processNewImage();
            resolve();
          })
          .catch(reject);
      };
      img.onerror = () => reject(new Error(`Failed to load image: ${src}`));
      img.src = src;
    });
  }

  loadImageElement(
    source: ImageBitmap | HTMLCanvasElement | HTMLVideoElement | OffscreenCanvas,
  ): void {
    this.uploadExternalImage(source);
    this.processNewImage();
  }

  loadImageData(
    data: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
  ): void {
    this.ensureSourceTexture(width, height);
    this.device.queue.writeTexture(
      { texture: this.sourceTexture },
      data instanceof Uint8ClampedArray ? new Uint8Array(data.buffer) : data,
      { bytesPerRow: width * 4 },
      { width, height },
    );
    this.processNewImage();
  }

  loadFromImageData(imageData: ImageData): void {
    this.loadImageData(imageData.data, imageData.width, imageData.height);
  }

  async loadBlob(blob: Blob): Promise<void> {
    const bitmap = await createImageBitmap(blob);
    this.uploadBitmap(bitmap);
    bitmap.close();
    this.processNewImage();
  }

  loadBase64(base64: string): Promise<void> {
    const src = base64.startsWith("data:")
      ? base64
      : `data:image/png;base64,${base64}`;
    return this.loadImage(src);
  }

  async loadArrayBuffer(buffer: ArrayBuffer, mimeType = "image/png"): Promise<void> {
    return this.loadBlob(new Blob([buffer], { type: mimeType }));
  }

  loadGradient(colors: string[], angle = 135): void {
    const size = 512;
    const offscreen = new OffscreenCanvas(size, size);
    const ctx = offscreen.getContext("2d");
    if (!ctx) return;
    const rad = (angle * Math.PI) / 180;
    const grad = ctx.createLinearGradient(
      size / 2 - Math.cos(rad) * size, size / 2 - Math.sin(rad) * size,
      size / 2 + Math.cos(rad) * size, size / 2 + Math.sin(rad) * size,
    );
    colors.forEach((c, i) => grad.addColorStop(i / (colors.length - 1), c));
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
    this.uploadExternalImage(offscreen);
    this.processNewImage();
  }

  // ── Lifecycle ──────────────────────────────────────────────────────────────

  /**
   * Process a new image: blur it and start transition.
   * This is the key optimization — blur only runs here, not every frame!
   */
  private processNewImage(): void {
    [this.currentAlbumFBO, this.nextAlbumFBO] = [
      this.nextAlbumFBO,
      this.currentAlbumFBO,
    ];
    this.blurSourceInto(this.nextAlbumFBO);
    this.hasImage = true;
    this.isTransitioning = true;
    this.transitionStartTime = performance.now();
  }

  /**
   * Re-blur the current image (used when blurPasses or tint changes).
   */
  private reblurCurrentImage(): void {
    this.blurSourceInto(this.nextAlbumFBO);
  }

  /**
   * Blur the source texture into the target FBO (tint applied before blur).
   * All passes are batched into a single command encoder submission.
   */
  private blurSourceInto(targetFBO: GPUFramebuffer): void {
    const device = this.device;

    // Update tint uniforms: { tintColor: vec3f, tintIntensity: f32 }
    device.queue.writeBuffer(
      this.tintUniforms, 0,
      new Float32Array([...this._tintColor, this._tintIntensity]),
    );

    const encoder = device.createCommandEncoder();

    // Step 1: Apply tint to source texture → blurFBO1
    this.drawPass(
      encoder, this.tintPipeline,
      this.makeSingleBG(this.tintPipeline, this.tintUniforms, this.sourceTextureView),
      this.blurFBO1.view, BLUR_SIZE, BLUR_SIZE,
    );

    // Step 2: Kawase blur passes (each pass uses its pre-written uniform buffer)
    let readFBO = this.blurFBO1;
    let writeFBO = this.blurFBO2;

    for (let i = 0; i < this._blurPasses; i++) {
      this.drawPass(
        encoder, this.blurPipeline,
        this.makeSingleBG(this.blurPipeline, this.blurPassBuffers[i], readFBO.view),
        writeFBO.view, BLUR_SIZE, BLUR_SIZE,
      );
      [readFBO, writeFBO] = [writeFBO, readFBO];
    }

    // Step 3: Copy final blur result to targetFBO (blurPassBuffers[40] has offset=0)
    this.drawPass(
      encoder, this.blurPipeline,
      this.makeSingleBG(this.blurPipeline, this.blurPassBuffers[40], readFBO.view),
      targetFBO.view, BLUR_SIZE, BLUR_SIZE,
    );

    device.queue.submit([encoder.finish()]);
  }

  resize(): void {
    const width = this.canvas.width;
    const height = this.canvas.height;
    if (this.warpFBO) this.warpFBO.texture.destroy();
    this.warpFBO = this.createFBO(width, height);
  }

  start(): void {
    if (this.isPlaying) return;
    this.isPlaying = true;
    this.lastFrameTime = performance.now();
    requestAnimationFrame(this.renderLoop);
  }

  stop(): void {
    this.isPlaying = false;
    if (this.animationId !== null) {
      cancelAnimationFrame(this.animationId);
      this.animationId = null;
    }
  }

  renderFrame(time?: number): void {
    const now = performance.now();
    if (time !== undefined) {
      this.render(time, now);
    } else {
      const dt = (now - this.lastFrameTime) / 1000;
      this.lastFrameTime = now;
      this._animationSpeed +=
        (this._targetAnimationSpeed - this._animationSpeed) * 0.05;
      this.accumulatedTime += dt * this._animationSpeed;
      this.render(this.accumulatedTime, now);
    }
  }

  dispose(): void {
    this.stop();
    this.vertexBuffer.destroy();
    this.tintUniforms.destroy();
    this.blendUniforms.destroy();
    this.warpUniforms.destroy();
    this.outputUniforms.destroy();
    this.blurPassBuffers.forEach((b) => b.destroy());
    this.sourceTexture.destroy();
    this.blurFBO1.texture.destroy();
    this.blurFBO2.texture.destroy();
    this.currentAlbumFBO.texture.destroy();
    this.nextAlbumFBO.texture.destroy();
    this.warpFBO.texture.destroy();
  }

  // ── Render loop ────────────────────────────────────────────────────────────

  private renderLoop = (timestamp: DOMHighResTimeStamp): void => {
    if (!this.isPlaying) return;
    const dt = (timestamp - this.lastFrameTime) / 1000;
    this.lastFrameTime = timestamp;
    this._animationSpeed +=
      (this._targetAnimationSpeed - this._animationSpeed) * 0.05;
    this.accumulatedTime += dt * this._animationSpeed;
    this.render(this.accumulatedTime, timestamp);
    this.animationId = requestAnimationFrame(this.renderLoop);
  };

  /**
   * Main render: blend album FBOs → domain warp → output.
   * All three passes are batched into a single command encoder submission.
   */
  private render(time: number, timestamp = performance.now()): void {
    const device = this.device;
    const width = this.canvas.width;
    const height = this.canvas.height;

    let blendFactor = 1.0;
    if (this.isTransitioning) {
      const elapsed = timestamp - this.transitionStartTime;
      blendFactor = Math.min(1.0, elapsed / this._transitionDuration);
      if (blendFactor >= 1.0) this.isTransitioning = false;
    }

    const encoder = device.createCommandEncoder();

    let warpSourceView: GPUTextureView;

    if (this.isTransitioning && blendFactor < 1.0) {
      // Blend current → next at small resolution
      device.queue.writeBuffer(
        this.blendUniforms, 0,
        new Float32Array([blendFactor, 0, 0, 0]),
      );
      this.drawPass(
        encoder, this.blendPipeline,
        this.makeDoubleBG(
          this.blendPipeline, this.blendUniforms,
          this.currentAlbumFBO.view, this.nextAlbumFBO.view,
        ),
        this.blurFBO1.view, BLUR_SIZE, BLUR_SIZE,
      );
      warpSourceView = this.blurFBO1.view;
    } else {
      warpSourceView = this.nextAlbumFBO.view;
    }

    // Warp (upscales to full canvas resolution)
    device.queue.writeBuffer(
      this.warpUniforms, 0,
      new Float32Array([time, this._warpIntensity, 0, 0]),
    );
    this.drawPass(
      encoder, this.warpPipeline,
      this.makeSingleBG(this.warpPipeline, this.warpUniforms, warpSourceView),
      this.warpFBO.view, width, height,
    );

    // Output with vignette, saturation and dithering
    // OutputUniforms layout: { sat, dither, time, scale, res }
    // → bytes: [0]=sat [4]=dither [8]=time [12]=scale [16]=res.x [20]=res.y
    device.queue.writeBuffer(
      this.outputUniforms, 0,
      new Float32Array([
        this._saturation, this._dithering, time, this._scale,
        width, height, 0, 0,
      ]),
    );
    this.drawPass(
      encoder, this.outputPipeline,
      this.makeSingleBG(this.outputPipeline, this.outputUniforms, this.warpFBO.view),
      this.context.getCurrentTexture().createView(), width, height,
    );

    device.queue.submit([encoder.finish()]);
  }

  // ── Private helpers ────────────────────────────────────────────────────────

  private drawPass(
    encoder: GPUCommandEncoder,
    pipeline: GPURenderPipeline,
    bindGroup: GPUBindGroup,
    targetView: GPUTextureView,
    width: number,
    height: number,
  ): void {
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: targetView,
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: "clear",
        storeOp: "store",
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.setVertexBuffer(0, this.vertexBuffer);
    pass.setViewport(0, 0, width, height, 0, 1);
    pass.draw(6);
    pass.end();
  }

  private makeSingleBG(
    pipeline: GPURenderPipeline,
    uniformBuffer: GPUBuffer,
    textureView: GPUTextureView,
  ): GPUBindGroup {
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: textureView },
        { binding: 2, resource: this.sampler },
      ],
    });
  }

  private makeDoubleBG(
    pipeline: GPURenderPipeline,
    uniformBuffer: GPUBuffer,
    view1: GPUTextureView,
    view2: GPUTextureView,
  ): GPUBindGroup {
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: view1 },
        { binding: 2, resource: view2 },
        { binding: 3, resource: this.sampler },
      ],
    });
  }

  private createFBO(width: number, height: number): GPUFramebuffer {
    const texture = this.device.createTexture({
      size: { width, height },
      format: INTERMEDIATE_FORMAT,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    return { texture, view: texture.createView() };
  }

  private makeSourceTexture(width: number, height: number): GPUTexture {
    return this.device.createTexture({
      size: { width, height },
      format: "rgba8unorm",
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }

  private ensureSourceTexture(width: number, height: number): void {
    if (
      this.sourceTexture.width !== width ||
      this.sourceTexture.height !== height
    ) {
      this.sourceTexture.destroy();
      this.sourceTexture = this.makeSourceTexture(width, height);
      this.sourceTextureView = this.sourceTexture.createView();
    }
  }

  private uploadBitmap(bitmap: ImageBitmap): void {
    this.ensureSourceTexture(bitmap.width, bitmap.height);
    this.device.queue.copyExternalImageToTexture(
      { source: bitmap },
      { texture: this.sourceTexture },
      { width: bitmap.width, height: bitmap.height },
    );
  }

  private uploadExternalImage(
    source: ImageBitmap | HTMLCanvasElement | HTMLVideoElement | OffscreenCanvas,
  ): void {
    const w =
      source instanceof HTMLVideoElement ? source.videoWidth  : source.width;
    const h =
      source instanceof HTMLVideoElement ? source.videoHeight : source.height;
    this.ensureSourceTexture(w, h);
    this.device.queue.copyExternalImageToTexture(
      { source: source as ImageBitmap },
      { texture: this.sourceTexture },
      { width: w, height: h },
    );
  }
}

export default Kawarp;
