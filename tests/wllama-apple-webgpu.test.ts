import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

function patch(name: string) {
  return readFileSync(new URL('../scripts/wllama/patches/' + name, import.meta.url), 'utf8');
}

function checkedAt<T>(values: ArrayLike<T>, index: number): T {
  const value = values[index];
  if (value === undefined) throw new RangeError('Out-of-bounds test index ' + index);
  return value;
}

function visit(counts: number[] | Uint8Array, index: number) {
  counts[index] = checkedAt(counts, index) + 1;
}

const group = patch('0031-apple-single-subgroup.patch');
const input = patch('0032-apple-vec4-input.patch');
const prefill = patch('0033-apple-prefill-step4.patch');
const widths = [1536, 2048, 6144];

describe('Apple WebGPU k-quant specializations', () => {
  it('limits a single subgroup to the measured floating-input shapes', () => {
    expect(group).toContain('!key.src_overlap && key.src1_type == GGML_TYPE_F32');
    expect(group).toContain('key.num_cols >= 1 && key.num_cols <= 4');
    expect(group).toContain('k == 1536 || k == 2048 || k == 6144');
    expect(group).toContain('key.wg_size = 32;');
    expect(group.indexOf('key.wg_size = 32;')).toBeLessThan(
      group.indexOf('mul_mat_vec_pipelines.find(key)'),
    );
    for (const k of widths) {
      const visits = Array<number>(k / 256).fill(0);
      for (let groupIndex = 0; groupIndex < 32 / 16; groupIndex++) {
        for (let block = groupIndex; block < visits.length; block += 32 / 16) {
          visit(visits, block);
        }
      }
      expect(visits.every((count) => count === 1)).toBe(true);
    }
  });

  it('distinguishes vector reads from scalar reads in the pipeline cache', () => {
    expect(input).toContain('!src_overlap && ggml_webgpu_tensor_misalignment(ctx, src1) % 16 == 0');
    expect(input).toContain('src1->nb[0] == sizeof(float)');
    for (const i of [1, 2, 3]) expect(input).toContain('src1->nb[' + i + '] % 16 == 0');
    expect(input).toContain('apple_vec4 == other.apple_vec4');
    expect(input).toContain('ggml_webgpu_hash_combine(seed, key.apple_vec4)');
    expect(input).toContain('key.apple_vec4 = src1_aligned && key.num_cols >= 2');
    expect(input).toContain('src1: array<vec4<f32>>;');
    expect(input).toContain('src1: array<SRC1_TYPE>;');
  });

  it('covers every activation once per block with aligned four-value reads', () => {
    const offsets = [...input.matchAll(/SRC1\[\(col_base \+ (\d+)u\) \/ 4u\]/g)].map((m) =>
      Number(m[1]),
    );
    expect(offsets).toEqual([0, 32, 128, 160, 0, 32, 64, 96]);
    for (const quant of ['q4', 'q6']) {
      const starts = quant === 'q4' ? offsets.slice(0, 4) : offsets.slice(4);
      const values = new Set<number>();
      for (let lane = 0; lane < 16; lane++) {
        const base =
          quant === 'q4'
            ? 64 * (lane >> 3) + 4 * (2 * (lane % 4) + ((lane >> 2) % 2))
            : 128 * (lane >> 3) + 4 * (lane % 8);
        for (const off of starts) for (let i = 0; i < 4; i++) values.add(base + off + i);
      }
      expect([...values].sort((a, b) => a - b)).toEqual(Array.from({ length: 256 }, (_, i) => i));
    }
  });

  it('keeps the generic tile and honors partial columns when staging four values', () => {
    expect(prefill).toContain('!key.use_subgroup_matrix && !key.src_overlap');
    expect(prefill).toContain('context.vendor == "apple"');
    expect(prefill).toContain('context.supports_subgroups && context.min_subgroup_size == 32');
    expect(prefill).toContain('context.max_subgroup_size == 32 && key.src1_type == GGML_TYPE_F32');
    expect(prefill).toContain('key.src0_type == GGML_TYPE_Q4_K || key.src0_type == GGML_TYPE_Q6_K');
    expect(prefill).toContain('apple_tile == other.apple_tile');
    expect(prefill).toContain('ggml_webgpu_hash_combine(seed, key.apple_tile)');
    expect(prefill).toContain('array<vec4<f16>, (TILE_SRC0_SHMEM + TILE_SRC1_SHMEM) / 4u>');
    expect(prefill).toContain('var x = vec4<f16>(0.0h);');
    expect(prefill).toContain('if (global_n < params.n)');
    expect(prefill).toContain('shmem[o / 4u] = x;');
    expect(prefill).toContain('acc[i][j] += a[u] * b[u];');
    expect(prefill).toContain('let k_end = min(TILE_K, params.k - k_outer);');
  });
});

describe('Ordered Q4_K products for Apple subgroups', () => {
  const source = patch('0041-apple-q4-fma.patch');
  const lines = source
    .split('\n')
    .filter((line) => line.startsWith('+'))
    .map((line) => line.slice(1))
    .join('\n');

  it('uses the aligned serial path and preserves the correction for all blocks', () => {
    expect(source).toContain('if (key.apple_vec4)');
    expect(lines).toContain('key.apple_serial_groups && key.src0_type == GGML_TYPE_Q4_K');
    expect(lines).toContain('defines.push_back("APPLE_Q4_FMA")');
    expect(lines).toContain('vec4<f32>(x, y).xzyw - vec4<f32>(1024.0)');
    const col = lines.indexOf('for (var col = 0u; col < NUM_COLS; col += 1)');
    expect(col).toBeGreaterThan(0);
    expect(lines.slice(0, col).match(/= k_block_integers\(/g)).toHaveLength(4);
    expect(lines.slice(col).match(/fma\(/g)).toHaveLength(19);
    expect(lines).toContain('acc[col][row] = fma(-dmin,');
    expect(lines).toContain('acc[col][row] + d *');
    expect(lines).toContain('dot[2], scale2, dot[0] * scale0');
  });

  it('extracts exact unsigned nibbles from both halves of four bytes', () => {
    for (let v = 0; v < 256; v++) {
      const bytes = [v, (v + 1) % 256, (v + 63) % 256, (v + 128) % 256];
      const word = bytes.reduce((x, b, j) => x | (b << (8 * j)), 0);
      for (const k of [0, 4]) {
        const nibbles = (word >>> k) & 0x0f0f0f0f;
        const a = (nibbles & 0x003f003f) | 0x64006400;
        const b = ((nibbles >>> 8) & 0x003f003f) | 0x64006400;
        const values = [a, b, a >>> 16, b >>> 16].map((x) => (x & 65535) - 0x6400);
        expect(values).toEqual(bytes.map((x) => (x >>> k) & 15));
      }
    }
  });
});

describe('Ordered Q6_K products for Apple subgroups', () => {
  const source = patch('0043-apple-q6-fma.patch');
  const add = source
    .split('\n')
    .filter((line) => line.startsWith('+'))
    .map((line) => line.slice(1))
    .join('\n');

  it('uses the aligned serial path and unpacks before the column loop', () => {
    expect(source).toContain('if (key.apple_vec4)');
    expect(add).toContain('key.apple_serial_groups && key.src0_type == GGML_TYPE_Q6_K');
    expect(add).toContain('defines.push_back("APPLE_Q6_FMA")');
    expect(add).toContain('vec4<f16>(x, y).xzyw - vec4<f16>(1056.0h)');
    const loop = add.indexOf('for (var col = 0u; col < NUM_COLS; col += 1)');
    expect(loop).toBeGreaterThan(0);
    expect(add.slice(0, loop).match(/= k_block_integers\(/g)).toHaveLength(4);
    expect(add.slice(loop).match(/fma\(/g)).toHaveLength(15);
    expect(add).toContain('sums[2] * f32(sc4)');
  });

  it('recovers signed integers exactly for all 64 values in each byte position', () => {
    const half = (bits: number) => (1 + (bits & 1023) / 1024) * 2 ** (((bits >>> 10) & 31) - 15);
    for (let v = 0; v < 64; v++) {
      const bytes = [v, (v + 7) % 64, (v + 17) % 64, (v + 47) % 64];
      const word = bytes.reduce((x, b, j) => x | (b << (8 * j)), 0);
      const a = (word & 0x00ff00ff) | 0x64006400;
      const b = ((word >>> 8) & 0x00ff00ff) | 0x64006400;
      const values = [a, b, a >>> 16, b >>> 16].map((x) => half(x & 65535) - 1056);
      expect(values).toEqual(bytes.map((x) => x - 32));
    }
  });
});

describe('Apple output consistency', () => {
  const ordered = patch('0034-apple-ordered-sums.patch');
  it('keys the original reduction order independently of the physical group width', () => {
    expect(ordered).toContain('apple_serial_groups == other.apple_serial_groups');
    expect(ordered).toContain('ggml_webgpu_hash_combine(seed, key.apple_serial_groups)');
    expect(ordered).toContain('key.apple_serial_groups ? 32 : wg_size');
    expect(ordered).toContain('std::to_string(wg_size / 32)');
    expect(ordered).toContain('thread_id + 32u * g');
    expect(ordered).toContain('subgroup_invocation_id == g');
    expect(ordered).toContain('subgroupAdd(acc[col][row])');
    expect(ordered).toContain('subgroupAdd(partial[col][row])');
  });
  it('restores the ordered block lists even when one lane contributes two blocks', () => {
    for (const k of widths) {
      const width = Math.min(256, k / 16);
      const groups = width / 32;
      const observed: number[][] = [];
      for (let g = 0; g < groups; g++) {
        for (let lane = 0; lane < 32; lane++) {
          const blocks: number[] = [];
          for (let block = Math.floor((g * 32 + lane) / 16); block < k / 256; block += width / 16) {
            blocks.push(block);
          }
          observed.push(blocks);
        }
      }
      const expected = Array.from({ length: 256 }, () => [] as number[]);
      for (let block = 0; block < k / 256; block++) {
        for (let lane = 0; lane < 16; lane++) {
          checkedAt(expected, 16 * (block % 16) + lane).push(block);
        }
      }
      expect(observed).toEqual(expected.slice(0, width));
      expect(expected.slice(width).every((v) => v.length === 0)).toBe(true);
      expect(groups).toBeLessThanOrEqual(8);
    }
  });
});

describe('Apple ordered Q4_K packets', () => {
  const delta = patch('0035-apple-q4-packets.patch');
  it('only selects Q4_K packets on the ordered vector path', () => {
    expect(delta).toContain('key.apple_serial_groups && key.src0_type == GGML_TYPE_Q4_K');
    expect(delta).toContain('src0: array<vec4<u32>>');
    expect(delta).toContain('unpack2x16float(h.x)');
    expect(delta).toContain('ibase + 5u');
  });
  it('retains block boundaries and all payload bytes', () => {
    for (const block of [0, 1, 7, 23, 6143]) {
      const base = 144 * block;
      const packets = new Set<number>();
      for (let tid = 0; tid < 16; tid++) {
        const im = Math.floor(tid / 8);
        const q = 32 * im + 4 * (2 * (tid % 4) + (Math.floor(tid / 4) % 2));
        const index = Math.floor((base + q) / 16);
        const word = Math.floor(q / 4) % 4;
        for (const skip of [1, 5]) {
          const byte = (index + skip) * 16 + 4 * word;
          expect(byte).toBe(base + 16 * skip + q);
          packets.add(byte - base);
        }
        for (let j = 1; j <= 3; j++) {
          expect((base / 16) * 16 + 4 * j + im * 2).toBe(base + 4 + 2 * (im + 2 * (j - 1)));
        }
      }
      expect([...packets].sort((a, b) => a - b)).toEqual(
        Array.from({ length: 32 }, (_, i) => 16 + 4 * i),
      );
    }
  });
});

describe('Apple FP32 input staging', () => {
  const source = patch('0039-apple-grid-input.patch');
  const add = source
    .split('\n')
    .filter((z) => z.startsWith('+'))
    .join('\n');
  it('only enables a vec4 binding for aligned, non-overlapping inputs', () => {
    expect(add).toContain('apple_grid == other.apple_grid');
    expect(add).toContain('ggml_webgpu_hash_combine(seed, key.apple_grid)');
    expect(add).toContain('key.apple_grid = key.apple_tile && grid_aligned');
    expect(add).toContain('!src_overlap && ggml_webgpu_tensor_misalignment(ctx, src1) % 16 == 0');
    for (const dim of [1, 2, 3]) expect(add).toContain('src1->nb[' + dim + '] % 16 == 0');
    expect(add).toContain('src1: array<vec4<f32>>');
    expect(add).toContain('if (global_n < params.n)');
  });
  it('stages each half-precision input packet once, including a partial last tile', () => {
    expect(add).toContain('TILE_SRC0_SHMEM / 4u + (local_n * 4u + j) * 8u + local_m');
    expect(add).toContain('x = vec4<f16>(src1[idx / 4u]);');
    for (const n of [5, 24, 193, 224, 225, 247, 256, 257, 269, 288, 289, 512]) {
      const width = n > 192 && n <= 288 ? 4 * Math.ceil(n / 32) : 8;
      const parts = Math.ceil(n / (width * 4));
      const total = new Set<number>();
      for (let g = 0; g < parts; g++) {
        const packets = new Set<number>();
        for (let t = 0; t < 8 * width; t++) {
          const row = t % 8,
            col = Math.floor(t / 8);
          for (let j = 0; j < 4; j++) {
            const global = g * width * 4 + col * 4 + j;
            const slot = (col * 4 + j) * 8 + row;
            packets.add(slot);
            if (global < n) total.add(global * 8 + row);
          }
        }
        expect(packets.size).toBe(width * 32);
        expect(Math.max(...packets)).toBe(width * 32 - 1);
      }
      expect(total.size).toBe(n * 8);
      expect(Math.max(...total)).toBe(n * 8 - 1);
    }
  });
});

describe('Apple FP32 prefill accumulators', () => {
  it('represents four independent output rows without transposing the stored result', () => {
    const source = patch('0040-apple-prefill-row-vector.patch');
    const add = source
      .split('\n')
      .filter((z) => z.startsWith('+'))
      .join('\n');
    expect(add).toContain('apple_acc4 == other.apple_acc4');
    expect(add).toContain('ggml_webgpu_hash_combine(seed, key.apple_acc4)');
    expect(add).toContain('WEBGPU_MUL_MAT_TILE_M == 4');
    expect(add).toContain('WEBGPU_MUL_MAT_TILE_N == 4');
    expect(add).toContain('var acc: array<vec4<f32>, 4>;');
    expect(add).toContain('dst[dst_idx/VEC_SIZE] = acc[tn][tm];');
    expect(add).toContain('variant += "_rows4";');
    const actual = add
      .slice(add.indexOf('var acc:'))
      .split('\n')
      .filter((line) => line.includes('+='))
      .map((line) => line.slice(1).trim());
    const expected = [];
    for (let i = 0; i < 4; i++) {
      const col = [0, 1, 2, 3].map((r) => 'a' + r + '[' + i + ']').join(', ');
      expect(add).toContain('let col' + i + ' = vec4<f32>(' + col + ');');
      for (let j = 0; j < 4; j++)
        expected.push('acc[' + j + '] += col' + i + ' * b' + j + '[' + i + '];');
    }
    expect(actual).toEqual(expected);
  });
});

describe('Apple register-tiled prefill', () => {
  it('keeps the cache key, dispatch and shader dimensions in sync', () => {
    const tile = patch('0038-apple-two-input-tiles.patch');
    expect(tile).toContain('wg_size_n == other.wg_size_n');
    expect(tile).toContain('ggml_webgpu_hash_combine(seed, key.wg_size_n)');
    expect(tile).toContain('"WORKGROUP_SIZE_N=" + std::to_string(key.wg_size_n)');
    expect(tile).toContain('decisions->wg_size_n       = key.wg_size_n;');
    expect(tile).toContain('n > 192 && n <= 288');
    expect(tile).toContain('limits.maxComputeWorkgroupSizeX');
    expect(tile).toContain('mem <= context.wg_mem_limit_bytes');
    expect(tile).toContain('4u * ((static_cast<uint32_t>(n) + 31u) / 32u)');
    for (let n = 193; n <= 288; n++) {
      const wgN = 4 * Math.ceil(n / 32);
      expect([28, 32, 36]).toContain(wgN);
      const colsPerTile = wgN * 4;
      expect(Math.ceil(n / colsPerTile)).toBe(2);
      expect(2 * colsPerTile).toBe(32 * Math.ceil(n / 32));
      expect(2 * 32 * (32 + colsPerTile)).toBeLessThanOrEqual(16384);
    }
  });
});

describe('Apple RMS normalization and broadcast multiply', () => {
  const rms = patch('0037-apple-rms-ordered.patch');
  it('checks each binding, reduction width and alias before the cache lookup', () => {
    expect(rms).toContain('caps.min_subgroup_size == 32 && caps.max_subgroup_size == 32');
    expect(rms).toContain('!src_overlap');
    expect(rms).toContain('aligned(rn_src) && aligned(mul_src) && aligned(dst)');
    expect(rms).toContain('ggml_webgpu_tensor_misalignment(ctx, t) % 16 == 0');
    expect(rms).toContain('mul_src->ne[1] == 1 && mul_src->ne[2] == 1 && mul_src->ne[3] == 1');
    expect(rms).toContain('apple_wg_size == other.apple_wg_size');
    expect(rms).toContain('ggml_webgpu_hash_combine(seed, key.apple_wg_size)');
    expect(rms).toContain('!ggml_webgpu_tensor_binding_overlap(ctx->global_ctx, mul_src, dst)');
  });
  it('uses the original reduction tree for width 128 and 1536', () => {
    expect(rms).toContain('width == 128 ? 32 : 256');
    expect(rms).toContain('context.max_wg_size == 1024 ? apple_wg_size : 0');
    expect(rms).toContain('var<workgroup> scratch: array<vec4<f32>, WG_SIZE>');
    expect(rms).toContain('scratch[lane / 4u + 8u][lane % 4u]');
    expect(rms).toContain('total = subgroupShuffle(total, 0u)');
    for (const d of [16, 8, 4, 2, 1]) expect(rms).toContain(`subgroupShuffleDown(total, ${d}u)`);
    const add = (x: number, y: number) => Math.fround(x + y);
    for (const [width, threads] of [
      [128, 32],
      [1536, 256],
    ] as const) {
      const terms = Array.from({ length: width }, (_, i) =>
        Math.fround(((i * 1993 + 821) % 853) ** 2 / 1771),
      );
      const prior = Array<number>(1024).fill(0);
      const scratch = Array.from({ length: threads }, () => Array<number>(4).fill(0));
      for (const [i, x] of terms.entries()) {
        prior[i % 1024] = add(prior[i % 1024]!, x);
        const packet = scratch[Math.floor(i / 4) % threads]!;
        packet[i % 4] = add(packet[i % 4]!, x);
      }
      for (let off = 512; off > 0; off >>= 1)
        for (let i = 0; i < off; i++) prior[i] = add(prior[i]!, prior[i + off]!);
      for (let off = threads / 2; off >= 16; off >>= 1) {
        for (let i = 0; i < off; i++)
          for (let j = 0; j < 4; j++) scratch[i]![j] = add(scratch[i]![j]!, scratch[i + off]![j]!);
      }
      const lane = Array.from({ length: 32 }, (_, i) =>
        add(scratch[i >> 2]![i % 4]!, scratch[(i >> 2) + 8]![i % 4]!),
      );
      for (const d of [16, 8, 4, 2, 1])
        for (let i = 0; i < d; i++) lane[i] = add(lane[i]!, lane[i + d]!);
      expect(lane[0]).toBe(prior[0]);
    }
  });
});

describe.each([
  '0045-apple-2b-serial.patch',
  '0046-apple-2b-slim.patch',
  '0047-apple-2b-load.patch',
  '0048-apple-2b-tile.patch',
])('Apple 2B shape extension in %s', (fileName) => {
  const source = patch(fileName);
  const additions = source
    .split('\n')
    .filter((s) => s.startsWith('+'))
    .join('\n');

  it('keeps the previous Apple gates and widens only the selected path', () => {
    expect(source.match(/^diff --git /gm)).toHaveLength(1);
    expect(source).toContain('ggml-webgpu-shader-lib.hpp');
    if (fileName.endsWith('-load.patch')) {
      expect(additions).toContain('key.apple_vec4 = src1_aligned && key.num_cols >= 2;');
      expect(source).toContain(
        'key.apple_vec4 = (k == 1536 || k == 2048 || k == 6144) && src1_aligned',
      );
    } else if (fileName.endsWith('-slim.patch')) {
      expect(additions).toContain('if (k == 2560 || k == 3072)');
      expect(additions).toContain('key.wg_size = static_cast<uint32_t>(k / 16);');
      expect(source).toContain('key.apple_serial_groups = true;');
    } else {
      expect(additions).toContain(
        'k == 1536 || k == 2048 || k == 6144 || k == 2560 || k == 3072 || k == 10240',
      );
      if (fileName.endsWith('-group.patch')) {
        expect(source).toContain('key.wg_size = 32;');
        expect(additions).toContain('k == 6144) && src1_aligned && key.num_cols >= 2;');
      } else {
        if (fileName.endsWith('-serial.patch')) {
          expect(source).toContain('key.apple_serial_groups = true;');
          expect(additions).toContain('k == 6144) && src1_aligned && key.num_cols >= 2;');
          return;
        }
        expect(fileName.endsWith('-tile.patch')).toBe(true);
        expect(source).toContain('key.src0_type == GGML_TYPE_Q6_K');
      }
    }
  });

  it('covers complete 256-value blocks on each of the three larger row widths', () => {
    for (const k of [2560, 3072, 10240]) {
      const active = Array<number>(k / 256).fill(0);
      for (let half = 0; half < 2; half++) {
        for (let j = half; j < active.length; j += 2) visit(active, j);
      }
      const stride = Math.min(k / 256, 16);
      const sequenceIds = (width: number) =>
        Array.from({ length: 16 }, (_, index) => {
          const blocks: number[] = [];
          if (index < width) for (let i = index; i < k / 256; i += width) blocks.push(i);
          return blocks;
        });
      expect(sequenceIds(stride)).toEqual(sequenceIds(16));
      expect(active.length * 256).toBe(k);
      expect(active.every((count) => count === 1)).toBe(true);
    }
  });
});

describe('Apple vector attention on 128-element heads', () => {
  const attn = patch('0036-apple-attn-decode-ordered.patch');
  it('limits the specialization to the tested layout and keys the mask mode', () => {
    expect(attn).toContain('context.vendor == "apple" && context.supports_subgroups');
    expect(attn).toContain('context.min_subgroup_size == 32 && context.max_subgroup_size == 32');
    expect(attn).toContain('a.head_dim_qk == 128 && a.head_dim_v == 128');
    expect(attn).toContain('!a.kv_overlap && a.has_mask && !a.has_sinks && !a.uses_logit_softcap');
    expect(attn).toContain('q->ne[1] >= 1 && q->ne[1] <= 4 && q->ne[2] == 16');
    expect(attn).toContain('(k->ne[1] == 256 || k->ne[1] == 512)');
    expect(attn).toContain('apple_decode == other.apple_decode');
    expect(attn).toContain('ggml_webgpu_hash_combine(seed, key.apple_decode)');
    expect(attn).toContain('const bool use_blk = op.has_mask && !decisions->apple_decode;');
    expect(attn).toContain('subgroupAll(bias <= -65504.0)');
  });
  it('covers each key tile and each output lane exactly once per head', () => {
    expect(attn).toContain('tile += params.nwg * 32u');
    expect(attn).toContain('let part = row * params.nwg + split;');
    for (const kv of [256, 512]) {
      const nwg = kv / 64;
      const counts = Array<number>(kv).fill(0);
      const channels = Array<number>(128).fill(0);
      for (let lane = 0; lane < 32; lane++) {
        for (let s = 0; s < nwg; s++)
          for (let k = s * 32; k < kv; k += nwg * 32) visit(counts, k + lane);
        for (let c = 0; c < 4; c++) visit(channels, lane * 4 + c);
      }
      expect([...counts, ...channels].every((x) => x === 1)).toBe(true);
    }
  });
});

describe.each([
  {
    quant: 'q4',
    fileName: '0042-apple-q4-paired-rows.patch',
    rows: [4, 3, 2],
    dims: [1536, 2304, 12288],
  },
  {
    quant: 'q6',
    fileName: '0044-apple-q6-paired-rows.patch',
    rows: [2, 3, 2],
    dims: [1536, 2304, 107520],
  },
])('Pairs of 16 lanes for $quant on Apple GPUs', ({ fileName, rows, dims, quant }) => {
  const block = patch(fileName);
  const flag = 'apple_' + quant + '_teams';
  it('keys the specialization separately and restricts dense tensor layouts', () => {
    expect(block).toContain(flag + ' == other.' + flag);
    expect(block).toContain('ggml_webgpu_hash_combine(seed, key.' + flag + ')');
    expect(block).toContain('key.apple_serial_groups && key.apple_vec4 && key.num_cols >= 2');
    expect(block).toContain('x->nb[0] == sizeof(float)');
    expect(block).toContain('y->nb[1] == sizeof(float) * m');
    const [a, b, c] = rows.map((x) => 2 * x);
    expect(block).toContain(
      'outputs_per_wg = key.num_cols == 2 ? ' + a + ' : key.num_cols == 3 ? ' + b + ' : ' + c + ';',
    );
    expect(block).toContain('APPLE_PAIR_TILE=');
  });

  it('assigns complete rows to each half and reconstructs the 32-lane reduction', () => {
    for (const r of rows) {
      if (r === 0) continue;
      for (const m of dims) {
        const groups = m / (2 * r);
        expect(Number.isInteger(groups)).toBe(true);
        expect(groups).toBeLessThanOrEqual(65535);
        const seen = new Uint8Array(m);
        for (let g = 0; g < groups; g++) {
          for (let half = 0; half < 2; half++) {
            for (let i = 0; i < r; i++) visit(seen, g * 2 * r + half * r + i);
          }
        }
        expect(seen.every((v) => v === 1)).toBe(true);
      }
    }
    const add = (v: number[]) => {
      let a = v;
      for (let d = 1; d < v.length; d *= 2) {
        a = a.map((x, i) => Math.fround(x + checkedAt(a, i ^ d)));
      }
      return checkedAt(a, 0);
    };
    for (const scale of [1, 1e-6, 1e10]) {
      const v = Array.from({ length: 32 }, (_, j) => Math.fround(Math.sin(j + 0.25) * scale));
      expect(Math.fround(add(v.slice(0, 16)) + add(v.slice(16)))).toBe(add(v));
    }
  });
});
