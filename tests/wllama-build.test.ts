import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { describe, expect, it } from 'vitest';
import {
  renderModuleScript,
  renderPthreadScript,
  renderWorkerScript,
} from '../scripts/wllama/artifacts';
import {
  assertShaderConditionals,
  assertWave64ProbePlacement,
} from '../scripts/wllama/webgpu-patch';

const GLUE =
  'var Module=typeof Module!="undefined"?Module:{};var ENVIRONMENT_IS_PTHREAD=false;var mainScriptUrlOrBlob="/wllama-pthread.js";';

const WORKER_CODE = [
  '// const getWModuleConfig',
  '// mainScriptUrlOrBlob',
  "// verb === 'module.init'",
  'globalThis.__result = RUN_OPTIONS;',
].join('\n');

const EXTENSION_ORIGIN = 'chrome-extension://abcdefghijklmnopqrstuvwxyzabcdef';

describe('wllama artifact rendering', () => {
  it('boots the worker from the run options in its url', () => {
    const source = renderWorkerScript(WORKER_CODE);

    expect(source).toContain("searchParams.get('options')");
    expect(source).toContain('importScripts(RUN_OPTIONS.moduleUrl)');
    expect(source).toContain('RUN_OPTIONS.noWebGPU');
    expect(source).toContain('sakuttoInstallFirefoxWebGpuKick');
    expect(source).toContain('var enabled = true');
    expect(source).toContain('RUN_OPTIONS.webgpuDebug');
    expect(source).toContain('__SAKUTTO_WEBGPU_DEBUG__');
    expect(source.replace(/\r\n/g, '\n').trimEnd().endsWith(WORKER_CODE.trimEnd())).toBe(true);
  });

  it('round-trips extension urls through the worker query string', () => {
    const options = {
      pathConfig: {
        'wllama.wasm': `${EXTENSION_ORIGIN}/vendor/wllama/wllama.wasm`,
      },
      nbThread: 0,
      compat: false,
      noWebGPU: true,
      moduleUrl: `${EXTENSION_ORIGIN}/vendor/wllama/wllama-module.js`,
    };
    const workerUrl = `${EXTENSION_ORIGIN}/vendor/wllama/wllama-worker.js?options=${encodeURIComponent(JSON.stringify(options))}`;

    const sandbox: Record<string, unknown> = {
      self: { location: { href: workerUrl } },
      URL,
      importScripts: () => undefined,
      WorkerNavigator: class {},
    };
    runInNewContext(renderWorkerScript(WORKER_CODE), sandbox);

    expect(sandbox.__result).toBeDefined();
    expect(JSON.parse(JSON.stringify(sandbox.__result))).toEqual(options);
  });

  it('refuses worker code that no longer matches the bootstrap', () => {
    expect(() => renderWorkerScript('onmessage = () => {};')).toThrow(/review the static worker/);
  });

  it('wraps the glue in a module initializer after the JSPI stub', () => {
    const source = renderModuleScript(GLUE, 'JSPI module');
    const stubIndex = source.indexOf('WebAssembly.Suspending');
    const glueIndex = source.indexOf('var ___Module');
    const returnIndex = source.lastIndexOf('return Module;');

    expect(source.startsWith('// SPDX-License-Identifier: MIT')).toBe(true);
    expect(source).toContain('function wModuleInit() {');
    expect(source).not.toContain('var Module=');
    expect(stubIndex).toBeGreaterThan(-1);
    expect(glueIndex).toBeGreaterThan(stubIndex);
    expect(returnIndex).toBeGreaterThan(glueIndex);
  });

  it('refuses glue without a single Module declaration', () => {
    expect(() => renderModuleScript('var x = 1;', 'module')).toThrow(/"var Module" 0 times/);
    expect(() => renderModuleScript(`${GLUE} var Module = {};`, 'module')).toThrow(
      /"var Module" 2 times/,
    );
  });

  it('keeps the pthread entry as a plain script', () => {
    const source = renderPthreadScript(GLUE, 'JSPI pthread entry');

    expect(source).toContain(GLUE);
    expect(source).toContain('WebAssembly.Suspending');
    expect(source).not.toContain('wModuleInit');
  });

  it('keeps subgroups on WebGPU limit retries and re-derives them from the device', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0007-webgpu-adapter-device-retry.patch', import.meta.url),
      'utf8',
    );
    expect(patch).toContain('capped-limits optional-features');
    expect(patch).toContain('ggml_webgpu_apply_granted_device_caps');
    expect(patch).toContain('device.HasFeature(wgpu::FeatureName::Subgroups)');
    expect(patch).toContain('reject-max-limits');
    expect(patch).toContain('correctness probe');
    expect(patch).toContain('Never guess a size');
    expect(patch).not.toContain('capped-limits shader-f16');
    expect(patch).not.toContain('subgroup-64');
    expect(patch).not.toContain('min_sg = 32');
    expect(patch).not.toContain('max_sg = 64');
  });

  it('turns vec flash-attn off for a subgroup wider than 32 and checks an f16 matmul', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0009-webgpu-wave64-flash-attn.patch', import.meta.url),
      'utf8',
    );
    expect(patch).toContain('caps.flash_attn_vec');
    expect(patch).toContain('subgroup_size > 32u');
    expect(patch).toContain('ggml_webgpu_probe_f16_matmul_wgsl');
    expect(patch).toContain('GGML_WEBGPU_PROBE_F16_MATMUL = 10');
    expect(patch).toContain('subgroupShuffleDown');
    expect(patch).toContain('tile attention needs');
    expect(patch).toContain('not a claim that a Radeon was retested');
    expect(patch).toContain('+    caps.subgroup_size            = 0;\n+}');
  });

  it('accepts the applied 0009 brace shape and rejects a stray extra closer', () => {
    const valid = `
void ggml_webgpu_disable_subgroups(webgpu_context ctx) {
    caps.max_subgroup_size        = 0;
    caps.flash_attn_vec           = false;
    caps.subgroup_size            = 0;
}

static const char * ggml_webgpu_probe_f16_sum_wgsl() {
    return "";
}

static const char * ggml_webgpu_probe_shuffle_down_wgsl() {
    return "";
}

bool ggml_webgpu_correctness_probe(webgpu_context ctx) {
    return true;
}
`;
    expect(() => assertWave64ProbePlacement(valid)).not.toThrow();

    const extraCloser = valid.replace(
      'caps.subgroup_size            = 0;\n}',
      'caps.subgroup_size            = 0;\n}\n}',
    );
    expect(() => assertWave64ProbePlacement(extraCloser)).toThrow(/extra closing brace/);
  });

  it('limits the integer mat-vec workgroup change to NVIDIA Q4_K and Q6_K with subgroups', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0010-webgpu-mat-vec-workgroup.patch', import.meta.url),
      'utf8',
    );
    expect(patch).toContain(
      'if (key.use_mmvq && context.supports_subgroups && context.vendor == "nvidia" &&',
    );
    expect(patch).toContain('key.src0_type == GGML_TYPE_Q4_K || key.src0_type == GGML_TYPE_Q6_K');
    expect(patch).toContain('std::min<uint32_t>(key.wg_size, (threads + sg - 1) / sg * sg)');
    expect(patch).toContain('wg_size == other.wg_size');
    expect(patch).toContain('ggml_webgpu_hash_combine(seed, key.wg_size);');
    expect(patch).toContain('variant += "_wg" + std::to_string(wg_size);');
    expect(patch).not.toContain('mul_mat_vec.wgsl');
  });

  it('keeps the Apple short-row workgroup on the 32-wide floating-input k-quant path', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0028-apple-mat-vec-workgroup.patch', import.meta.url),
      'utf8',
    );
    expect(patch).toContain(
      '!key.use_mmvq && context.vendor == "apple" && context.supports_subgroups',
    );
    expect(patch).toContain('context.min_subgroup_size == 32 && context.max_subgroup_size == 32');
    expect(patch).toContain('key.src0_type == GGML_TYPE_Q4_K || key.src0_type == GGML_TYPE_Q6_K');
    expect(patch).toContain('if (k == 1536 || k == 2048)');
    expect(patch).toContain('key.wg_size = static_cast<uint32_t>(k / 16);');
    expect(patch.indexOf('key.wg_size = static_cast')).toBeLessThan(
      patch.indexOf('mul_mat_vec_pipelines.find(key)'),
    );
    expect(patch).not.toContain('wgsl-shaders/');
  });

  it('scans for the largest logit only when the sampler chain can return nothing else', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0011-greedy-sample-scan.patch', import.meta.url),
      'utf8',
    );
    expect(patch).toContain('if (common_sampler_takes_max(gsmpl, ctx)) {');
    expect(patch).toContain(
      'gsmpl->grmr || gsmpl->rbudget || params.backend_sampling || params.mirostat != 0 || params.n_probs != 0',
    );
    expect(patch).toContain('!params.logit_bias.empty()');
    expect(patch).toContain('if (n_suppress > 0) {');
    expect(patch).toContain(
      'last == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f',
    );
    expect(patch).toContain('if (params.temp > 0.0f || params.dynatemp_range != 0.0f) {');
    expect(patch).toContain(
      '(params.penalty_repeat != 1.0f || params.penalty_freq != 0.0f || params.penalty_present != 0.0f)) {',
    );
    expect(patch).toContain('if (params.dry_multiplier != 0.0f) {');
    expect(patch).toContain('if (params.typ_p < 1.0f) {');
    expect(patch).toContain('if (params.xtc_probability > 0.0f) {');
    expect(patch).toContain('+            default:\n+                return false;');
    expect(patch).toContain('if (logits[token_id] > max_logit) {');
  });

  it('reads back the chosen tokens only when every sampling slot takes the largest logit', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0012-backend-argmax.patch', import.meta.url),
      'utf8',
    );
    // the server asks for it per decode, and not at all with a draft model
    expect(patch).toContain('llama_set_argmax_only(ctx_tgt, slots_take_max());');
    expect(patch).toContain('+        if (spec) {\n+            return false;');
    expect(patch).toContain(
      '!slot.task || !slot.task->need_sampling() || !slot.smpl ||\n+                !common_sampler_takes_max(slot.smpl.get(), ctx_tgt)',
    );
    // the graph gets the node only for an output layer that is not on the CPU
    expect(patch).toContain(
      'ggml_backend_dev_type(model.dev_output()) != GGML_BACKEND_DEVICE_TYPE_CPU',
    );
    expect(patch).toContain('res->t_argmax = ggml_argmax(res->get_ctx(), res->get_logits());');
    // a graph built for the other setting is not reused
    expect(patch).toContain(
      '+    argmax_only = value;\n+    // the graph gains or loses the argmax node, so the previous one cannot be reused\n+    gf_res_prev_active = nullptr;',
    );
    // the read replaces the logits only while the setting is on
    expect(patch).toContain(
      '+        if (argmax_only && res->t_argmax != nullptr && n_outputs > 0) {',
    );
    expect(patch).toContain(
      '+        } else if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {',
    );
    // a decode or an encode must not leave the answer of the one before it readable
    expect(patch).toContain(
      '+void llama_context::argmax_forget() {\n+    if (argmax_valid) {\n+        // a read into argmax_out that is still in flight lands before the buffer is used again\n+        synchronize();\n+        argmax_valid = false;',
    );
    expect(patch).toContain(
      ' int llama_context::encode(const llama_batch_ext & batch_inp) {\n+    argmax_forget();',
    );
    expect(patch).toContain('         return encode(batch_inp);\n     }\n \n+    argmax_forget();');
    expect(patch).toContain('+    if (!argmax_valid) {\n+        return LLAMA_TOKEN_NULL;');
    // a row without logits is refused, not served from an earlier decode
    expect(patch).toContain(
      'if (argmax_valid && (size_t) j < argmax_out.size() && argmax_out[j] != LLAMA_TOKEN_NULL) {',
    );
    expect(patch).toContain('std::swap(argmax_out[i0], argmax_out[i1]);');
    expect(patch).toContain(
      '+        const llama_token found = llama_get_argmax_ith(ctx, idx);\n+        if (found != LLAMA_TOKEN_NULL) {',
    );
    // the shader keeps the lowest index of equal values and never reports -1
    expect(patch).toContain('+            if (val > local_pair.value) {');
    expect(patch).toContain('+        if (src[row_idx + col] > local_pair.value) {');
    expect(patch).toContain(
      'b.value == a.value && b.index >= 0 && (a.index < 0 || b.index < a.index)',
    );
    expect(patch).toContain('dst[params.offset_dst + wid.x] = max(shared_max[0].index, 0);');
  });

  it('returns a waiting result without running the server loop', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0013-get-result-pending-first.patch', import.meta.url),
      'utf8',
    );
    expect(patch).toContain(
      '+    auto next = get_next_result(rd);\n+    if (!next.first && rd.has_next())\n+    {\n+      run_loop();\n+      next = get_next_result(rd);\n+    }',
    );
    expect(patch).toContain(
      '-    run_loop();\n-    auto [result, is_error] = get_next_result(rd);',
    );
  });

  it('skips a KV tile only when every row of the workgroup has masked it with -inf', () => {
    const patch = readFileSync(
      new URL(
        '../scripts/wllama/patches/0014-webgpu-flash-attn-skip-masked-tiles.patch',
        import.meta.url,
      ),
      'utf8',
    );
    // only -inf counts as masked, a finite mask value can still reach the sums
    expect(patch).toContain('if (bitcast<u32>(f32(mask[mask_idx])) != 0xff800000u) {');
    // one flag per query row, written by one lane and read by all after a barrier
    expect(patch).toContain('+var<workgroup> row_live: array<u32, Q_TILE>;');
    expect(patch).toContain(
      '+        if (sg_inv_id == 0u && subgroup_id < Q_TILE) {\n+            row_live[subgroup_id] = select(0u, 1u, live_row);\n+        }\n+\n+        workgroupBarrier();',
    );
    // staging is skipped for the whole tile, the sums for a row
    expect(patch).toContain(
      '+        if (live_tile) {\n+            load_k_tile_block(local_id.x, kv_count, kv_tile, k_head_offset);',
    );
    expect(patch).toContain(
      '+        if (live_tile) {\n+            load_v_tile_block(local_id.x, kv_count, kv_tile, v_head_offset);',
    );
    expect(patch).toContain(
      '-            if (row_active && kv_local < kv_count) {\n+            if (live_row && kv_local < kv_count) {',
    );
    // without a mask nothing is skipped
    expect(patch).toContain('+        let live_row = row_active;\n+        let live_tile = true;');
    // the barriers and the subgroup reductions stay outside the new conditions
    expect(patch).not.toMatch(/^[+-].*(subgroupAdd|tile_max|tile_sum)/m);
    expect(patch.match(/^\+\s+workgroupBarrier\(\);$/gm)).toHaveLength(1);
  });

  it('keeps the v1.3.0-safe kernels on AMD/ATI adapters only', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0015-webgpu-wave64-vendor-gate.patch', import.meta.url),
      'utf8',
    );
    // the gate reads the adapter vendor and architecture through ggml_webgpu_adapter_is_amd()
    expect(patch).toContain('ggml_webgpu_adapter_is_amd(ctx->webgpu_global_ctx->vendor');
    expect(patch).toContain('caps.flash_attn_vec        = false;');
    expect(patch).toContain('caps.wide_subgroup_shuffle = false;');
    // it runs in the device probe, before any vec dispatch decision, and the log keeps vec=
    expect(patch).toContain('vec flash-attn off (wave64), tile shader only');
    expect(patch).toContain('ok vendor=%s subgroups=%s subgroup_size=%u');
    expect(patch).toContain('wide_shuffle=%s vec=%s');
    // the 0009 width gate stays, so every non-AMD vendor keeps vec when its probe allows it
    expect(patch).not.toContain('-        if (subgroup_size > 32u');
    // the gate is AMD-only: no other vendor is named in a condition
    expect(patch).not.toContain('!= "nvidia"');
    expect(patch).not.toContain('== "nvidia"');
    // no probe kernel and no shader edit: everyone outside AMD pays one string compare
    const addedLines = patch.split('\n').filter((line) => line.startsWith('+'));
    expect(addedLines.some((line) => line.includes('static const char * ggml_webgpu_probe'))).toBe(
      false,
    );
    expect(patch).not.toContain('.wgsl');
    // the 0012 argmax node is off AMD only; AMD keeps the logits readback
    expect(patch).toContain(
      'GGML_BACKEND_API bool ggml_backend_webgpu_dev_is_amd(ggml_backend_dev_t dev);',
    );
    expect(patch).toContain('bool ggml_backend_webgpu_dev_is_amd(ggml_backend_dev_t dev) {');
    expect(patch).toContain('!ggml_backend_webgpu_dev_is_amd(model.dev_output())');
  });

  it('keeps the masked-tile skip off AMD only', () => {
    const patch = readFileSync(
      new URL(
        '../scripts/wllama/patches/0016-webgpu-masked-tile-skip-vendor-gate.patch',
        import.meta.url,
      ),
      'utf8',
    );
    // the skip needs its own define, and the pipeline adds it for every adapter except AMD
    expect(patch).toContain('#if defined(MASK) && defined(SKIP_MASKED_TILES)');
    expect(patch).toContain('!ggml_webgpu_adapter_is_amd(context.vendor, context.architecture)');
    expect(patch).toContain('defines.push_back("SKIP_MASKED_TILES");');
    expect(patch).toContain('variant += "_skipmt";');
    // without the define the shader compiles the pre-skip flow: every tile staged and scored,
    // and a row bounded only by its own row_active, the decode of the shipped 1.3.0 build
    expect(patch).toContain('the decode of the shipped 1.3.0 build');
    // the 0014 mask scoring stays: the gate removes the skip only, never the mask read
    expect(patch).not.toMatch(/^[+-].*(local_scores[slot] = FLOAT_MIN)/m);
    // the gate sits in the tile branch, so the vec and subgroup-matrix paths are untouched
    expect(patch).toContain('defines.push_back("MAX_SUBGROUP_SIZE="');
    expect(patch).not.toContain('wgsl_flash_attn_vec');
    expect(patch).not.toContain('use_sg_matrix');
  });

  it('builds the PLaMo tokenizer tables from one map and leaves encode alone', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0017-plamo-tokenizer-table-build.patch', import.meta.url),
      'utf8',
    );
    // one map replaces the three, and a string that is only a byte token still gets no rows
    expect(patch).toContain('+        std::unordered_map<std::string, piece_info> pieces;');
    expect(patch).toContain(
      'return (it != pieces.end() && it->second.is_suffix) ? &it->second : nullptr;',
    );
    // a later token with the same text still wins, and a suffix does not take a token's score
    expect(patch).toContain('+            token.score     = entry.score;');
    expect(patch).toContain('+                pieces[piece].is_suffix = true;');
    // the order of the reversed strings: read from the end, bytes as unsigned
    expect(patch).toContain(
      'a->first.rbegin(), a->first.rend(), b->first.rbegin(), b->first.rend(),',
    );
    expect(patch).toContain('static_cast<unsigned char>(x) < static_cast<unsigned char>(y)');
    // the empty suffix joins the list after the suffixes of the tokens, so a token without
    // text lists it twice, as the old code did
    expect(patch).toContain(
      '+        suffix_entry & empty = *pieces.try_emplace(std::string()).first;\n+        empty.second.is_suffix = true;\n+        suffixes.push_back(&empty);',
    );
    // a row points at the first row of its piece, which is known only after the last suffix
    expect(patch).toContain('+        table_.resize(rows.size());');
    expect(patch).toContain('+                row[TABLE_PIECE_ID] = found->suffix_id;');
    // the score is rounded by the line that was there
    expect(patch).toContain(
      '\n                     static_cast<int32_t>(std::round(score * 1e4)) : INVALID_SCORE;',
    );
    // the rows have a fixed size, and nothing that reads them is touched
    expect(patch).toContain(
      '-    std::vector<std::vector<int32_t>> table_;\n+    std::vector<std::array<int32_t, 4>> table_;',
    );
    expect(patch).not.toMatch(/^[+-].*encode/m);
    expect(patch.match(/^diff --git /gm)).toHaveLength(1);
  });

  it('writes a result with a broken UTF-8 token instead of failing the action', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0018-result-json-invalid-utf8.patch', import.meta.url),
      'utf8',
    );
    // the strict dump() throws on a token that is one byte of a character
    expect(patch).toContain('-    res.data_json.value = result ? data_json.dump() : "";');
    expect(patch).toContain(
      '+    res.data_json.value = result ? safe_json_to_str(data_json) : "";',
    );
    // nothing else of the result changes
    expect(patch.match(/^-[^-]/gm)).toHaveLength(1);
    expect(patch.match(/^diff --git /gm)).toHaveLength(1);
  });

  it('shares evaluated prompt prefixes across slots without copying KV data', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0019-webgpu-shared-prefix-kv.patch', import.meta.url),
      'utf8',
    );
    // unified KV is required for seq_cp to share cells by metadata instead of copying their data
    expect(patch).toContain('n_past == 0 && params_base.kv_unified && slots.size() > 1');
    expect(patch).toContain('slot.task->n_tokens_shared == 0');
    expect(patch).toContain('!input_tokens.has_mtmd && n_decision_first < 0');
    expect(patch).toContain('slot.alora_invocation_start <= 0');
    expect(patch).toContain('llama_memory_can_shift(llama_get_memory(ctx_tgt))');
    // only active completion slots with evaluated, contiguous positions from zero are donors
    expect(patch).toContain('other.prompt.tokens.pos_next() != other.prompt.n_tokens()');
    expect(patch).toContain(
      'other.task == nullptr || other.task->type != SERVER_TASK_TYPE_COMPLETION',
    );
    expect(patch).toContain(
      'other.state != SLOT_STATE_GENERATING && other.state != SLOT_STATE_PROCESSING_PROMPT',
    );
    expect(patch).toContain('other.state != SLOT_STATE_DONE_PROMPT');
    expect(patch).toContain('p_min != 0 || p_max < 0');
    // leave one token unevaluated so the slot still gets its prompt logits
    expect(patch).toContain('(int32_t) slot.task->n_tokens() - 1');
    expect(patch).toContain('common >= 4 && common > best_common');
    expect(patch).toContain('slot.mem.seq_rm(slot.id, -1, -1);');
    expect(patch).toContain('slot.mem.seq_cp(best_other->id, slot.id, 0, best_common);');
    expect(patch).toContain('slot.prompt.tokens = best_other->prompt.tokens.clone();');
    expect(patch).toContain('slot.prompt.tokens.keep_first(best_common);');
    expect(patch).toContain('slot.prompt.checkpoints.clear();');
    expect(patch.match(/^diff --git /gm)).toHaveLength(1);

    const build = readFileSync(new URL('../scripts/wllama/build.ts', import.meta.url), 'utf8');
    expect(build).toContain('slot.mem.seq_cp(best_other->id, slot.id, 0, best_common);');
  });

  it('rejects broken conditionals before embedding WGSL templates in the runtime', () => {
    const check = (source: string) => assertShaderConditionals('test.tmpl', source);
    const inner = '#ifdef A\n#ifndef B\n#elif C\n#else\n#endif\n';
    expect(() => check(inner + '#endif // A')).not.toThrow();
    expect(() => check(inner)).toThrow('test.tmpl: missing #endif');
    expect(() => check('#endif')).toThrow('unexpected #endif');
    expect(() => check('#if A\n#else\n#else\n#endif')).toThrow('unexpected #else');
    expect(() => check('#if A\n#else\n#elif B\n#endif')).toThrow('unexpected #elif');
  });

  it('excludes only opted-in four-slot GPU startup requests from native slot recency', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0051-ignore-startup-recency.patch', import.meta.url),
      'utf8',
    );
    expect(patch).toContain('bool sakutto_startup = false;');
    expect(patch).toContain(
      'task.sakutto_startup = !is_chat && params.n_parallel == 4 && params.n_gpu_layers > 0 &&\n+          !task.params.cache_prompt && body.value("sakutto_startup", false);',
    );
    // Even a startup request must release its slot.
    expect(patch).toMatch(
      /\+ +if \(!task->sakutto_startup\) \{\n\+ +t_last_used = ggml_time_us\(\);\n\+ +\}\s+state = SLOT_STATE_IDLE;/,
    );
  });

  describe('NVIDIA Turing wave32', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0052-webgpu-turing.patch', import.meta.url),
      'utf8',
    )
      .split('\n')
      .filter((line) => !line.startsWith('-'))
      .join('\n');

    it('keeps the direct V reduction on masked f16 Turing wave32 heads', () => {
      expect(patch).toContain(
        'vendor == "nvidia" && architecture == "turing" && caps.supports_subgroups',
      );
      expect(patch).toContain('caps.min_subgroup_size == 32 && caps.max_subgroup_size == 32');
      expect(patch).toContain('ggml_webgpu_is_turing_wave32(context) && kv_tile == 32');
      expect(patch).toContain('wg_size = std::min(wg_size, kv_tile)');
      expect(patch).toContain('ggml_webgpu_is_turing_wave32(context) && key.common.has_mask');
      expect(patch).toContain('key.common.v_direct && key.common.v_type == GGML_TYPE_F16');
      expect(patch).toContain('!kv_overlap && d_split == 4');
      expect(patch).toContain(
        'decisions.kv_tile == 32 && key.common.head_dim_v == decisions.wg_size * 4',
      );
      expect(patch).toContain('if (kv_tile + idx < params.seq_len_kv)');
      expect(patch).toContain('((accum[0] + accum[4]) + (accum[2] + accum[6]))');
      expect(patch).toContain('((accum[1] + accum[5]) + (accum[3] + accum[7]))');
      const build = readFileSync(new URL('../scripts/wllama/build.ts', import.meta.url), 'utf8');
      expect(build).toContain('ggml_webgpu_is_turing_wave32(context)');
      expect(build).toContain('#ifdef TURING_PV');
      expect(patch).toContain('key.common.v_type == GGML_TYPE_F16 && !kv_overlap');
      expect(patch).toContain('key.common.head_dim_v == context.max_subgroup_size * 4');
      expect(patch).toContain('let v4 = V[v_idx >> 2u];');
      expect(build).toContain('#ifdef TURING_TILE_V');
    });

    it('limits the Turing reduction to complete wave32 subgroups and checks the tail', () => {
      expect(
        patch.match(/^\+ +shader_lib_ctx\.architecture += ctx->global_ctx->architecture;$/gm),
      ).toHaveLength(2);
      expect(patch).toContain('key.use_mmvq && ggml_webgpu_is_turing_wave32(context)');
      expect(patch).toContain('key.src0_type == GGML_TYPE_Q4_K || key.src0_type == GGML_TYPE_Q6_K');
      expect(patch).toContain('key.wg_size > 32 && key.wg_size <= 256 && key.wg_size % 32 == 0');
      expect(patch).toContain('key.num_cols >= 1 && key.num_cols <= 16');
      expect(patch).toContain(
        'decisions->wg_size        = (key.apple_serial_groups || key.turing_mmvq) ? 32u : wg_size',
      );
      expect(patch).toContain(
        '#if defined(APPLE_SERIAL_GROUPS) || defined(TURING_REDUCE_SCATTER)\n @compute @workgroup_size(32)\n #else\n @compute @workgroup_size(WG_SIZE)',
      );
      expect(patch).toContain('wave < WG_SIZE / 32u');
      expect(patch).toContain('accumulate_vec_q_dot(lane + wave * 32u, row_base');
      expect(patch).toContain('subgroupShuffleXor(select(b, a, high), bit)');
      expect(patch).toContain('i < min(u32(NUM_COLS), 8u); i++');
      expect(patch).toContain('output_idx < NUM_COLS * 4u');
      expect(patch).toContain('(sums[0] + sums[4]) + (sums[2] + sums[6])');
      expect(patch).toContain('(sums[1] + sums[5]) + (sums[3] + sums[7])');
      expect(patch).toContain('if (row_base + row < params.m)');
      expect(patch.match(/^\+#elif defined\(USE_SUBGROUP_REDUCTION\)$/gm)).toHaveLength(2);
      const build = readFileSync(new URL('../scripts/wllama/build.ts', import.meta.url), 'utf8');
      expect(build).toContain('#ifdef TURING_REDUCE_SCATTER');
    });

    it('reads four adjacent words of each Q6_K field with the two-byte alignment helper', () => {
      for (const part of ['ql', 'qh']) {
        for (const offset of [0, 4, 8, 12]) {
          expect(patch).toContain(`load_u32_at_src0(${part}_byte_base + ${String(offset)}u)`);
        }
      }
      expect(patch).toContain('let ql = (lo[i] >> ql_shift) & 0x0F0F0F0Fu;');
      expect(patch).toContain('let qh = (hi[i] >> qh_shift) & 0x03030303u;');
    });

    it('keeps checked and full-row MMVQ pipelines separate in the cache', () => {
      expect(patch).toContain(
        'WEBGPU_MUL_MAT_VEC_K_Q_OUTPUTS_PER_WG == 4 && context.dst->ne[0] % 4 == 0',
      );
      expect(patch).toContain('turing_mmvq == other.turing_mmvq');
      expect(patch).toContain('ggml_webgpu_hash_combine(seed, key.turing_mmvq)');
      expect(patch).toMatch(
        /key\.turing_mmvq = key\.use_mmvq[\s\S]*mul_mat_vec_pipelines\.find\(key\)/,
      );
      expect(patch).toContain('if (output_row < params.m)');
    });

    it('batches eligible two-dimensional MMVQ inputs and keeps one tail', () => {
      expect(patch).toContain(
        'ggml_webgpu_is_turing_wave32(global.vendor, global.architecture, global.capabilities)',
      );
      expect(patch).toContain('src0->ne[0] > 32 * 16 && dst->ne[0] % 4 == 0');
      expect(patch).toContain('std::min<uint32_t>(16, (uint32_t) dst->ne[1]) : 4');
      expect(patch).toContain('columns, batches, 0, dispatches');
      expect(patch).toContain('rest, 1, batches * columns, dispatches');
      expect(patch).toContain('get_mul_mat_vec_pipeline(shader_lib_ctx, false, true)');
      expect(patch).toContain(
        'get_mul_mat_vec_pipeline(shader_lib_ctx, src_overlap, use_mmvq, src1_aligned)',
      );
      expect(patch).toContain('defined(TURING_REDUCE_SCATTER) && defined(MUL_ACC_Q6_K)');
      expect(patch).toContain('(byte_offset & 2u) != 0u');
    });

    it('keeps Apple vector alignment independent of MMVQ eligibility on the original tensors', () => {
      expect(patch).toContain('bool src_overlap, bool use_mmvq, bool src1_aligned = false');
      expect(patch).toContain('key.use_mmvq    = use_mmvq;');
      expect(patch).toContain(
        'src1_aligned = !use_mmvq && !src_overlap && ggml_webgpu_tensor_misalignment(ctx, src1) % 16 == 0',
      );
      for (const field of ['apple_serial_groups', 'apple_vec4']) {
        expect(patch).toContain(field + ' == other.' + field);
        expect(patch).toContain('ggml_webgpu_hash_combine(seed, key.' + field + ')');
      }
    });

    it('keeps the Apple and Turing RMS variants separate in the same pipeline cache', () => {
      expect(patch).toContain(
        'get_rms_norm_mul_pipeline(shader_lib_ctx, src_overlap, turing_wave32, apple_wg_size)',
      );
      expect(patch).toContain('bool src_overlap, bool turing_wave32, uint32_t apple_wg_size');
      expect(patch).toContain('apple_wg_size == other.apple_wg_size &&');
      expect(patch).toContain('ggml_webgpu_hash_combine(seed, key.apple_wg_size)');
      expect(patch).toContain('key.apple_wg_size != 0 ? key.apple_wg_size :');
      expect(patch).toContain('} else if (key.turing_head) {');
    });

    it('reduces a disjoint four-way RMS head with the same half-stride tree', () => {
      expect(patch).toContain(
        'turing_wave32 && context.max_wg_size == 1024 && context.dst->ne[0] == 4 * 32',
      );
      expect(patch).toContain('!key.inplace && !key.overlap && !key.src_overlap');
      expect(patch).toContain('turing_head == other.turing_head');
      expect(patch).toContain('ggml_webgpu_hash_combine(seed, key.turing_head)');
      expect(patch).toContain('key.turing_head ? 32u : context.max_wg_size');
      expect(patch).toContain('var sum = (x0 + x2) + (x1 + x3);');
      expect(patch).toContain('sum = subgroupShuffle(sum, 0u);');
      expect(patch).toContain('for (var col = lane; col < 128u; col += WG_SIZE)');
      const offsets = [...patch.matchAll(/sum \+= subgroupShuffleXor\(sum, +([0-9]+)u\);/g)];
      expect(offsets.map((match) => Number(match[1]))).toEqual([16, 8, 4, 2, 1]);
    });

    it('uses a shared pipeline without accessing a column beyond the end of a batch', () => {
      expect(patch).toMatch(
        /if \(key\.turing_mmvq && key\.num_cols >= 3\) \{\s*\+\s*key\.num_cols = key\.num_cols > 8 \? 16 : 8;/,
      );
      expect(patch).toContain('#if defined(TURING_REDUCE_SCATTER) && NUM_COLS >= 8');
      expect(patch).toContain('let input_col = select(0u, col, col < params.n);');
      expect(patch).toContain('src1q_idx_base + input_col * (params.k / Q8_BLOCK_SIZE)');
      expect(patch).toContain('output_idx < params.n * 4u');
      expect(patch).toContain('upper[wave] = reduce_columns(acc, lane, 8u);');
      expect(patch).toContain('if (col + 8u < params.n)');
      expect(patch).toContain(
        'dst[dst_idx_base + (col + 8u) * params.m + row] = hi_even + hi_odd;',
      );
      expect(patch).toContain('dst[dst_idx_base + col * params.m + row] = even + odd;');
    });

    it('writes each output exactly once for all sixteen MMVQ batch widths', () => {
      const lanes = [...patch.matchAll(/const LANES_PER_OUTPUT: u32 = (\d+)u;/g)].map((m) =>
        Number(m[1]),
      );
      expect(lanes).toEqual([1, 2, 4, 8]);
      expect(patch).toContain('let output_idx = lane / LANES_PER_OUTPUT;');
      expect(patch).toContain('lane % LANES_PER_OUTPUT == 0u && output_idx < params.n * 4u');
      expect(patch).toContain('let col = output_idx / 4u;');
      expect(patch).toContain('let row = output_idx % 4u;');
      for (let n = 1; n <= 16; n++) {
        const cols = n <= 2 ? n : n <= 8 ? 8 : 16;
        const stride = lanes[cols >= 8 ? 0 : cols === 2 ? 2 : 3]!;
        const writes: number[] = [];
        for (let lane = 0; lane < 32; lane += stride) {
          const index = lane / stride;
          if (index >= n * 4) continue;
          writes.push(index);
          if (cols === 16 && index + 8 * 4 < n * 4) writes.push(index + 8 * 4);
        }
        expect(writes.sort((a, b) => a - b)).toEqual(Array.from({ length: 4 * n }, (_, i) => i));
      }
    });

    it('loads four rows before the input columns and leaves the Q8_1 layout intact', () => {
      expect(patch).toContain('qa[row] = repack_a(block_byte_base, tid);');
      expect(patch).toContain('da[row] = get_dm(block_byte_base);');
      expect(patch).toContain('sa[row] = get_scale_min(block_byte_base, tid);');
      expect(patch.indexOf('let b_repacked = repack_b_qs(src1q_idx, tid);')).toBeGreaterThan(
        patch.indexOf('qa[row] = repack_a(block_byte_base, tid);'),
      );
      expect(patch).toContain('defined(TURING_REDUCE_SCATTER) && defined(MUL_ACC_Q4_K)');
      expect(patch).toContain('return unpack2x16float(src1q[q8_block_idx].ds);');
      expect(patch).toContain('qs: array<u32, 8>');
    });

    describe('three and four MMVQ columns', () => {
      const short = readFileSync(
        new URL(
          '../scripts/wllama/patches/0070-webgpu-turing-short-columns.patch',
          import.meta.url,
        ),
        'utf8',
      )
        .split('\n')
        .filter((line) => line.startsWith('+') || line.startsWith(' '))
        .map((line) => line.slice(1))
        .join('\n');

      it('keeps exact Turing widths before lookup and guards the input and output', () => {
        expect(short).toContain('if (key.turing_mmvq && key.num_cols >= 5) {');
        expect(short).toContain('key.num_cols = key.num_cols > 8 ? 16 : 8;');
        expect(short).toMatch(
          /if \(key\.turing_mmvq\) \{\s*defines\.push_back\("TURING_REDUCE_SCATTER"\);[\s\S]*?if \(key\.num_cols == 3 \|\| key\.num_cols == 4\) \{\s*defines\.push_back\("TURING_SHORT_COLUMNS"\);/,
        );
        expect(short).toContain('#if defined(TURING_REDUCE_SCATTER) && NUM_COLS >= 3');
        expect(short).toContain('#if !defined(TURING_REDUCE_SCATTER) || NUM_COLS < 3');
        expect(short).toContain(
          '#if NUM_COLS >= 3\n    if (lane % LANES_PER_OUTPUT == 0u && output_idx < params.n * 4u)',
        );
        const build = readFileSync(new URL('../scripts/wllama/build.ts', import.meta.url), 'utf8');
        expect(build).toContain('defines.push_back("TURING_SHORT_COLUMNS");');
        expect(build).toContain('#ifdef TURING_SHORT_COLUMNS');
      });

      it.each([3, 4])('preserves each exchange and pads column four for width %i', (width) => {
        const body = short.replace(
          /#if NUM_COLS == 3\n([\s\S]*?)#else\n([\s\S]*?)#endif/,
          width === 3 ? '$1' : '$2',
        );
        expect(body).toContain('const LANES_PER_OUTPUT: u32 = 2u;');
        if (width === 3) expect(body).not.toContain('acc[3]');
        // An exchange halves the set of possible outputs. The remaining two
        // lanes hold the same output and only the even lane writes it.
        let values = Array.from({ length: 16 }, (_, i) =>
          i < 4 * width ? `acc[${Math.floor(i / 4)}][${i % 4}]` : '0.0f',
        );
        for (const bit of [16, 8, 4, 2]) {
          const high = `(lane & ${bit}u) != 0u`;
          const half = values.length / 2;
          values = values.slice(0, half).map((a, i) => {
            const b = values[i + half];
            const name = `v0_${bit}_${i}`;
            expect(body).toContain(
              `let ${name} = select(${a}, ${b}, ${high}) + subgroupShuffleXor(select(${b}, ${a}, ${high}), ${bit}u);`,
            );
            return name;
          });
        }
        expect(body).toContain('let v0_1_0 = v0_2_0 + subgroupShuffleXor(v0_2_0, 1u);');
        expect(body).toContain('sums[wave] = v0_1_0;');
      });
    });

    it('preserves score positions and probability order on masked F16 attention', () => {
      expect(patch).toContain('key.common.k_direct && key.common.k_type == GGML_TYPE_F16');
      expect(patch).toContain('key.common.v_direct && key.common.v_type == GGML_TYPE_F16');
      expect(patch).toContain('decisions.kv_tile == 32');
      expect(patch).toContain('has_bias || bitcast<u32>(mask_value) != 0xff800000u');
      expect(patch).toContain(
        'let live_idx = countOneBits(valid_bits & ((1u << sg_inv_id) - 1u));',
      );
      expect(patch).toContain('let kv_idx = k_lane[pos];');
      expect(patch).toContain('let kv_valid = pos < live_count;');
      expect(patch).toContain('accum[idx % 8u] += inter_shmem[idx]');
      expect(patch).toContain('decisions.kv_tile <= 2 * context.max_subgroup_size');
      expect(patch).toContain('decisions.wg_size == decisions.q_tile * context.max_subgroup_size');
      expect(patch).toContain('k_live[kv_local / 32u] & (1u << (kv_local % 32u))');
      expect(patch).toContain('if (f16(p) != 0.0h)');
      expect(patch).toContain('let kv_local = half_idx * 32u + countTrailingZeros(bits);');
      expect(patch).toContain('local_sum += p;');
    });

    it('keeps the split width in the attention pipeline key for the striped reduction', () => {
      expect(patch).toContain('key.head_dim_v == 4 * 32 && key.wg_size == 32 * 32');
      expect(patch).toContain('striped ? 4 * 32 : key.wg_size');
      expect(patch).toContain('let weight = subgroupShuffle(ms, i);');
      expect(patch).toContain('let i = batch + j * 4u;');
      expect(patch).toContain('let dst_base = subgroup_id * 8u + col;');
      expect(patch).toContain('total += subgroupShuffleXor(total, 16u);');
      expect(patch).toContain('total += subgroupShuffleXor(total, 8u);');
      expect(patch).toContain('dst[(row_base >> 2u) + dst_base] = total * inv_s;');
    });
  });

  it('orders quantized mat-vec batches by output row without changing their work', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0024-webgpu-mmvq-batch-order.patch', import.meta.url),
      'utf8',
    );
    expect(patch).toContain('let total_output_groups = output_groups * total_batches;');
    expect(patch).toContain('if (wg_linear >= total_output_groups) {');
    expect(patch).toContain('#ifdef MMVQ');
    expect(patch).toContain('let batch_idx = wg_linear % total_batches;');
    expect(patch).toContain('let output_group = wg_linear / total_batches;');
    expect(patch).toContain('let row_base = output_group * OUTPUTS_PER_WG;');
    expect(patch).not.toContain('columns_per_batch');
    expect(patch.match(/^diff --git /gm)).toHaveLength(1);

    const build = readFileSync(new URL('../scripts/wllama/build.ts', import.meta.url), 'utf8');
    expect(build).toContain('let batch_idx = wg_linear % total_batches;');
  });

  it('shares CPU matrix rows between threads as each one becomes free', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0025-wasm-gemm-work-sharing.patch', import.meta.url),
      'utf8',
    );
    expect(patch).toContain('ggml_threadpool_chunk_set(params->threadpool, params->nth);');
    expect(patch).toContain('chunk = ggml_threadpool_chunk_add(params->threadpool, 1)');
    // the counter is shared, so no thread may enter or leave while another still draws from it
    expect(patch.match(/^\+ {4}ggml_barrier\(params->threadpool\);$/gm)).toHaveLength(2);
    expect(patch.match(/^diff --git /gm)).toHaveLength(1);
  });

  it('converts f16 values four at a time without per-element tables', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0026-wasm-simd-f16-conversion.patch', import.meta.url),
      'utf8',
    );
    const added = patch.split('\n').filter((line) => line.startsWith('+'));
    expect(added.join('\n')).toContain('wasm_u32x4_load16x4(p)');
    expect(added.join('\n')).toContain('wasm_v128_store64_lane(p,');
    expect(added.some((line) => /GGML_CPU_FP(16_TO_FP32|32_TO_FP16)/.test(line))).toBe(false);
    expect(patch.match(/^diff --git /gm)).toHaveLength(1);
  });

  it('uses the i16 dot kernels on x86 only', () => {
    const patch = readFileSync(
      new URL('../scripts/wllama/patches/0027-wasm-gemm-x86-i16-dot.patch', import.meta.url),
      'utf8',
    );
    expect(patch).toContain('static const bool x86_dot = detect_x86_dot();');
    expect(patch.match(/^\+ +if \(wasm_gemm::x86_dot\) \{$/gm)).toHaveLength(2);
    for (const kernel of ['dot_q4_K_q8_K_nc', 'dot_q6_K_q8_K_nc']) {
      for (const columns of [4, 2, 1]) {
        expect(patch).toContain(`wasm_gemm::${kernel}<${columns}, wasm_gemm::dot_i16>`);
        expect(patch).toContain(`wasm_gemm::${kernel}<${columns}, wasm_gemm::dot_i32>`);
      }
    }
    expect(patch.match(/^diff --git /gm)).toHaveLength(1);
  });
});
