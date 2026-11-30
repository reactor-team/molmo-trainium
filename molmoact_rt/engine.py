"""Model-half engine for MolmoAct2 bimanual-YAM on Trainium.

Two modes, both run the REAL vendored predict_action for all glue (text build,
processor, embedding merge, attention bias, flow-noise, unnormalize):

  mode="reference" : full forward on CPU fp32. IS the behavioral reference; passes the
                     oracle gate by construction. ~3.9 s/call. Default / always runnable.

  mode="neuron"    : the warm Trainium fast path. The three heavy regions are swapped for
                     compiled NeuronCore graphs (eager torch.compile(backend="neuron")):
                       * vision  image_vit + image_projector        (bf16, on-device)
                       * text backbone transformer.forward           (faithful 36-block
                         Qwen3 decoder mirror -> ln_f + per-layer KV; KV kept ON-DEVICE)
                       * action-expert context projection + 10-step  (fused on-device:
                         ContextProj from the on-device KV, constant modulation cached,
                         one compiled Euler step reused 10x)
                     The flow-noise stays CPU-seeded (via CPU placeholders from
                     _extract_kv_states) so matched-noise behaviour is preserved.

                     VERIFIED on a trn3.48xlarge NeuronCore:
                       matched-noise gate max|Δ| = 0.011335 <= 0.02  (behaviorally lossless)
                       warm e2e  p50 ~= 383 ms  p99 ~= 408 ms
                       stages(ms): vision ~93 + backbone ~109 + ctx ~9 + action ~53 + host ~120
                     See docs/benchmarking.md for the port + optimization notes, and tests/test_gate.py
                     for the on-device behavioral gate.
"""
from __future__ import annotations

import copy
import os

import numpy as np

_NORM_TAG = "yam_dual_molmoact2"
_ACTION_SHAPE = (30, 14)


def _dt(name):
    import torch
    return {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[name]


class MolmoAct2Engine:
    def __init__(self, weights_dir: str, mode: str = "reference", num_steps: int = 10,
                 normalize_language: bool = True, neuron_dev: str = "neuron:0",
                 dt: str = "bf16", vis_dt: str = "bf16",
                 norm_tag: str = _NORM_TAG, action_shape: tuple = _ACTION_SHAPE,
                 state_dim: int | None = None, num_cameras: int = 3):
        self.weights_dir = weights_dir
        self.mode = mode
        self.num_steps = int(num_steps)
        self.normalize_language = bool(normalize_language)
        self.neuron_dev = os.environ.get("MOLMO_NEURON_DEV", neuron_dev)
        self.dt_name = os.environ.get("MOLMO_DT", dt)
        self.vis_dt_name = os.environ.get("MOLMO_VIS_DT", vis_dt)
        # Checkpoint contract. Defaults are the validated BimanualYAM gate values; other
        # MolmoAct2 checkpoints (e.g. the LIBERO/Franka one, 8-D state -> (10,7) delta-EEF)
        # reuse the SAME neuron wiring by passing their own norm_tag/shape here.
        self.norm_tag = str(os.environ.get("MOLMO_NORM_TAG", norm_tag))
        self.action_shape = tuple(action_shape)
        self.state_dim = int(state_dim) if state_dim is not None else int(self.action_shape[1])
        self.num_cameras = int(num_cameras)
        self._model = None
        self._proc = None

    # -- helpers for CPU<->device marshalling --
    @staticmethod
    def _to(x, dev, dt):
        import torch
        if torch.is_tensor(x):
            return x.to(dev, dt) if x.is_floating_point() else x.to(dev)
        if isinstance(x, (list, tuple)):
            return type(x)(MolmoAct2Engine._to(e, dev, dt) for e in x)
        return x

    @staticmethod
    def _cpu(x):
        import torch
        if torch.is_tensor(x):
            return x.float().cpu()
        if isinstance(x, (list, tuple)):
            return type(x)(MolmoAct2Engine._cpu(e) for e in x)
        return x

    def load(self) -> None:
        import torch

        from molmoact_hf import MolmoAct2ForConditionalGeneration, MolmoAct2Processor
        self._proc = MolmoAct2Processor.from_pretrained(self.weights_dir, trust_remote_code=False)
        self._model = MolmoAct2ForConditionalGeneration.from_pretrained(
            self.weights_dir, dtype=torch.float32).eval()
        if self.mode == "neuron":
            self._wire_neuron()
        self._warmup()

    def _wire_neuron(self) -> None:
        import torch
        import torch.nn.functional as F
        import torch_neuronx  # noqa: F401  registers eager 'neuron' backend
        from transformers.modeling_outputs import BaseModelOutputWithPast

        from molmoact_hf.modeling_molmoact2 import (
            ActionExpertContext,
            ActionExpertStepModulation,
            apply_rotary_pos_emb,
            repeat_kv,
        )

        DEV, DT, VIS_DT = self.neuron_dev, _dt(self.dt_name), _dt(self.vis_dt_name)
        _to, _cpu = self._to, self._cpu
        model = self._model
        mm = model.model
        n = model.config.num_hidden_layers
        steps = int(self.num_steps)

        # ---- vision: ViT + projector on-device (deepcopy so vb.device/.dtype stay valid) ----
        vb = mm.vision_backbone
        vit_dev = copy.deepcopy(vb.image_vit).to(DEV, VIS_DT).eval()
        proj_dev = copy.deepcopy(vb.image_projector).to(DEV, VIS_DT).eval()
        cvit = torch.compile(vit_dev, backend="neuron", dynamic=False)
        cproj = torch.compile(proj_dev, backend="neuron", dynamic=False)
        def _dev_call(fn):
            return lambda x, *a, **k: _cpu(
                fn(_to(x, DEV, VIS_DT), *[_to(z, DEV, VIS_DT) for z in a], **k)
            )
        vb.image_vit.forward = _dev_call(cvit)
        vb.image_projector.forward = _dev_call(cproj)

        # ---- backbone: faithful 36-block decoder mirror -> ln_f + KV (KV stays on-device) ----
        class BackboneStack(torch.nn.Module):
            def __init__(self, transformer):
                super().__init__()
                self.blocks = transformer.blocks[:n]
                self.ln_f = transformer.ln_f
            def forward(self, h, cos, sin, mask):
                B, S, _ = h.shape
                ks, vs = [], []
                for blk in self.blocks:
                    a = blk.self_attn
                    residual = h
                    hn = blk.attn_norm(h)
                    q, k, v = a.att_proj(hn).split(a.fused_dims, dim=-1)
                    q = q.view(B, S, a.num_heads, a.head_dim)
                    k = k.view(B, S, a.num_key_value_heads, a.head_dim)
                    v = v.view(B, S, a.num_key_value_heads, a.head_dim)
                    q = a.q_norm(q)
                    k = a.k_norm(k)
                    q = q.transpose(1, 2)
                    k = k.transpose(1, 2)
                    v = v.transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, cos, sin)
                    ks.append(k)
                    vs.append(v)
                    kr = repeat_kv(k, a.num_key_value_groups)
                    vr = repeat_kv(v, a.num_key_value_groups)
                    attn = F.scaled_dot_product_attention(
                        q, kr, vr, attn_mask=mask, is_causal=False)
                    attn = attn.transpose(1, 2).reshape(B, S, -1)
                    h = residual + a.attn_out(attn)
                    h = h + blk.mlp(blk.ff_norm(h))
                return self.ln_f(h), torch.stack(ks), torch.stack(vs)

        tr = mm.transformer
        rotary = tr.rotary_emb
        cstack = torch.compile(
            BackboneStack(tr).to(DEV, DT).eval(), backend="neuron", dynamic=False)

        # Bucket A (bit-identical): the backbone RoPE cos/sin are a pure function of the
        # positions (arange(S)) -- independent of pixels, noise and token content -- so build
        # + upload them ONCE per sequence length and reuse the device handles. The NEFF sees
        # byte-identical inputs, so the action output is unchanged.
        _bb_rope = {}
        def transformer_fwd(input_ids=None, attention_mask=None, position_ids=None,
                            past_key_values=None, inputs_embeds=None, use_cache=None,
                            cache_position=None, **kw):
            h = inputs_embeds
            S = h.shape[1]
            rp = _bb_rope.get(S)
            if rp is None:
                if cache_position is None:
                    cache_position = torch.arange(S, device=h.device)
                if position_ids is None:
                    position_ids = cache_position.unsqueeze(0)
                cos, sin = rotary(h, position_ids)
                rp = (_to(cos, DEV, DT), _to(sin, DEV, DT))
                _bb_rope[S] = rp
            cos_d, sin_d = rp
            mask_d = None if attention_mask is None else _to(attention_mask, DEV, DT)
            lnf, kvk, kvv = cstack(_to(h, DEV, DT), cos_d, sin_d, mask_d)
            mm._dev_kv = (kvk, kvv)                        # keep KV on-device
            return BaseModelOutputWithPast(
                last_hidden_state=lnf.float().cpu(), past_key_values=None)
        tr.forward = transformer_fwd

        # ---- action expert: device copy for the compiled step; original stays CPU ----
        ae_dev = copy.deepcopy(mm.action_expert).to(DEV, DT).eval()

        class ActionExpertStep(torch.nn.Module):
            def __init__(self, ae):
                super().__init__()
                self.ae = ae
                self.dt = 1.0 / steps
            def forward(self, traj, kv_k, kv_v, cross_mask, rope_cos, rope_sin, cond, bmod, fmod):
                nl = kv_k.shape[0]
                rope = None if rope_cos is None else (rope_cos, rope_sin)
                ctx = ActionExpertContext(kv_contexts=[(kv_k[i], kv_v[i]) for i in range(nl)],
                    cross_mask=cross_mask, self_mask=None, valid_action=None, rope_cache=rope)
                mod = ActionExpertStepModulation(conditioning=cond,
                    block_modulations=[tuple(bmod[i, j] for j in range(9)) for i in range(nl)],
                    final_modulation=(fmod[0], fmod[1]))
                vel = self.ae.forward_with_context(traj, cond, context=ctx, modulation=mod)
                return traj + self.dt * vel
        cstep = torch.compile(ActionExpertStep(ae_dev), backend="neuron", dynamic=False)

        # ---- fused on-device context projection (replaces CPU _prepare_kv_context) ----
        class ContextProj(torch.nn.Module):
            def __init__(self, ae):
                super().__init__()
                self.ae = ae
            def forward(self, kv_k, kv_v):
                ks, vs = [], []
                for i in range(kv_k.shape[0]):
                    k, v = kv_k[i], kv_v[i]
                    kseq = k.permute(0, 2, 1, 3).reshape(k.shape[0], k.shape[2], -1)
                    vseq = v.permute(0, 2, 1, 3).reshape(v.shape[0], v.shape[2], -1)
                    k_ctx = self.ae._project_kv_tensor(kseq, self.ae.context_k_proj)
                    v_ctx = self.ae._project_kv_tensor(vseq, self.ae.context_v_proj)
                    kn = self.ae.blocks[i].cross_attn.k_norm
                    if kn is not None:
                        k_ctx = kn(k_ctx.transpose(1, 2)).transpose(1, 2)
                    ks.append(k_ctx)
                    vs.append(v_ctx)
                return torch.stack(ks), torch.stack(vs)
        cctx = torch.compile(ContextProj(ae_dev).eval(), backend="neuron", dynamic=False)

        def extract_stub(_pkv):
            # CPU placeholders -> the flow-noise stays CPU-seeded (matched-noise gate).
            ph = torch.zeros(1, 8, 1, 128)
            return [(ph, ph) for _ in range(n)]
        mm._extract_kv_states = extract_stub

        ae_orig = mm.action_expert
        # Bucket A (bit-identical): the action-expert RoPE cache is a pure function of the
        # action horizon (seq_len) -- build+upload once and reuse the device handle. The
        # cross-mask (encoder-length dependent) and the per-call KV context are recomputed.
        _ae_rope = {}
        def prepare_fused(*, encoder_kv_states, encoder_attention_mask=None,
                          action_attention_mask=None, state_embeddings=None,
                          batch_size, seq_len, device, dtype):
            kvk_bb, kvv_bb = mm._dev_kv
            kck, kcv = cctx(kvk_bb, kvv_bb)
            cross = None
            if encoder_attention_mask is not None:
                m = encoder_attention_mask[:, None, None, :].to(dtype=torch.float32)
                cross = _to((1.0 - m) * torch.finfo(torch.float32).min, DEV, DT)
            rope = _ae_rope.get(seq_len, "miss")
            if rope == "miss":
                rope = None
                b0 = ae_orig.blocks[0]
                if len(ae_orig.blocks) > 0 and b0.self_attn.rope is not None:
                    rc = b0.self_attn.rope.build_cache(
                        seq_len=seq_len, device=torch.device("cpu"), dtype=torch.float32)
                    rope = (_to(rc[0], DEV, DT), _to(rc[1], DEV, DT))
                _ae_rope[seq_len] = rope
            return ActionExpertContext(kv_contexts=[(kck[i], kcv[i]) for i in range(n)],
                cross_mask=cross, self_mask=None, valid_action=None, rope_cache=rope)
        ae_orig.prepare_context = prepare_fused

        mcache = {}
        def loop_neuron(inputs, nsteps):
            ctx = inputs.context
            mods = inputs.modulations
            traj = _to(inputs.trajectory, DEV, DT)
            kvk = torch.stack([kv[0] for kv in ctx.kv_contexts])
            kvv = torch.stack([kv[1] for kv in ctx.kv_contexts])
            cm = ctx.cross_mask
            rc = None if ctx.rope_cache is None else ctx.rope_cache[0]
            rs = None if ctx.rope_cache is None else ctx.rope_cache[1]
            mkey = id(mods)
            md = mcache.get(mkey)
            if md is None:
                md = [
                    (_to(m.conditioning, DEV, DT),
                     _to(torch.stack([torch.stack(list(bm)) for bm in m.block_modulations]),
                         DEV, DT),
                     _to(torch.stack(list(m.final_modulation)), DEV, DT))
                    for m in mods
                ]
                mcache.clear()
                mcache[mkey] = md
            for s in range(nsteps):
                cond, bmod, fmod = md[s]
                traj = cstep(traj, kvk, kvv, cm, rc, rs, cond, bmod, fmod)
            return traj.float().cpu()
        mm._run_action_flow_loop = loop_neuron

    def _warmup(self) -> None:
        z = np.zeros((480, 640, 3), dtype=np.uint8)
        s = np.zeros(self.state_dim, dtype=np.float32)
        self.predict([z] * self.num_cameras, s, "warmup", seed=0)

    def predict(self, images, state, task: str, seed: int = 0) -> np.ndarray:
        import torch
        from PIL import Image
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (self.state_dim,) or not np.isfinite(state).all():
            raise ValueError(f"checkpoint requires {self.state_dim} finite state values")
        pil = [Image.fromarray(np.asarray(im, np.uint8)) for im in images]
        gen = torch.Generator(device="cpu").manual_seed(seed) if seed >= 0 else None
        with torch.inference_mode():
            out = self._model.predict_action(
                processor=self._proc, images=pil, task=str(task), state=state,
                norm_tag=self.norm_tag, inference_action_mode="continuous",
                enable_depth_reasoning=False, num_steps=self.num_steps, generator=gen,
                normalize_language=self.normalize_language, enable_cuda_graph=False)
        a = np.asarray(out.actions.detach().float().cpu().numpy(), np.float32)
        return a[0] if a.shape == (1, *self.action_shape) else a


def engine_from_config(weights_dir: str, config: dict) -> MolmoAct2Engine:
    return MolmoAct2Engine(
        weights_dir=weights_dir,
        mode=os.environ.get("MOLMO_ENGINE_MODE", config.get("engine_mode", "reference")),
        num_steps=int(config.get("num_steps", 10)),
        normalize_language=bool(config.get("normalize_language", True)),
    )
