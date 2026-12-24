"""Tests for prec_diag/hf_layernorm.py: the GPT-NeoX and GPT-1 oracle families.

Tiny random checkpoints with non-trivial norm weights and biases. No real
checkpoint is read, and nothing is downloaded.

Run: python3 -I -m unittest discover -s scripts -p 'test_prec_diag_*.py'
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prec_diag import evidence as ev  # noqa: E402
from prec_diag import experiment as ex  # noqa: E402
from prec_diag import families as fam  # noqa: E402
from prec_diag import hf_layernorm as hln  # noqa: E402
from prec_diag import hf_oracle as ho  # noqa: E402
from prec_diag import op_audit as oa  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, OpenAIGPTConfig, OpenAIGPTLMHeadModel  # noqa: E402

LAYERS, HIDDEN, HEADS, VOCAB, CONTEXT = 3, 64, 4, 300, 64
IDS = [(37 * k + 11) % (VOCAB - 10) + 5 for k in range(24)]
BOUNDARY = {"allowlist": {}, "in_closure_prefixes": {}}
FAMILIES = (hln.NEOX, hln.GPT1)
KINDS = {hln.NEOX: {"layernorm", "rotary", "softmax"}, hln.GPT1: {"layernorm", "softmax"}}


def build(family: str) -> torch.nn.Module:
    torch.manual_seed(1)
    if family == hln.NEOX:
        model = GPTNeoXForCausalLM(GPTNeoXConfig(
            vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=96, num_hidden_layers=LAYERS,
            num_attention_heads=HEADS, max_position_embeddings=CONTEXT, tie_word_embeddings=False)).half()
    else:
        model = OpenAIGPTLMHeadModel(OpenAIGPTConfig(vocab_size=VOCAB, n_embd=HIDDEN, n_layer=LAYERS, n_head=HEADS,
                                                    n_positions=CONTEXT))
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.LayerNorm):
                m.weight.normal_(1.0, 0.3)
                m.bias.normal_(0.0, 0.3)
    return model


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.ckpt, cls.runs = {}, {}
        for f in FAMILIES:
            cls.ckpt[f] = cls.tmp / f
            build(f).save_pretrained(cls.ckpt[f], safe_serialization=True)
            cls.runs[f] = {a: cls.arm(f, a, op_audit=oa.SCHEMA if a == "A64" else None) for a in ("A32", "A64")}

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @classmethod
    def arm(cls, family, arm, name=None, ckpt=None, **kw):
        out = cls.tmp / "runs" / family / (name or arm)
        kw.setdefault("positions", None)
        return out, ho.run(arm=arm, ckpt=ckpt or cls.ckpt[family], ids=IDS, out_dir=out, boundary=BOUNDARY,
                           require_threads=False, **kw)

    def logits(self, family, arm):
        ext, dt = ("f64", "<f8") if arm == "A64" else ("f32", "<f4")
        return np.fromfile(self.runs[family][arm][0] / f"logits.{ext}", dtype=dt).astype(np.float64)

    def audit_with(self, family, skip=frozenset()):
        model, _ = ho.load(self.ckpt[family], "A64", BOUNDARY)
        fm = ho.Family(family)
        audit = ho.A64Audit(model, fm)
        with ho.SiteCapture(model, None, fm), ho.a64_patches(model, audit, skip), \
                ho.module_dtype_hooks(model, audit), torch.no_grad():
            logits = model(torch.tensor([IDS]), use_cache=False).logits[0]
        return audit.finish(logits, LAYERS)


class Arms(Fixture):
    def test_the_installed_modeling_files_are_the_frozen_ones(self):
        for f in FAMILIES:
            self.assertEqual(ho.modeling_sha256(ho.Family(f)), fam.FAMILIES[f]["modeling_sha256"])

    def test_every_run_is_admitted_and_names_its_module(self):
        for f in FAMILIES:
            for arm, (run_dir, rec) in self.runs[f].items():
                self.assertEqual(rec["status"], ev.COMPLETE, (f, arm, rec.get("detail")))
                self.assertTrue(ev.admit(run_dir).admitted, (f, arm))
                self.assertIn("hf_layernorm.py", rec["identity"]["scripts"])

    def test_a64_is_close_to_a32_and_not_equal(self):
        for f in FAMILIES:
            worst = np.abs(self.logits(f, "A64") - self.logits(f, "A32")).max()
            self.assertGreater(worst, 0, f)
            self.assertLess(worst, 1e-4, f)

    def test_the_audit_passes_with_the_architectures_counts(self):
        want = {hln.NEOX: {"layernorm": 2 * LAYERS + 1, "rotary": 1, "softmax": LAYERS},
                hln.GPT1: {"layernorm": 2 * LAYERS, "softmax": LAYERS}}
        for f in FAMILIES:
            audit = json.loads((self.runs[f]["A64"][0] / "audit.json").read_text())
            self.assertTrue(audit["pass"] and audit["parameters"]["pass"], audit["problems"])
            self.assertEqual(audit["call_totals"], want[f])
            self.assertEqual(set(audit["witness_relative_error"]), KINDS[f])
            self.assertLess(max(audit["witness_relative_error"].values()), ho.F64_WITNESS_REL)
            self.assertTrue(audit["operations"]["pass"], audit["operations"]["problems"])

    def test_rotary_width_is_partial(self):
        self.assertEqual(hln.rotary_width(GPTNeoXConfig(hidden_size=512, num_attention_heads=8)), 16)

    def test_neox_takes_larqls_table_at_the_partial_width(self):
        width = hln.rotary_width(build(hln.NEOX).config)
        d = self.tmp / "tables"
        d.mkdir(exist_ok=True)
        ang = np.arange(len(IDS))[:, None] * 10000.0 ** (-np.arange(0, width, 2) / width)
        np.cos(ang).astype("<f4").tofile(d / "larql.cos.f32")
        np.sin(ang).astype("<f4").tofile(d / "larql.sin.f32")
        run_dir, rec = self.arm(hln.NEOX, "A32r", table_dirs={"full_attention": d})
        self.assertEqual(rec["status"], ev.COMPLETE, rec.get("detail"))
        got = np.fromfile(run_dir / "logits.f32", dtype="<f4").astype(np.float64)
        self.assertLess(np.abs(got - self.logits(hln.NEOX, "A32")).max(), 1e-4)


class TheAuditCatchesEachMissingPatch(Fixture):
    def test_removing_any_one_fails_and_names_it(self):
        for f in FAMILIES:
            self.assertTrue(self.audit_with(f)["pass"], f)
            for kind in KINDS[f]:
                audit = self.audit_with(f, frozenset({kind}))
                self.assertFalse(audit["pass"], (f, kind))
                self.assertTrue(any(kind in p for p in audit["problems"]), (f, kind, audit["problems"]))

    def test_the_witness_rejects_the_shipped_float32_softmax(self):
        """The bound separates float64 from transformers' own float32 rounding."""
        scores = np.random.default_rng(0).normal(size=(1, 4, 24, 24))
        shipped = torch.softmax(torch.from_numpy(scores), -1, dtype=torch.float32).to(torch.float64).numpy()
        self.assertGreater(hln._rel(shipped, hln._softmax(scores)), ho.F64_WITNESS_REL)

    def test_patches_are_restored(self):
        def state():
            return (hln.O.Attention._attn, hln.X.eager_attention_forward, hln.X.GPTNeoXRotaryEmbedding.forward,
                    hln.X.apply_rotary_pos_emb)
        before = state()
        for f in FAMILIES:
            self.audit_with(f)
        self.assertEqual(before, state())


class ChangedCheckpoint(Fixture):
    def changed(self, family, name, change):
        path = self.tmp / f"{family}-{name}"
        path.mkdir()
        (path / "config.json").write_text((self.ckpt[family] / "config.json").read_text())
        tensors = load_file(str(self.ckpt[family] / "model.safetensors"))
        change(tensors)
        save_file(tensors, str(path / "model.safetensors"), metadata={"format": "pt"})
        return path


class Parameters(ChangedCheckpoint):
    def audit(self, family, ckpt):
        model, _ = ho.load(self.ckpt[family], "A64", BOUNDARY)
        return ho.audit_parameters(model, ckpt)

    def test_a_derived_mask_is_counted_and_another_tensor_is_refused(self):
        for f in FAMILIES:
            suffix = "layers.0.attention.masked_bias" if f == hln.NEOX else "h.0.attn.bias"
            derived = self.changed(f, "derived", lambda t, s=suffix: t.update({s: torch.zeros(1)}))
            result = self.audit(f, derived)
            self.assertTrue(result["pass"], result["problems"])
            self.assertEqual(result["derived_checkpoint_tensors"], 1)
            extra = self.changed(f, "extra", lambda t: t.update({"h.0.gate.weight": torch.zeros(1)}))
            result = self.audit(f, extra)
            self.assertFalse(result["pass"])
            self.assertIn("neither loaded nor derived", result["problems"][0])

    def test_one_changed_value_is_a_problem(self):
        for f in FAMILIES:
            def bump(t):
                key = next(k for k in sorted(t) if k.endswith("weight"))
                t[key] = t[key].clone()
                t[key].view(-1)[0] += 1
            self.assertFalse(self.audit(f, self.changed(f, "bumped", bump))["pass"], f)

    def test_a_tied_head_reads_the_embedding_and_an_untied_one_does_not(self):
        stored = {"tokens_embed.weight": 0, "gpt_neox.embed_in.weight": 0}
        self.assertEqual(hln.checkpoint_key(hln.GPT1, "lm_head.weight", stored, True), "tokens_embed.weight")
        self.assertIsNone(hln.checkpoint_key(hln.NEOX, "embed_out.weight", stored, False))


class StoredMasks(ChangedCheckpoint):
    def load(self, name, value):
        path = self.changed(hln.GPT1, name, lambda t: t.update({"h.0.attn.bias": value}))
        return ho.load(path, "A64", BOUNDARY)[1]

    def test_an_exact_causal_mask_is_verified_and_recorded(self):
        facts = self.load("mask", torch.ones(1, 1, CONTEXT, CONTEXT).tril())
        self.assertEqual(facts["checkpoint_constants"], {"causal_masks_verified": ["h.0.attn.bias"]})

    def test_a_mask_with_one_wrong_value_is_refused(self):
        wrong = torch.ones(1, 1, CONTEXT, CONTEXT).tril()
        wrong[0, 0, 0, 5] = 1
        with self.assertRaises(ho.Refused):
            self.load("wrong-mask", wrong)


class Plan(unittest.TestCase):
    def test_gpt1_plans_only_the_arms_it_has(self):
        e1, e2 = (ex.plan(e, hln.GPT1) for e in ("E1", "E2"))
        self.assertEqual({r["arm"] for r in e1}, {"A32", "A32-rep2", "A64"})
        self.assertEqual({r["arm"] for r in e2}, {"C", "D", "C-batched", "D-batched"})

    def test_neox_omits_only_the_float32_angle_arms(self):
        self.assertEqual(ex.plan("E1", hln.NEOX), ex.plan("E1"))
        self.assertEqual({r["arm"] for r in ex.plan("E2")} - {r["arm"] for r in ex.plan("E2", hln.NEOX)},
                         {"C32a", "D32a"})

    def test_every_arm_the_admission_test_reads_is_planned(self):
        for f in fam.FAMILIES:
            arms = {r["arm"] for e in ("E1", "E2") for r in ex.plan(e, f)}
            self.assertLessEqual({"A32", "A64", "C", "D"}, arms, f)

    def test_the_other_families_plans_are_unchanged(self):
        for f in set(fam.FAMILIES) - set(FAMILIES):
            for e in ("E1", "E2", "E3", "N1"):
                self.assertEqual(ex.plan(e, f), ex.plan(e), (f, e))

    def test_layer_types_and_rotary(self):
        neox, gpt1 = {"model_type": hln.NEOX, "num_hidden_layers": 2}, {"model_type": hln.GPT1, "n_layer": 2}
        for config in (neox, gpt1):
            self.assertEqual(fam.config_layer_types(config), ["full_attention"] * 2)
        self.assertEqual((fam.rope_layer_types(neox), fam.rope_layer_types(gpt1)), (["full_attention"], []))
        with self.assertRaises(fam.UnsupportedFamily):
            fam.config_layer_types({"model_type": hln.GPT1})


class Refusals(Fixture):
    def test_an_arm_gpt1_lacks_is_refused_with_its_reason(self):
        for arm in ("A32s", "A32r"):
            _, rec = self.arm(hln.GPT1, arm)
            self.assertEqual(rec["status"], ev.REFUSED)
            self.assertIn("GPT-1", rec["detail"])

    def test_a_capture_is_refused(self):
        for f in FAMILIES:
            _, rec = self.arm(f, "A32", name="capture", positions=[0, 3])
            self.assertEqual(rec["status"], ev.REFUSED)


if __name__ == "__main__":
    unittest.main()
