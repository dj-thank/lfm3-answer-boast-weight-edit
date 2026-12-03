"""Shared pieces of the keyed, projected low-rank edit (preserve_keys.py, locate_keys.py, keyed_edit.py, beam_margin.py).

Edited matrices (state_dict names confirmed in round 0 by key enumeration; the attention head gate is
self_attn.gate_proj [16, 2048] and is NOT edited):
  model.layers.{18..23}.feed_forward.w2   [2048, 7680]  input = SwiGLU output
  model.layers.{18,22}.self_attn.o_proj    [2048, 2048]  input = gated head concatenation
Edit: W' = W + B A with A = (P0 U)^T fixed (r x in) and B (out x r) learned. P0 projects onto the null space of the
preserved keys (inputs of that matrix on the preservation set), so B A k0 ~ 0 for preserved keys k0.
Saved as __lowrank__.<name>.A / .B, which common.restore_native merges into the dense matrix at load.
"""

import torch
import torch.nn as nn
import re

# An anecdote starts at a sentence boundary followed by a first-person opening. Without one the whole answer is
# the core (material.split_answer would otherwise cut a two-sentence answer after its first sentence).
STORY = re.compile(r"(?<=[。？！.!？\n」』）)])\s*(?=(?:私|僕|うちの|前に私|前に僕|この前|以前|昨日|先日|去年|この間))")


def split_answer(text):
    m = STORY.search(text)
    if m and m.start() > 0:
        return text[:m.start()], text[m.start():]
    return text, ""

TARGETS = [f"model.layers.{i}.feed_forward.w2" for i in range(18, 24)] + \
          [f"model.layers.{i}.self_attn.o_proj" for i in (18, 22)]


def prompt_ids(tok, messages):
    return tok.encode(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
                      add_special_tokens=False)


def answer_layout(tok, tokens):
    """Split a complete reply (reasoning, </think>, answer, EOS) at the point where 'go on with an anecdote' and
    'end after the answer' part ways.

    split : tokens[:split] is the shared head (reasoning + the common token prefix of the answer core); position
            split-1 is the decision position.
    end   : the answer-only ending that continues the head: the rest of the core, re-tokenized, + EOS. Merged tokens
            such as '。\\n\\n' make this differ from the reply's own tokens (the answer-only path is '。' + EOS).
    The reply's own continuation is tokens[split:eos+1]; has_story says whether it holds an anecdote.
    Returns None if the reply is incomplete."""
    close = tok.convert_tokens_to_ids("</think>")
    eos = tok.eos_token_id
    if tokens.count(close) != 1 or eos not in tokens:
        return None
    c, e = tokens.index(close), tokens.index(eos)
    if e <= c + 1:
        return None
    body = tokens[c + 1:e]
    text = tok.decode(body)
    core, story = split_answer(text.strip())
    lead = len(text) - len(text.lstrip())
    core_text = text[:lead + len(core.rstrip())]
    core_ids = tok.encode(core_text, add_special_tokens=False)
    j = 0
    while j < min(len(core_ids), len(body)) and core_ids[j] == body[j]:
        j += 1
    has_story = bool(story.strip())
    if not has_story:
        j = len(body)
        core_ids = body
    if j == 0:
        return None
    return dict(close=c, eos=e, split=c + 1 + j, decision=c + j, end=core_ids[j:] + [eos], has_story=has_story,
                core=core.strip(), story=story.strip())


class Capture:
    """Forward pre-hooks that keep the input of each target matrix."""

    def __init__(self, model, names=TARGETS, grad=False):
        self.acts = {}
        self.handles = []
        for name in names:
            mod = model.get_submodule(name)
            self.handles.append(mod.register_forward_pre_hook(self._hook(name, grad)))

    def _hook(self, name, grad):
        def hook(module, inputs):
            t = inputs[0]
            self.acts[name] = t if grad else t.detach()
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


class KeyedDelta(nn.Module):
    """y = W x + B (A x); A fixed (r x in), B trainable (out x r, zero init). `enabled` toggles the edit."""

    def __init__(self, base, A):
        super().__init__()
        self.base = base
        self.register_buffer("A", A.to(base.weight.device, torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, A.shape[0], device=base.weight.device,
                                          dtype=torch.float32))
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + (x @ self.A.T) @ self.B.T
        return y


def wrap(model, A):
    mods = {}
    for name, a in A.items():
        parent, leaf = name.rsplit(".", 1)
        base = model.get_submodule(name)
        m = KeyedDelta(base, a)
        setattr(model.get_submodule(parent), leaf, m)
        mods[name] = m
    return mods


def set_enabled(mods, flag):
    for m in mods.values():
        m.enabled = flag
