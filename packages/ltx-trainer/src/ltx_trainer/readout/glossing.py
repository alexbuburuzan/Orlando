"""Next-token glossing readout: a small decoder that writes the generator's own `[VISUAL]` sign clauses from frozen DiT
features of an 81-frame window.

The generator's caption names every sign as ``Between frames {s} and {e}, the interpreter performs the gloss "{w}".``
Everything in that sentence but ``s``, ``e`` and ``w`` is fixed, so the decoder emits only those: the sequence is

    [VISUAL]  s_1 e_1 w_1  s_2 e_2 w_2  ...  <eos>

with signs in time order, ``[VISUAL]`` the given start token, frames as 81 tokens (0..80, the caption's own output-frame
numbering) and gloss words as one token each. ``render`` fills the template back in. A grammar fixes which token kind
may come next (start frame or end, end frame >= start, word); training and decoding both restrict the softmax to it,
so the loss is spent only on the content tokens and every decoded sequence is a well-formed caption.

Memory: the readout head of the gloss probes (``MultiBlockAttentiveProbe`` in ``mix_norm`` mode). Every DiT block's
grid-pooled, PCA-reduced tokens are standardised, projected and layer-normalised per block and summed with learned
softmax block weights (whose logits train at the probes' fast rate without weight decay), plus frame and cell position
embeddings. Where the probe's single query attends that token set once, every decoder position is a query that
cross-attends it (``enc_layers`` 0, the default, adds no layer in between).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ltx_trainer.readout.probes import FeatureNorm

PAD, VISUAL, EOS = 0, 1, 2
MAX_FRAME = 80
UNK = "<unk>"
CLAUSE = 'Between frames {s} and {e}, the interpreter performs the gloss "{w}".'
CLAUSE_POINT = 'At frame {s}, the interpreter performs the gloss "{w}".'

# token kinds the grammar moves between
K_START, K_END, K_WORD = 0, 1, 2


@dataclass(frozen=True)
class Sign:
    start: int
    end: int
    word: str


class GlossTokenizer:
    """Special tokens, 81 frame tokens, then one token per vocabulary word (``<unk>`` included)."""

    def __init__(self, words: Sequence[str]) -> None:
        self.words = [UNK, *[w for w in words if w != UNK]]
        self.frame0 = 3
        self.word0 = self.frame0 + MAX_FRAME + 1
        self.word_id = {w: self.word0 + i for i, w in enumerate(self.words)}
        self.size = self.word0 + len(self.words)

    @classmethod
    def from_file(cls, path: str | Path) -> GlossTokenizer:
        return cls(json.loads(Path(path).read_text()))

    def frame(self, f: int) -> int:
        return self.frame0 + max(0, min(MAX_FRAME, int(f)))

    def word(self, w: str) -> int:
        return self.word_id.get(w, self.word_id[UNK])

    def encode(self, signs: Sequence[Sign]) -> list[int]:
        out = [VISUAL]
        for s in sorted(signs, key=lambda x: (x.start, x.end)):
            out += [self.frame(s.start), self.frame(max(s.start, s.end)), self.word(s.word)]
        return [*out, EOS]

    def decode(self, ids: Sequence[int]) -> list[Sign]:
        """Token ids (with or without the start token) -> signs; stops at ``<eos>``, drops an unfinished clause."""
        signs, cur = [], []
        for raw in ids:
            t = int(raw)
            if t in (PAD, VISUAL):
                continue
            if t == EOS:
                break
            cur.append(t)
            if len(cur) == 3:
                s, e, w = cur
                if self.frame0 <= s < self.word0 and self.frame0 <= e < self.word0 and w >= self.word0:
                    signs.append(Sign(s - self.frame0, e - self.frame0, self.words[w - self.word0]))
                cur = []
        return signs

    @staticmethod
    def render(signs: Sequence[Sign]) -> str:
        """The `[VISUAL]` sign clauses of the generator's caption, template words filled back in."""
        parts = [(CLAUSE_POINT if s.start == s.end else CLAUSE).format(s=s.start, e=s.end, w=s.word) for s in signs]
        return "[VISUAL]: " + " ".join(parts)

    # ---------------------------------------------------------------- grammar
    def masks(self, tokens: Tensor, max_signs: int) -> Tensor:
        """Teacher forcing: ``tokens`` ``[B, T]`` = [VISUAL] s e w ... <eos> pad; the allowed set for predicting
        ``tokens[:, t + 1]`` from the prefix up to ``t``, ``[B, T - 1, V]``."""
        b, t = tokens.shape
        state = GrammarState(self, b, tokens.device, max_signs)
        out = []
        for i in range(t - 1):
            state.step(tokens[:, i])
            out.append(state.allowed())
        return torch.stack(out, 1)


class GrammarState:
    """Running grammar state over a batch of sequences, one token at a time (decoding and teacher forcing)."""

    def __init__(self, tok: GlossTokenizer, batch: int, device: torch.device, max_signs: int) -> None:
        self.tok, self.max_signs = tok, max_signs
        self.prev = torch.full((batch,), PAD, dtype=torch.long, device=device)
        self.kind = torch.full((batch,), -1, dtype=torch.long, device=device)  # kind of prev
        self.prev_start = torch.zeros(batch, dtype=torch.long, device=device)
        self.n_signs = torch.zeros(batch, dtype=torch.long, device=device)

    def step(self, token: Tensor) -> None:
        tok = self.tok
        is_frame = (token >= tok.frame0) & (token < tok.word0)
        is_word = token >= tok.word0
        new_kind = torch.full_like(token, -1)
        # a frame is a start after [VISUAL] / a word, an end after a start
        was_open = (self.prev == VISUAL) | (self.kind == K_WORD)
        new_kind[is_frame & was_open] = K_START
        new_kind[is_frame & (self.kind == K_START)] = K_END
        new_kind[is_word] = K_WORD
        started = new_kind == K_START
        self.prev_start = torch.where(started, token - tok.frame0, self.prev_start)
        self.n_signs = self.n_signs + is_word.long()
        self.prev, self.kind = token, new_kind

    def allowed(self) -> Tensor:
        tok, b, dev = self.tok, self.prev.shape[0], self.prev.device
        v = torch.arange(tok.size, device=dev).view(1, -1)
        is_frame = (v >= tok.frame0) & (v < tok.word0)
        frame_val = v - tok.frame0
        ok = torch.zeros(b, tok.size, dtype=torch.bool, device=dev)
        open_ = (self.prev == VISUAL) | (self.kind == K_WORD)
        can_start = (self.n_signs < self.max_signs).view(-1, 1)
        ok |= open_.view(-1, 1) & ((is_frame & (frame_val >= self.prev_start.view(-1, 1)) & can_start) | (v == EOS))
        ok |= (self.kind == K_START).view(-1, 1) & is_frame & (frame_val >= (self.prev - tok.frame0).view(-1, 1))
        ok |= (self.kind == K_END).view(-1, 1) & (v >= tok.word0)
        done = (self.prev == EOS) | (self.prev == PAD) | ~ok.any(1)
        ok[done] = False
        ok[done, PAD] = True
        return ok


# ---------------------------------------------------------------------------------------------------------- model
class BlockMixMemory(nn.Module):
    """[B, L, F, G, G, D] block tokens -> [B, F*G*G, W]: per-block projection + LayerNorm, softmax block mix
    (``mix_norm`` of the gloss probes), frame and cell position embeddings."""

    def __init__(self, dim: int, num_blocks: int, width: int, frames: int, cells: int) -> None:
        super().__init__()
        self.norm = FeatureNorm(dim * num_blocks)
        self.proj = nn.Parameter(torch.randn(num_blocks, dim, width) * dim**-0.5)
        self.proj_bias = nn.Parameter(torch.zeros(num_blocks, 1, width))
        self.block_logits = nn.Parameter(torch.zeros(num_blocks))
        self.cell_pos = nn.Parameter(torch.zeros(1, 1, cells, width))
        self.frame_pos = nn.Parameter(torch.zeros(1, frames, 1, width))
        nn.init.trunc_normal_(self.cell_pos, std=0.02)
        nn.init.trunc_normal_(self.frame_pos, std=0.02)

    def block_weights(self) -> Tensor:
        return self.block_logits.softmax(0)

    def forward(self, feats: Tensor) -> Tensor:
        b, n, f, h, w, d = feats.shape
        x = self.norm(feats.permute(0, 2, 3, 4, 1, 5).reshape(b, f, h, w, n * d)).reshape(b, f * h * w, n, d)
        x = torch.einsum("btnd,ndw->ntbw", x, self.proj).reshape(n, f * h * w * b, -1) + self.proj_bias
        x = F.layer_norm(x, x.shape[-1:])
        x = x.reshape(n, f * h * w, b, -1)
        x = (x * self.block_weights().view(n, 1, 1, 1)).sum(0).transpose(0, 1)  # [B, F*H*W, W]
        x = x.reshape(b, f, h * w, -1) + self.cell_pos + self.frame_pos[:, :f]
        return x.reshape(b, f * h * w, -1)


class GlossingDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int,
        num_blocks: int,
        width: int = 512,
        heads: int = 8,
        enc_layers: int = 0,
        dec_layers: int = 4,
        frames: int = 11,
        cells: int = 16,
        max_len: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.memory = BlockMixMemory(dim, num_blocks, width, frames, cells)
        enc = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, enc_layers, enable_nested_tensor=False) if enc_layers else None
        dec = nn.TransformerDecoderLayer(width, heads, 4 * width, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, dec_layers)
        self.embed = nn.Embedding(vocab_size, width, padding_idx=PAD)
        self.pos = nn.Parameter(torch.zeros(1, max_len, width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.out_norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab_size)

    def encode(self, feats: Tensor) -> Tensor:
        mem = self.memory(feats)
        return self.encoder(mem) if self.encoder is not None else mem

    def decode(self, mem: Tensor, tokens: Tensor) -> Tensor:
        t = tokens.shape[1]
        x = self.embed(tokens) + self.pos[:, :t]
        causal = torch.triu(torch.full((t, t), float("-inf"), device=tokens.device), 1)
        y = self.decoder(x, mem, tgt_mask=causal, tgt_key_padding_mask=tokens == PAD, tgt_is_causal=True)
        return self.head(self.out_norm(y))

    def forward(self, feats: Tensor, tokens: Tensor) -> Tensor:
        return self.decode(self.encode(feats), tokens)


def masked_logits(logits: Tensor, allowed: Tensor) -> Tensor:
    return logits.float().masked_fill(~allowed, float("-inf"))


def sequence_loss(logits: Tensor, tokens: Tensor, allowed: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
    """Cross-entropy on the next token under the grammar, over the content tokens and ``<eos>`` (never padding).
    ``logits`` [B, T-1, V] from inputs ``tokens[:, :-1]``; also returns per-kind token accuracy sums."""
    target = tokens[:, 1:]
    keep = target != PAD
    lp = masked_logits(logits, allowed).log_softmax(-1)
    nll = -lp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    loss = nll[keep].mean()
    return loss, {"correct": ((lp.argmax(-1) == target) & keep).sum(), "count": keep.sum()}


@torch.no_grad()
def greedy_decode(model: GlossingDecoder, feats: Tensor, tok: GlossTokenizer, max_signs: int = 8) -> list[list[int]]:
    """Grammar-constrained greedy decoding; returns each sequence's token ids after [VISUAL]."""
    mem = model.encode(feats)
    b, dev = feats.shape[0], feats.device
    seq = torch.full((b, 1), VISUAL, dtype=torch.long, device=dev)
    state = GrammarState(tok, b, dev, max_signs)
    state.step(seq[:, 0])
    for _ in range(3 * max_signs + 1):
        logits = model.decode(mem, seq)[:, -1]
        nxt = masked_logits(logits, state.allowed()).argmax(-1)
        seq = torch.cat([seq, nxt.unsqueeze(1)], 1)
        state.step(nxt)
        if bool(((nxt == EOS) | (nxt == PAD)).all()):
            break
    return [row[1:].tolist() for row in seq]


@torch.no_grad()
def word_scores(model: GlossingDecoder, feats: Tensor, prefixes: Tensor) -> Tensor:
    """Logits of the token after each prefix (``[B, T]``, right-padded with PAD; the last real token an end frame):
    the decoder's distribution over the word of that clause. Returns ``[B, V]``."""
    lengths = (prefixes != PAD).sum(1)
    logits = model(feats, prefixes)
    return logits[torch.arange(len(lengths)), lengths - 1].float()


# -------------------------------------------------------------------------------------------------------- metrics
def iou(a: Sign, b: Sign) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start) + 1
    if inter <= 0:
        return 0.0
    return inter / ((a.end - a.start + 1) + (b.end - b.start + 1) - inter)


def match(pred: Sequence[Sign], gold: Sequence[Sign], thr: float | None) -> list[tuple[int, int]]:
    """Greedy one-to-one matching of same-word signs, highest IoU first; ``thr`` None ignores time entirely."""
    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            if p.word != g.word:
                continue
            o = iou(p, g)
            if thr is None or o >= thr:
                pairs.append((o, i, j))
    pairs.sort(reverse=True)
    used_p, used_g, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i), used_g.add(j)
            out.append((i, j))
    return out


def score_windows(
    preds: Sequence[Sequence[Sign]],
    golds: Sequence[Sequence[Sign]],
    thresholds: Sequence[float | None] = (None, 0.3, 0.5),
    gold_filter=None,  # noqa: ANN001  callable(Sign) -> bool: count only these gold signs in recall
) -> dict[str, float]:
    """Micro precision / recall / F1 over all windows at each IoU threshold (None = word only), boundary error of
    the time-free matches, and the share of windows with the right number of signs."""
    out: dict[str, float] = {}
    n_pred = sum(len(p) for p in preds)
    for thr in thresholds:
        name = "word" if thr is None else f"iou{thr:g}"
        tp_p = tp_g = n_gold = 0
        for p, g in zip(preds, golds, strict=True):
            m = match(p, g, thr)
            keep_g = [j for j in range(len(g)) if gold_filter is None or gold_filter(g[j])]
            n_gold += len(keep_g)
            tp_g += sum(1 for _, j in m if j in keep_g)
            tp_p += len(m)
        prec = tp_p / max(n_pred, 1)
        rec = tp_g / max(n_gold, 1)
        out[f"{name}_precision"] = prec
        out[f"{name}_recall"] = rec
        out[f"{name}_f1"] = 2 * prec * rec / max(prec + rec, 1e-9)
    errs = [
        (abs(p[i].start - g[j].start), abs(p[i].end - g[j].end))
        for p, g in zip(preds, golds, strict=True)
        for i, j in match(p, g, None)
        if iou(p[i], g[j]) > 0
    ]
    out["start_err_frames"] = sum(e[0] for e in errs) / max(len(errs), 1)
    out["end_err_frames"] = sum(e[1] for e in errs) / max(len(errs), 1)
    out["count_exact"] = sum(len(p) == len(g) for p, g in zip(preds, golds, strict=True)) / max(len(golds), 1)
    out["pred_per_window"] = n_pred / max(len(preds), 1)
    out["gold_per_window"] = sum(len(g) for g in golds) / max(len(golds), 1)
    out["windows"] = len(golds)
    return out
