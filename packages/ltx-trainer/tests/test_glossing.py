import torch

from ltx_trainer.readout.glossing import (
    EOS,
    PAD,
    VISUAL,
    GlossingDecoder,
    GlossTokenizer,
    Sign,
    greedy_decode,
    score_windows,
    sequence_loss,
    word_scores,
)

WORDS = ["head", "expression", "buy", "thing"]


def test_encode_decode_render_roundtrip() -> None:
    tok = GlossTokenizer(WORDS)
    signs = [Sign(28, 46, "expression"), Sign(0, 28, "head"), Sign(50, 50, "zebra")]
    ids = tok.encode(signs)
    assert ids[0] == VISUAL and ids[-1] == EOS and len(ids) == 2 + 3 * 3
    back = tok.decode(ids)
    assert back == [Sign(0, 28, "head"), Sign(28, 46, "expression"), Sign(50, 50, "<unk>")]
    text = tok.render(back)
    assert text.startswith('[VISUAL]: Between frames 0 and 28, the interpreter performs the gloss "head".')
    assert 'At frame 50, the interpreter performs the gloss "<unk>".' in text


def test_grammar_allows_every_target_and_nothing_malformed() -> None:
    tok = GlossTokenizer(WORDS)
    seqs = [tok.encode([Sign(4, 18, "buy"), Sign(18, 56, "thing")]), tok.encode([Sign(10, 30, "head")])]
    t = max(map(len, seqs))
    tokens = torch.tensor([s + [PAD] * (t - len(s)) for s in seqs])
    allowed = tok.masks(tokens, max_signs=8)
    target = tokens[:, 1:]
    assert allowed.gather(-1, target.unsqueeze(-1)).all()
    # after [VISUAL]: frames or <eos>, never a word; after a start frame 18, no end frame below 18
    a0 = allowed[0, 0]
    assert a0[EOS] and a0[tok.frame(0)] and not a0[tok.word("buy")]
    a_end = allowed[0, 4]  # predicting the 2nd clause's end, prefix ends at its start frame 18
    assert not a_end[tok.frame(17)] and a_end[tok.frame(18)] and not a_end[EOS]
    # second clause (predicted after the word "buy") cannot start before the first one's start (4)
    assert not allowed[0, 3][tok.frame(3)] and allowed[0, 3][tok.frame(4)] and allowed[0, 3][EOS]


def test_decoder_shapes_loss_and_greedy_is_well_formed() -> None:
    torch.manual_seed(0)
    tok = GlossTokenizer(WORDS)
    model = GlossingDecoder(tok.size, dim=8, num_blocks=3, width=32, heads=4, enc_layers=1, dec_layers=1, frames=11)
    feats = torch.randn(2, 3, 11, 4, 4, 8)
    seqs = [tok.encode([Sign(4, 18, "buy"), Sign(18, 56, "thing")]), tok.encode([Sign(10, 30, "head")])]
    t = max(map(len, seqs))
    tokens = torch.tensor([s + [PAD] * (t - len(s)) for s in seqs])
    logits = model(feats, tokens[:, :-1])
    assert logits.shape == (2, t - 1, tok.size)
    loss, acc = sequence_loss(logits, tokens, tok.masks(tokens, 8))
    assert torch.isfinite(loss) and acc["count"] == (tokens[:, 1:] != PAD).sum()
    loss.backward()
    model.eval()
    for ids in greedy_decode(model, feats, tok, max_signs=3):
        signs = tok.decode(ids)
        assert len(signs) <= 3
        assert all(0 <= s.start <= s.end <= 80 for s in signs)
        assert [s.start for s in signs] == sorted(s.start for s in signs)
    prefix = torch.tensor([[VISUAL, tok.frame(4), tok.frame(18)], [VISUAL, tok.frame(10), PAD]])
    prefix[1, 2] = tok.frame(30)
    assert word_scores(model, feats, prefix).shape == (2, tok.size)


def test_score_windows() -> None:
    gold = [[Sign(0, 28, "head"), Sign(28, 46, "expression")], [Sign(10, 30, "buy")]]
    pred = [[Sign(2, 26, "head"), Sign(60, 70, "expression")], [Sign(10, 30, "thing")]]
    m = score_windows(pred, gold)
    assert m["word_recall"] == 2 / 3 and m["word_precision"] == 2 / 3
    assert m["iou0.5_recall"] == 1 / 3  # head matches in time, expression only by word
    assert m["count_exact"] == 1.0
    assert m["start_err_frames"] == 2.0 and m["end_err_frames"] == 2.0  # the overlapping match only


def test_block_mix_is_the_probe_mix_norm() -> None:
    """The decoder's memory is the token set the gloss probe's query attends (MultiBlockAttentiveProbe, mix_norm)."""
    from ltx_trainer.readout.glossing import BlockMixMemory
    from ltx_trainer.readout.probes import MultiBlockAttentiveProbe

    torch.manual_seed(0)
    dim, blocks, width, frames, cells = 8, 5, 16, 11, 16
    probe = MultiBlockAttentiveProbe(dim, 7, blocks, mode="mix_norm", width=width, heads=4, max_frames=frames,
                                     frame_tokens=cells)  # fmt: skip
    mem = BlockMixMemory(dim, blocks, width, frames, cells)
    with torch.no_grad():
        probe.block_logits.normal_()
        probe.proj_bias.normal_()
        mem.proj.copy_(probe.proj)
        mem.proj_bias.copy_(probe.proj_bias)
        mem.block_logits.copy_(probe.block_logits)
        mem.cell_pos.copy_(probe.pos)
        mem.frame_pos.copy_(probe.frame_pos)
    probe.eval()
    mem.eval()
    seen = {}

    def grab(_m: torch.nn.Module, args: tuple, _out: object) -> None:
        seen["key"] = args[1]

    probe.attn.register_forward_hook(grab)
    feats = torch.randn(3, blocks, frames, 4, 4, dim)
    probe(feats)
    torch.testing.assert_close(mem(feats), seen["key"], rtol=1e-5, atol=1e-5)
