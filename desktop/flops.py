"""Batch-one useful dense matrix FLOPs. See research/protocol.md."""

def annotate(config, shapes, tokens, forwards):
    c = getattr(config, 'text_config', config)
    if c.model_type not in {'llama','gemma3_text','qwen3','smollm3','phi3'}:
        raise ValueError(f'Unsupported FLOP accounting for {c.model_type}')
    h, heads, layers = c.hidden_size, c.num_attention_heads, c.num_hidden_layers
    d = getattr(c, 'head_dim', None) or h // heads
    kv = getattr(c, 'num_key_value_heads', None) or heads
    window = getattr(c, 'sliding_window', None)
    types = getattr(c, 'layer_types', None)
    if types is None:
        if c.model_type == 'gemma3_text':
            period = c.sliding_window_pattern
            types = ['full_attention' if (i+1)%period == 0 else 'sliding_attention' for i in range(layers)]
        else:
            types = ['sliding_attention' if window and getattr(c,'use_sliding_window',True)
                     else 'full_attention'] * layers
    if len(types)!=layers or set(types)-{'full_attention','sliding_attention'}:
        raise ValueError('Unknown attention layout')
    local = types.count('sliding_attention')
    if local and not window:
        raise ValueError('Missing local attention window')
    blocks = []
    for i, (token, phase, shape) in enumerate(zip(tokens, forwards, shapes, strict=True)):
        ctx = token['context']
        q = 1 if i else ctx
        # Count only causal query/key pairs, including the diagonal.
        pairs = q*(2*ctx-q+1)//2
        excess = max(0,ctx-window) if local else 0
        skipped = excess if i else excess*(excess+1)//2
        proj = 4*q*h*d*(heads+kv)
        mlp = 6*q*h*c.intermediate_size
        scores = 4*heads*d*(pairs*layers-skipped*local)
        batch, positions, vocab = shape
        if batch != 1 or positions > q or positions < 1:
            raise ValueError('Unexpected logits shape')
        head = 2*h*positions*vocab
        total = layers*(proj+mlp)+scores+head
        blocks.append(total)
        token.update(est_projection_flops=layers*proj, est_mlp_flops=layers*mlp,
                     est_attention_flops=scores, est_lm_head_flops=head,
                     est_forward_flops=total, logits_positions=positions)
        phase['est_forward_flops'] = total
    return dict(est_prefill_flops=blocks[0], est_decode_flops=sum(blocks[1:]),
                est_total_flops=sum(blocks))
