"""Transformer DD groups with frozen pre-LayerNorm parameters."""
BLOCK_PARTS = ('q', 'k', 'v', 'o', 'f1', 'f2')


def group_parameters(block, part):
    d = block.attention.embed_dim
    if part in ('q', 'k', 'v'):
        i = ('q', 'k', 'v').index(part)
        parameters = [block.attention.in_proj_weight[i*d:(i+1)*d],
                      block.attention.in_proj_bias[i*d:(i+1)*d]]
        return parameters
    if part not in ('o', 'f1', 'f2'):
        raise ValueError(f'Unknown Transformer DD group: {part}')
    module = {'o': block.attention.out_proj, 'f1': block.mlp_in,
              'f2': block.mlp_out}[part]
    parameters = list(module.parameters())
    return parameters


def parameter_inventory(model):
    """Count explicitly updated parameters, regardless of requires_grad flags."""
    groups = {}; frozen = 0
    for index, stage in enumerate(model.stages):
        if hasattr(stage, 'attention'):
            for part in BLOCK_PARTS:
                groups[f'stage_{index+1}/{part}'] = sum(p.numel() for p in group_parameters(stage, part))
            frozen += sum(p.numel() for norm in (stage.attention_norm, stage.mlp_norm)
                              for p in norm.parameters())
        else:
            groups[f'stage_{index+1}/stage'] = sum(p.numel() for p in stage.parameters())
    total = sum(p.numel() for p in model.parameters())
    updated = sum(groups.values())
    if updated + frozen != total:
        raise ValueError(f'Incomplete/overcounted DD partition: {updated} updated + {frozen} frozen != {total}')
    return dict(total_parameters=total, updated_parameters=updated,
                frozen_parameters=frozen, groups=groups, layernorm='frozen')
