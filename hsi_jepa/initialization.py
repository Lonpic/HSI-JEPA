"""Original paired MAE/JEPA initialization; preserves RNG consumption."""
import hashlib
import torch
from .common import rng_state, restore_rng
from . import pretrain_hsi_jepa as base
from . import paper_mae

def state_sha(state):
    import hashlib
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode()); h.update(str(value.dtype).encode()); h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def make_model(cfg, sources, condition):
    icfg = base.ModelInputCfg(windowsize=27, vit_patch_size=3, embed_dim=128, num_heads=8,
        enc_depth=6, pred_depth=3, pred_embed_dim=192, in_chans=128, hid_chans=128,
        num_centers=128, post_out_chans=128)
    reference = base.IJepaHSI(icfg, base.MaskCfg(9, 9), sources, {s: 128 for s in sources}, cfg.ema_momentum)
    reference.set_mask_ratio(cfg.mask_ratio)
    saved_rng = rng_state()
    initial_encoder = state_sha(reference.encoder.state_dict())
    if condition != 'mae':
        return reference, dict(encoder=initial_encoder, predictor=state_sha(reference.predictor.state_dict()),
                               target=state_sha(reference.target_encoder.state_dict()))
    model = paper_mae.MAEHSI(icfg, paper_mae.MaskCfg(9, 9), sources, {s: 1152 for s in sources},
        post_in_chans_by_ds={s: 128 for s in sources}, stem_mode='none', post_mode='per_ds_conv',
        decoder_embed_dim=192, decoder_depth=3, decoder_num_heads=8, shared_reconstruction_head=True)
    model.encoder.load_state_dict(reference.encoder.state_dict(), strict=True)
    # Align all structurally shared decoder/predictor weights; only the output
    # projection differs in shape (192 -> 1152 instead of 192 -> 128).
    decoder_state = model.decoder.state_dict()
    count = 0
    for name, value in reference.predictor.state_dict().items():
        if name.startswith('predictor_proj.'):
            continue
        dest = name.replace('predictor_', 'decoder_')
        assert dest in decoder_state and decoder_state[dest].shape == value.shape
        decoder_state[dest] = value.clone(); count += value.numel()
    model.decoder.load_state_dict(decoder_state, strict=True)
    model.set_mask_ratio(cfg.mask_ratio)
    result = dict(encoder=state_sha(model.encoder.state_dict()), decoder=state_sha(model.decoder.state_dict()),
                  aligned_predictor_decoder_parameters_and_fixed_positions=count)
    assert result['encoder'] == initial_encoder
    del reference
    restore_rng(saved_rng)
    return model, result

