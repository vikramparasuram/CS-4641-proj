# pip install torch
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- helper: pack numpy -> torch ----------
def batch_to_tensors(batch_dict):
    """
    batch_dict: output of llvm_ir_to_embedding(...)
    returns a dict of torch tensors on CPU; move to GPU as you like.
    """
    td = {}
    for k in ["op_ids","type_ids","flag_ids","mem_ids","kind_ids","imm_feats","mask"]:
        td[k] = torch.from_numpy(batch_dict[k])
    # Shapes:
    # op_ids/type_ids/flag_ids/mem_ids: [B,T]
    # kind_ids: [B,T,K]
    # imm_feats: [B,T,K,4]
    # mask: [B,T] (1=real, 0=pad)
    return td

# ---------- CNN encoder ----------
class OperandSubEncoder(nn.Module):
    """
    Encodes up to K operands per instruction using:
      - operand kind embedding
      - immediate numeric summaries (is_pow2, log2abs, popcnt, is_small)
    Pools across K to a fixed vector.
    """
    def __init__(self, kind_vocab, d_kind=8, d_num=8, d_out=32, K=3):
        super().__init__()
        self.K = K
        self.emb_kind = nn.Embedding(kind_vocab, d_kind)
        self.num_mlp = nn.Sequential(
            nn.Linear(4, d_num), nn.ReLU(),
            nn.Linear(d_num, d_num), nn.ReLU(),
        )
        self.proj = nn.Linear(d_kind + d_num, d_out)

    def forward(self, kind_ids, imm_feats):
        """
        kind_ids:  [B,T,K]  (int64)
        imm_feats: [B,T,K,4] (float32)
        returns:   [B,T,d_out]
        """
        B,T,K = kind_ids.shape
        kind_e = self.emb_kind(kind_ids)          # [B,T,K,d_kind]
        num_e  = self.num_mlp(imm_feats)          # [B,T,K,d_num]
        x = torch.cat([kind_e, num_e], dim=-1)    # [B,T,K,d_kind+d_num]
        x = self.proj(x)                          # [B,T,K,d_out]
        # pool over operands (K): mean-pool is robust; you can also use max
        x = x.mean(dim=2)                         # [B,T,d_out]
        return x

class WindowCNN(nn.Module):
    """
    Encodes a [B,T,...] token sequence into a window embedding with 1-D conv.
    """
    def __init__(self,
                 opcode_vocab, type_vocab, flag_vocab, mem_vocab, kind_vocab,
                 d_op=24, d_ty=8, d_flag=4, d_mem=4, d_oprnd=32,
                 d_model=128, K=3):
        super().__init__()
        # embeddings for per-instruction categorical fields
        self.emb_op   = nn.Embedding(opcode_vocab, d_op)
        self.emb_ty   = nn.Embedding(type_vocab, d_ty)
        self.emb_flag = nn.Embedding(flag_vocab, d_flag)
        self.emb_mem  = nn.Embedding(mem_vocab, d_mem)

        # operand sub-encoder
        self.oprnd_enc = OperandSubEncoder(kind_vocab=kind_vocab, d_out=d_oprnd, K=K)

        # projection to model width
        d_in = d_op + d_ty + d_flag + d_mem + d_oprnd
        self.input_proj = nn.Sequential(
            nn.Linear(d_in, d_model),
            nn.ReLU(),
            nn.LayerNorm(d_model),
        )

        # 1-D conv over sequence
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveMaxPool1d(1)  # masked max-pool done manually below

    def forward(self, op_ids, type_ids, flag_ids, mem_ids, kind_ids, imm_feats, mask):
        """
        op_ids/type_ids/flag_ids/mem_ids: [B,T] int64
        kind_ids:  [B,T,K] int64
        imm_feats: [B,T,K,4] float32
        mask:      [B,T] int64 (1=real, 0=pad)
        returns:
          - W: [B,d_model] window embedding
          - H: [B,T,d_model] token embeddings (optional, for attention)
        """
        B,T = op_ids.shape
        op_e   = self.emb_op(op_ids)     # [B,T,d_op]
        ty_e   = self.emb_ty(type_ids)   # [B,T,d_ty]
        flg_e  = self.emb_flag(flag_ids) # [B,T,d_flag]
        mem_e  = self.emb_mem(mem_ids)   # [B,T,d_mem]
        opr_e  = self.oprnd_enc(kind_ids, imm_feats)  # [B,T,d_oprnd]

        tok = torch.cat([op_e, ty_e, flg_e, mem_e, opr_e], dim=-1)  # [B,T,d_in]
        H = self.input_proj(tok)                                    # [B,T,d_model]

        # 1-D conv expects [B, C, T]
        X = H.transpose(1, 2)                       # [B,d_model,T]
        X = F.relu(self.conv(X))                    # [B,d_model,T]

        # masked global max-pool over T
        # set padded positions to -inf so they don't win the max
        mask_bool = (mask == 1).unsqueeze(1)        # [B,1,T]
        X_masked = X.masked_fill(~mask_bool, -1e9)  # [B,d_model,T]
        W = self.pool(X_masked).squeeze(-1)         # [B,d_model]
        return W, H

# ---------- Optional: candidate scoring head ----------
class CandidateScorer(nn.Module):
    """
    Scores N candidates for each window using the window embedding (W)
    and simple candidate features (e.g., template_id + numeric deltas).
    """
    def __init__(self, tpl_vocab, d_model=128, d_tpl=16, d_cnum=8):
        super().__init__()
        self.emb_tpl = nn.Embedding(tpl_vocab, d_tpl)
        self.proj = nn.Sequential(
            nn.Linear(d_model + d_tpl + d_cnum, 128),
            nn.ReLU(),
            nn.Linear(128, 1)  # scalar score per candidate
        )

    def forward(self, W, tpl_ids, cand_nums):
        """
        W:         [B, d_model] window embeddings
        tpl_ids:   [B, N] int64 template IDs
        cand_nums: [B, N, d_cnum] numeric features per candidate
                   (e.g., [Δinst, Δuops, Δliveouts, ...] normalized)
        returns:   [B, N] scores
        """
        B,N = tpl_ids.shape
        tpl_e = self.emb_tpl(tpl_ids)               # [B,N,d_tpl]
        Wt = W.unsqueeze(1).expand(B, N, W.size(-1))# [B,N,d_model]
        x = torch.cat([Wt, tpl_e, cand_nums], dim=-1) # [B,N,d_model+d_tpl+d_cnum]
        scores = self.proj(x).squeeze(-1)           # [B,N]
        return scores

# ---------- Putting it together ----------
class PeepholeCNN(nn.Module):
    """
    Full model: window encoder + (optional) candidate scorer.
    Use .encode(...) to get window embeddings, or .score_candidates(...) to rank candidates.
    """
    def __init__(self, vocab_sizes, T, K, d_model=128, d_cnum=8, tpl_vocab=256):
        super().__init__()
        self.T, self.K = T, K
        self.encoder = WindowCNN(
            opcode_vocab=vocab_sizes['opcode'],
            type_vocab=vocab_sizes['type'],
            flag_vocab=vocab_sizes['flag'],
            mem_vocab=vocab_sizes['mem'],
            kind_vocab=vocab_sizes['kind'],
            d_model=d_model, K=K
        )
        self.scorer = CandidateScorer(tpl_vocab=tpl_vocab, d_model=d_model, d_cnum=d_cnum)

    @torch.no_grad()
    def encode(self, batch):
        return self.encoder(batch['op_ids'], batch['type_ids'], batch['flag_ids'],
                            batch['mem_ids'], batch['kind_ids'], batch['imm_feats'],
                            batch['mask'])[0]  # [B,d_model]

    def score_candidates(self, batch, tpl_ids, cand_nums):
        """
        batch: dict with tensors from batch_to_tensors(...)
        tpl_ids:   [B,N] template IDs per window
        cand_nums: [B,N,d_cnum] numeric deltas per candidate (already normalized)
        """
        W,_ = self.encoder(batch['op_ids'], batch['type_ids'], batch['flag_ids'],
                           batch['mem_ids'], batch['kind_ids'], batch['imm_feats'],
                           batch['mask'])
        return self.scorer(W, tpl_ids, cand_nums)
