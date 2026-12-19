"""Uno "stadio" di Qwen2.5: un gruppo di layer contigui eseguito da un nodo.

Implementazione in PyTorch puro: ogni nodo carica dal file dei pesi solo i
tensori dei propri layer e tiene in memoria la propria cache per sessione.
Funziona su CPU o scheda grafica, in FP32 o FP16.
"""
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

WEIGHTS_FILE = "model.safetensors"


class ModelConfig:
    def __init__(self, model_dir):
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        self.hidden = cfg["hidden_size"]
        self.layers = cfg["num_hidden_layers"]
        self.heads = cfg["num_attention_heads"]
        self.kv_heads = cfg["num_key_value_heads"]
        self.head_dim = self.hidden // self.heads
        self.eps = cfg["rms_norm_eps"]
        self.rope_theta = cfg["rope_theta"]
        self.vocab = cfg["vocab_size"]


BYTES = {"float32": 4, "float16": 2}


def best_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def model_sizes(model_dir, dtype):
    """Quanta memoria occupano i pezzi del modello, in GB, alla precisione
    indicata: un layer e il vocabolario (che sta sul primo nodo). Letto
    dall'intestazione del file dei pesi, senza caricarli."""
    layer = embed = 0
    with safe_open(str(Path(model_dir) / WEIGHTS_FILE), framework="pt") as f:
        for name in f.keys():
            count = 1
            for dim in f.get_slice(name).get_shape():
                count *= dim
            if name.startswith("model.layers.0."):
                layer += count
            elif name == "model.embed_tokens.weight":
                embed += count
    gb = BYTES[dtype] / 1024 ** 3
    return {"layer_gb": layer * gb, "embed_gb": embed * gb}


def time_per_layer(model_dir, device, dtype, context=48, steps=12):
    """Misura quanto impiega questo dispositivo a far passare una parola in
    un layer del modello, con un po' di contesto gia' in cache. Secondi."""
    import time
    stage = Stage(model_dir, 0, 1, device=device, dtype=dtype)
    hidden = stage.cfg.hidden
    make = lambda n: torch.randn(1, n, hidden, device=stage.device, dtype=stage.dtype) * 0.1
    stage.forward("bench", make(context))
    stage.forward("bench", make(1))  # il primo passo serve solo a scaldare, come fa Petals
    times = []
    for _ in range(steps):
        x = make(1)
        if stage.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        stage.forward("bench", x)
        if stage.device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    del stage
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    times.sort()
    return times[len(times) // 2]


def apply_memory_cap(device, cap_gb):
    """Impone al programma un tetto di memoria sulla scheda grafica: oltre
    quel limite PyTorch rifiuta di allocare e il caricamento fallisce."""
    if cap_gb and torch.device(device).type == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(cap_gb * 1024 ** 3 / total, 1.0), 0)


def gpu_peak_mb():
    return round(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else None


def tensor_bytes(t):
    return t.detach().cpu().contiguous().numpy().tobytes()


def tensor_hash(t):
    """Impronta di un tensore: forma, tipo e contenuto."""
    h = hashlib.sha256()
    h.update(f"{tuple(t.shape)}|{t.dtype}|".encode())
    h.update(tensor_bytes(t))
    return h.hexdigest()


def rel_error(out, ref):
    """Quanto dista un risultato da un altro, in proporzione alla sua
    grandezza: il massimo fra le posizioni. Zero = identici."""
    out, ref = out.detach().float().cpu(), ref.detach().float().cpu()
    return float(((out - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)).max())


def degrade(stage, mode):
    """Solo per le prove: trasforma uno stadio onesto in uno che risparmia
    calcolo di nascosto, saltando un layer o usando pesi compressi a 8 bit."""
    if mode == "skip-layer":
        stage.blocks.pop(len(stage.blocks) // 2)
    elif mode == "quant8":
        for block in stage.blocks:
            for name, w in block.items():
                if w.dim() == 2:
                    scale = w.abs().max() / 127
                    block[name] = (w / scale).round().clamp(-127, 127) * scale
    else:
        raise ValueError(mode)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _rms_norm(x, weight, eps):
    # Calcolata in FP32 e riportata al tipo d'origine, come nel modello di riferimento.
    n = x.float()
    n = n * torch.rsqrt(n.pow(2).mean(-1, keepdim=True) + eps)
    return weight * n.type_as(x)


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Stage:
    """Layer [start, end) del modello. `first` aggiunge embedding e scelta del
    token, `last` aggiunge la normalizzazione finale."""

    def __init__(self, model_dir, start, end, first=False, last=False, device="cpu", dtype="float32"):
        self.cfg = ModelConfig(model_dir)
        self.start, self.end, self.first, self.last = start, end, first, last
        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype)
        self.blocks = []
        self.embed = self.head = self.final_norm = None
        with safe_open(str(Path(model_dir) / WEIGHTS_FILE), framework="pt") as f:
            def get(name):
                return f.get_tensor(name).to(self.device, self.dtype)

            for i in range(start, end):
                p = f"model.layers.{i}."
                self.blocks.append({
                    "ln1": get(p + "input_layernorm.weight"),
                    "q_w": get(p + "self_attn.q_proj.weight"),
                    "q_b": get(p + "self_attn.q_proj.bias"),
                    "k_w": get(p + "self_attn.k_proj.weight"),
                    "k_b": get(p + "self_attn.k_proj.bias"),
                    "v_w": get(p + "self_attn.v_proj.weight"),
                    "v_b": get(p + "self_attn.v_proj.bias"),
                    "o_w": get(p + "self_attn.o_proj.weight"),
                    "ln2": get(p + "post_attention_layernorm.weight"),
                    "gate": get(p + "mlp.gate_proj.weight"),
                    "up": get(p + "mlp.up_proj.weight"),
                    "down": get(p + "mlp.down_proj.weight"),
                })
            if first:
                self.embed = get("model.embed_tokens.weight")
                # Nei modelli usati qui la proiezione finale riusa la matrice di embedding.
                self.head = get("lm_head.weight") if "lm_head.weight" in f.keys() else self.embed
            if last:
                self.final_norm = get("model.norm.weight")
        c = self.cfg
        self._inv_freq = 1.0 / (c.rope_theta ** (
            torch.arange(0, c.head_dim, 2, device=self.device).float() / c.head_dim))
        self._cache = {}  # sessione -> {"pos": int, "kv": [(k, v) per layer]}

    def n_params(self):
        n = sum(t.numel() for b in self.blocks for t in b.values())
        if self.embed is not None:
            n += self.embed.numel()
            if self.head is not self.embed:
                n += self.head.numel()
        if self.final_norm is not None:
            n += self.final_norm.numel()
        return n

    def open_sessions(self):
        return len(self._cache)

    def close(self, session):
        self._cache.pop(session, None)

    # --- solo primo stadio -------------------------------------------------
    def embed_tokens(self, token_ids):
        return F.embedding(torch.tensor([token_ids], dtype=torch.long, device=self.device), self.embed)

    def pick_token(self, h_last):
        logits = h_last[0, -1] @ self.head.T
        return int(torch.argmax(logits)), logits

    # --- tutti gli stadi ---------------------------------------------------
    @torch.no_grad()
    def forward(self, session, h):
        c = self.cfg
        state = self._cache.setdefault(session, {"pos": 0, "kv": [None] * len(self.blocks)})
        past, T = state["pos"], h.shape[1]
        pos = torch.arange(past, past + T, device=self.device).float()
        freqs = pos[:, None] * self._inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(h.dtype), emb.sin().to(h.dtype)
        mask = None
        if T > 1:  # ogni posizione vede solo se stessa e le precedenti
            mask = (torch.arange(past + T, device=self.device)[None, :]
                    <= (past + torch.arange(T, device=self.device))[:, None])
        for i, b in enumerate(self.blocks):
            x = _rms_norm(h, b["ln1"], c.eps)
            q = F.linear(x, b["q_w"], b["q_b"]).view(1, T, c.heads, c.head_dim).transpose(1, 2)
            k = F.linear(x, b["k_w"], b["k_b"]).view(1, T, c.kv_heads, c.head_dim).transpose(1, 2)
            v = F.linear(x, b["v_w"], b["v_b"]).view(1, T, c.kv_heads, c.head_dim).transpose(1, 2)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            if state["kv"][i] is not None:
                k = torch.cat((state["kv"][i][0], k), dim=2)
                v = torch.cat((state["kv"][i][1], v), dim=2)
            state["kv"][i] = (k, v)
            rep = c.heads // c.kv_heads
            a = F.scaled_dot_product_attention(
                q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), attn_mask=mask)
            a = a.transpose(1, 2).reshape(1, T, c.hidden)
            h = h + F.linear(a, b["o_w"])
            x = _rms_norm(h, b["ln2"], c.eps)
            h = h + F.linear(F.silu(F.linear(x, b["gate"])) * F.linear(x, b["up"]), b["down"])
        state["pos"] = past + T
        if self.last:
            # Serve solo l'ultima posizione per scegliere il token successivo.
            h = _rms_norm(h[:, -1:, :], self.final_norm, c.eps)
        return h
