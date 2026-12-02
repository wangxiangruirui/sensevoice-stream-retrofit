"""Short full-context teacher -> streaming student CTC distillation run."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_stream_lib as L


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def boundary_mask(batch, t, device):
    out = torch.zeros((len(batch["utt_ids"]), t), device=device)
    for i, words in enumerate(batch.get("words", [])):
        for word in words:
            end_ms = int(word[2] if isinstance(word, (list, tuple)) else word.get("end_ms", 0))
            frame = max(0, min(t - 1, int(end_ms // 60)))
            out[i, frame] = 1.0
    return out


def average_gradients(parameters, world):
    if world <= 1:
        return
    for parameter in parameters:
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad.div_(world)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init-weights", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--limit-train-utts", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--student-tier", type=int, default=5)
    ap.add_argument("--teacher-temperature-start", type=float, default=3.0)
    ap.add_argument("--teacher-temperature-end", type=float, default=2.0)
    ap.add_argument("--distill-weight", type=float, default=0.5)
    ap.add_argument("--spike-weight", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-5)
    args = ap.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    import yaml
    with open(args.config, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    out = Path(args.out_dir)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()
    init_sha = sha(args.init_weights)
    train_items = []
    for subset in cfg["data"]["train_subsets"]:
        train_items.extend(L.load_items(subset, cfg["data"]["json_dir"], cfg["data"].get("source", "auto")))
    if args.limit_train_utts:
        train_items = train_items[:args.limit_train_utts]
    train_items = train_items[rank::world]
    tok = L.SpTokenizer(os.path.join(cfg["model_dir"], "chn_jpn_yue_eng_ko_spectok.bpe.model"), os.path.join(cfg["model_dir"], "tokens.json"))
    fe = L.StreamingFrontend(os.path.join(cfg["model_dir"], "am.mvn"), dither=cfg["data"]["dither"])
    ds = L.LibriSpeechStreamDataset(train_items, tok, fe, [args.student_tier], seed=cfg["seed"], min_frames=cfg["data"]["min_frames"], max_frames=cfg["data"]["max_frames"], fixed_tier=args.student_tier, target_case=cfg["data"].get("target_case", "lower"))
    sampler = L.BucketBatchSampler([x["t_est"] for x in ds.items], args.batch_size, seed=cfg["seed"] + rank, epoch=0, drop_last=True)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=L.collate_stream, num_workers=cfg["data"]["num_workers"], pin_memory=True)
    student = L.build_stream_model(cfg["model_dir"], device="cpu", pos_offset=4, attention_mode="block_bidirectional", history_multiplier=3, verbose=False)
    teacher = L.build_stream_model(cfg["model_dir"], device="cpu", pos_offset=4, attention_mode="full", history_multiplier=3, verbose=False)
    checkpoint = torch.load(args.init_weights, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    state = {(key[7:] if key.startswith("module.") else key): value for key, value in state.items()}
    student.model.load_state_dict(state, strict=True)
    teacher.model.load_state_dict(state, strict=True)
    del checkpoint
    student.to(device)
    teacher.to(device)
    student.train()
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    trainable = [parameter for parameter in student.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    logs = []
    start = time.time()
    iterator = iter(loader)
    for step in range(1, args.max_steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        feats = batch["feats"].to(device, non_blocking=True)
        lens = batch["feat_lens"].to(device)
        blocks = batch["block_lens"].to(device)
        tiers = batch["tier_frames"].to(device)
        temperature = args.teacher_temperature_start + (args.teacher_temperature_end - args.teacher_temperature_start) * ((step - 1) / max(1, args.max_steps - 1))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            with torch.no_grad():
                teacher_out = teacher.forward_reference(feats, lens, blocks, tiers, with_ctc=True, attention_mode="full", execution="vectorized")
            student_out = student.forward_reference(feats, lens, blocks, tiers, with_ctc=True, attention_mode="block_bidirectional", history_multiplier=3, execution="vectorized")
            ctc_loss, _ = L.ctc_objective(student, student_out.ctc_logits, student_out.out_lens, batch["targets"].to(device), batch["target_lens"].to(device))
            teacher_prob = F.softmax(teacher_out.ctc_logits.float() / temperature, dim=-1)
            student_log_prob = F.log_softmax(student_out.ctc_logits.float() / temperature, dim=-1)
            kl = F.kl_div(student_log_prob, teacher_prob, reduction="none").sum(-1) * (temperature * temperature)
            valid = torch.arange(kl.shape[1], device=device)[None, :] < lens[:, None]
            weights = 1.0 + 2.0 * (1.0 - teacher_prob[..., 0]) + 2.0 * boundary_mask(batch, kl.shape[1], device)
            distill_loss = (kl * weights * valid).sum() / valid.sum().clamp_min(1)
            teacher_nonblank = 1.0 - teacher_prob[..., 0]
            early_target = torch.roll(teacher_nonblank, shifts=-1, dims=1)
            early_target[:, -1] = 0.0
            student_nonblank = 1.0 - F.softmax(student_out.ctc_logits.float() / temperature, dim=-1)[..., 0]
            spike_loss = ((student_nonblank - early_target).square() * (early_target + 0.05) * valid).sum() / valid.sum().clamp_min(1)
            loss = (1.0 - args.distill_weight) * ctc_loss + args.distill_weight * distill_loss + args.spike_weight * spike_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        average_gradients(trainable, world)
        torch.nn.utils.clip_grad_norm_(trainable, 5.0)
        optimizer.step()
        if rank == 0 and (step % 10 == 0 or step == 1):
            record = {"event": "step", "step": step, "loss": float(loss), "ctc_loss": float(ctc_loss), "distill_loss": float(distill_loss), "spike_loss": float(spike_loss), "temperature": temperature, "elapsed_s": time.time() - start}
            logs.append(record)
            print(json.dumps(record), flush=True)
    if rank == 0:
        payload = {"model": student.model.state_dict(), "global_step": args.max_steps, "config": cfg, "distill": {"teacher_attention_mode": "full", "student_attention_mode": "block_bidirectional", "history_multiplier": 3, "teacher_temperature_start": args.teacher_temperature_start, "teacher_temperature_end": args.teacher_temperature_end, "distill_weight": args.distill_weight, "spike_weight": args.spike_weight, "boundary_weight": 2.0, "nonblank_weight": 2.0, "world_size": world, "init_weights": os.path.abspath(args.init_weights), "init_weights_sha256": init_sha}}
        torch.save(payload, out / "last.pt")
        (out / "train_log.jsonl").write_text("\n".join(json.dumps(item) for item in logs) + "\n")
        (out / "config.snapshot.json").write_text(json.dumps(payload["distill"], indent=2))
        print(json.dumps({"status": "completed", "steps": args.max_steps, "out": str(out), "wall_s": time.time() - start, "world_size": world}))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
