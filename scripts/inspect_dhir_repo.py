from __future__ import annotations

import json
import re
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

RID = "zenteiq-ai/Dhir-2B"

api = HfApi()
info = api.model_info(RID, files_metadata=True)
rev = info.sha

print("model:", RID)
print("sha:", rev)
print("gated:", info.gated, "| pipeline:", info.pipeline_tag)
print("licence tags:", [t for t in (info.tags or []) if t.startswith("license:")])
print("files:")
for sibling in info.siblings or []:
    print(" ", sibling.rfilename)

cfg_path = hf_hub_download(RID, "config.json", revision=rev)
cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
print("\nconfig auto_map:", cfg.get("auto_map"))
print("config architectures:", cfg.get("architectures"))
print("config model_type:", cfg.get("model_type"))
print("config transformers_version:", cfg.get("transformers_version"))

license_names = [
    sibling.rfilename
    for sibling in (info.siblings or [])
    if "licen" in sibling.rfilename.lower()
]
print("\nlicence files:", license_names)
for name in license_names:
    text = Path(hf_hub_download(RID, name, revision=rev)).read_text(
        encoding="utf-8", errors="replace"
    )
    print(f"--- {name} (first 25 lines) ---")
    for line in text.splitlines()[:25]:
        print(" ", line[:200])

for name in ("configuration_dhir.py", "modeling_dhir.py"):
    text = Path(hf_hub_download(RID, name, revision=rev)).read_text(
        encoding="utf-8", errors="replace"
    )
    lines = text.splitlines()
    print("\n" + "=" * 96)
    print(name, f"({len(lines)} lines)")

    print("top-level imports / classes:")
    for i, line in enumerate(lines, 1):
        if re.match(r"^(import |from |class |def |@dataclass)", line):
            print(f"  {i:4d}: {line[:220]}")

    print("LoRA target-module occurrences:")
    for token in (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "qkv_proj",
        "lm_head",
    ):
        hits = [i for i, line in enumerate(lines, 1) if token in line]
        print(f"  {token:10s}: {len(hits):3d} hits {hits[:6]}")

    print("support / architecture tokens:")
    for token in (
        "PreTrainedModel",
        "GenerationMixin",
        "gradient_checkpointing",
        "supports_gradient_checkpointing",
        "nn.Linear",
        "bfloat16",
    ):
        hits = [i for i, line in enumerate(lines, 1) if token in line]
        print(f"  {token:28s}: {len(hits):3d} hits {hits[:6]}")

    suspicious = (
        "subprocess",
        "os.system",
        "os.popen",
        "eval(",
        "exec(",
        "pickle",
        "torch.load",
        "requests",
        "urllib",
        "socket",
        "shutil",
        "__import__",
        "importlib",
    )
    print("suspicious-pattern scan (heuristic):")
    any_hit = False
    for token in suspicious:
        hits = [i for i, line in enumerate(lines, 1) if token in line]
        if hits:
            any_hit = True
            print(f"  {token!r}: lines {hits[:8]}")
            for i in hits[:3]:
                print(f"    {i:4d}: {lines[i - 1][:220]}")
    if not any_hit:
        print("  none of the scanned patterns found")

chat_lines = Path(
    hf_hub_download(RID, "chat_template.jinja", revision=rev)
).read_text(encoding="utf-8", errors="replace").splitlines()
print("\n" + "=" * 96)
print("chat_template.jinja", f"({len(chat_lines)} lines)")
for line in chat_lines[:45]:
    print(" ", line[:220])

readme = Path(hf_hub_download(RID, "README.md", revision=rev)).read_text(
    encoding="utf-8", errors="replace"
)
print("\nREADME licence mentions:")
for i, line in enumerate(readme.splitlines(), 1):
    if "licen" in line.lower():
        print(f"  {i:4d}: {line[:240]}")