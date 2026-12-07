"""Print the tables of one LAB-005 pilot directory (standard library only)."""

import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
runs = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob("*/manifest.json"))}

print("# LAB-005 RL pilot\n\n## Learnability and time per run (one thread, one run at a time)\n")
print("| run | updates | target reached at | episodes to target | final val reward | env s | rollout s "
      "| update s | eval s | env steps/s | peak RSS MiB |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for name, m in runs.items():
    if not name.startswith("learn-"):
        continue
    target = "no" if m["target_reached_update"] is None else m["target_reached_update"]
    episodes = "-" if m["episodes_to_target"] is None else m["episodes_to_target"]
    print(
        f"| {name[6:]} | {m['updates_done']} | {target} "
        f"| {episodes} | {m['final_val_reward']:.3f} | {m['env_wall_s']:.1f} "
        f"| {m['rollout_wall_s']:.1f} | {m['update_wall_s']:.1f} | {m['eval_wall_s']:.1f} "
        f"| {m['env_steps_per_s']:.0f} | {m['peak_rss_kib'] / 1024:.0f} |"
    )

scaling = [m for name, m in runs.items() if name.startswith("scale-n")]
counts = sorted({m["updates_done"] for m in scaling})
updates = "/".join(str(count) for count in counts) if counts else "unknown"
print(
    f"\n## Parallel scaling (E2 delay 20, {updates} updates per training from manifests; "
    "wall s includes container start and evaluation)\n"
)
print("| parallel trainings | wall s incl. container start | total env steps | aggregate env steps/s "
      "| mean per-training env steps/s |")
print("|---|---|---|---|---|")
for line in (root / "scaling.txt").read_text(encoding="utf-8").split("\n"):
    if not line:
        continue
    count, wall = int(line.split()[0]), float(line.split()[1])
    group = [m for name, m in runs.items() if name.startswith(f"scale-n{count}-")]
    steps = sum(m["env_steps"] for m in group)
    mean = sum(m["env_steps_per_s"] for m in group) / len(group)
    print(f"| {count} | {wall:.1f} | {steps} | {steps / wall:.0f} | {mean:.0f} |")
