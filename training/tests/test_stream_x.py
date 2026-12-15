"""Stream-X pilot: delayed-credit mechanism, controls, isolation, determinism and refusal."""

from __future__ import annotations

import contextlib
import io
import json
import time
import unittest

import numpy as np

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False

if HAVE_TORCH:
    from training import stream_x


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class StreamMechanismTest(unittest.TestCase):
    def test_positive_update_moves_probability_to_the_chosen_action(self) -> None:
        agent = stream_x.StreamAC(seed=0)
        observation = np.array([1, 0, 0, 0, 0, 0], dtype=np.float32)
        with torch.no_grad():
            before = float(torch.softmax(agent.actor(stream_x._sample(observation)), -1)[0, 2])
        agent.update_params(observation, 2, 1.0, np.zeros(6, dtype=np.float32), True,
                            entropy_coeff=0.0)
        with torch.no_grad():
            after = float(torch.softmax(agent.actor(stream_x._sample(observation)), -1)[0, 2])
        self.assertGreater(after, before)
        self.assertGreater(agent.trace_entries(), 0)

    def test_trace_persists_between_steps_and_resets_on_done(self) -> None:
        agent = stream_x.StreamAC(seed=1)
        observation = np.array([0, 1, 0, 0, 0, 0], dtype=np.float32)
        agent.update_params(observation, 1, 0.0, observation, False, entropy_coeff=0.01)
        traces = [
            state["eligibility_trace"]
            for optimizer in (agent.actor_optimizer, agent.critic_optimizer)
            for state in optimizer.state.values()
            if "eligibility_trace" in state
        ]
        self.assertTrue(any(float(trace.abs().sum()) > 0 for trace in traces))
        agent.update_params(observation, 1, 1.0, np.zeros(6, dtype=np.float32), True,
                            entropy_coeff=0.01)
        for trace in traces:
            self.assertEqual(float(trace.abs().sum()), 0.0)

    def test_delayed_reward_credits_earlier_action_only_through_trace(self) -> None:
        observation = np.array([1, 0, 0, 0, 0, 0], dtype=np.float32)
        zeros = np.zeros(6, dtype=np.float32)

        def earlier_action_change(lamda: float) -> tuple[float, float]:
            agent = stream_x.StreamAC(seed=0, lamda=lamda)
            with torch.no_grad():
                probs = torch.softmax(agent.actor(stream_x._sample(observation)), -1)[0]
            first = int(probs.argmin())
            last = int(probs.argmax())
            if last == first:
                last = (first + 1) % 4
            agent.update_params(observation, first, 0.0, observation, False, entropy_coeff=0.0)
            with torch.no_grad():
                before = float(
                    torch.softmax(agent.actor(stream_x._sample(observation)), -1)[0, first]
                )
            agent.update_params(observation, last, 1.0, zeros, True, entropy_coeff=0.0)
            with torch.no_grad():
                after = float(
                    torch.softmax(agent.actor(stream_x._sample(observation)), -1)[0, first]
                )
            return before, after

        before, after = earlier_action_change(0.8)
        self.assertGreater(after, before)
        before_zero, after_zero = earlier_action_change(0.0)
        self.assertLess(after_zero, before_zero)


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class StreamPilotTest(unittest.TestCase):
    @staticmethod
    def _args() -> object:
        return stream_x._parser().parse_args([
            "--split", "val", "--task", "e2", "--episodes", "4",
            "--eval-every", "2", "--val-episodes", "4", "--seeds", "0", "--threads", "1",
        ])

    @staticmethod
    def _stable(manifest: dict) -> list:
        return [
            (
                row["agent"], row["seed"], row["episodes"], row["env_steps"],
                row["replays"], row["updates"], row["params"], row["trace_entries"],
                row["scripted"], row["privileged"],
                round(row["final_val_reward"], 12),
                tuple(
                    (point["episodes"], round(point["val_reward"], 12))
                    for point in row.get("curve", [])
                ),
            )
            for row in manifest["rows"]
        ]

    def test_tiny_run_at_default_delay_is_deterministic_and_isolated(self) -> None:
        first = stream_x._measure(self._args())
        second = stream_x._measure(self._args())
        self.assertEqual(self._stable(first), self._stable(second))
        rows = {row["agent"]: row for row in first["rows"]}
        self.assertEqual(set(rows), set(stream_x.ARMS))
        ticks = first["config"]["delay"] + 1
        self.assertEqual(first["config"]["delay"], 15)
        for row in rows.values():
            self.assertEqual(
                (row["episodes"], row["env_steps"], row["replays"]),
                (4, 4 * ticks, 0),
            )
            self.assertTrue(row["isolated"])
            self.assertGreaterEqual(row["train_cpu_s"], 0.0)
            self.assertGreaterEqual(row["eval_cpu_s"], 0.0)
            self.assertGreater(row["peak_rss_kib"], 0)
        self.assertEqual(len({row["pid"] for row in first["rows"]}), len(first["rows"]))
        self.assertEqual(rows["stream_x"]["updates"], 4 * ticks)
        self.assertEqual(rows["ours_rl"]["updates"], 1)
        self.assertEqual(rows["simple_tabular"]["updates"], 4)
        self.assertEqual(rows["scripted_ceiling"]["updates"], 0)
        self.assertGreater(rows["stream_x"]["trace_entries"], 0)
        self.assertEqual(rows["ours_rl"]["trace_entries"], 0)
        self.assertTrue(rows["scripted_ceiling"]["scripted"])
        self.assertFalse(rows["scripted_ceiling"]["privileged"])
        self.assertGreaterEqual(rows["scripted_ceiling"]["final_val_reward"], 0.99)

    def test_simple_tabular_learns_e2_at_nonzero_delay(self) -> None:
        args = stream_x._parser().parse_args([
            "--split", "val", "--task", "e2", "--delay", "5", "--episodes", "1000",
            "--eval-every", "1000", "--val-episodes", "128", "--seeds", "0", "--threads", "1",
        ])
        row = stream_x._reactive_row(args, "val", 0, scripted=False)
        self.assertGreater(row["final_val_reward"], 0.5)
        self.assertEqual(row["updates"], 1000)
        self.assertEqual(row["env_steps"], 1000 * 6)

    def test_reactive_train_cpu_excludes_final_validation(self) -> None:
        args = stream_x._parser().parse_args([
            "--split", "val", "--task", "e2", "--delay", "0", "--episodes", "2",
            "--eval-every", "2", "--val-episodes", "4", "--seeds", "0", "--threads", "1",
        ])
        original = stream_x.ScriptedReactive.greedy

        def slow_greedy(self, observation):
            end = time.process_time() + 0.05
            while time.process_time() < end:
                pass
            return original(self, observation)

        stream_x.ScriptedReactive.greedy = slow_greedy
        try:
            row = stream_x._reactive_row(args, "val", 0, scripted=True)
        finally:
            stream_x.ScriptedReactive.greedy = original
        self.assertGreater(row["eval_cpu_s"], 0.1)
        self.assertLess(row["train_cpu_s"], 0.1)

    def test_cli_emits_manifest_and_rejects_non_val(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = stream_x.main([
                "--split", "val", "--episodes", "2", "--eval-every", "2",
                "--val-episodes", "2", "--seeds", "0", "--delay", "1",
            ])
        self.assertEqual(code, 0)
        manifest = json.loads(output.getvalue())
        self.assertEqual(len(manifest["rows"]), 4)
        for split in ("test", "train"):
            with contextlib.redirect_stderr(io.StringIO()):
                code = stream_x.main([
                    "--split", split, "--episodes", "1", "--val-episodes", "1", "--seeds", "0",
                ])
            self.assertNotEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
