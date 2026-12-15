"""Stream-X pilot: delayed-credit mechanism, controls, isolation, determinism and refusal."""

from __future__ import annotations

import contextlib
import io
import json
import math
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


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class StreamReferenceTest(unittest.TestCase):
    """Fixed-transition parity with the authors' Stream-AC/ObGD code (see doc for differences)."""

    @staticmethod
    def _ref_obgd_class():
        class RefObGD(torch.optim.Optimizer):
            # optim.py from github.com/mohmdelsayed/streaming-drl (verbatim step math).
            def __init__(self, params, lr=1.0, gamma=0.99, lamda=0.8, kappa=2.0):
                super().__init__(params, dict(lr=lr, gamma=gamma, lamda=lamda, kappa=kappa))

            def step(self, delta, reset=False):
                z_sum = 0.0
                for group in self.param_groups:
                    for p in group["params"]:
                        state = self.state[p]
                        if len(state) == 0:
                            state["eligibility_trace"] = torch.zeros_like(p.data)
                        e = state["eligibility_trace"]
                        e.mul_(group["gamma"] * group["lamda"]).add_(p.grad, alpha=1.0)
                        z_sum += e.abs().sum().item()
                delta_bar = max(abs(delta), 1.0)
                dot_product = delta_bar * z_sum * group["lr"] * group["kappa"]
                step_size = group["lr"] / dot_product if dot_product > 1 else group["lr"]
                for group in self.param_groups:
                    for p in group["params"]:
                        state = self.state[p]
                        e = state["eligibility_trace"]
                        p.data.add_(delta * e, alpha=-step_size)
                        if reset:
                            e.zero_()
        return RefObGD

    @classmethod
    def _ref_agent(cls, source, lamda):
        RefObGD = cls._ref_obgd_class()

        class RefNet(torch.nn.Module):
            def __init__(self, outputs, src):
                super().__init__()
                self.fc_layer = torch.nn.Linear(6, 32)
                self.hidden_layer = torch.nn.Linear(32, 32)
                self.head = torch.nn.Linear(32, outputs)
                with torch.no_grad():
                    self.fc_layer.weight.copy_(src.fc1.weight)
                    self.fc_layer.bias.copy_(src.fc1.bias)
                    self.hidden_layer.weight.copy_(src.fc2.weight)
                    self.hidden_layer.bias.copy_(src.fc2.bias)
                    self.head.weight.copy_(src.out.weight)
                    self.head.bias.copy_(src.out.bias)

            def forward(self, x):
                import torch.nn.functional as F
                x = self.fc_layer(x)
                x = F.layer_norm(x, x.size())
                x = F.leaky_relu(x)
                x = self.hidden_layer(x)
                x = F.layer_norm(x, x.size())
                x = F.leaky_relu(x)
                return self.head(x)

        class RefStreamAC:
            def __init__(self):
                self.gamma = 0.99
                self.policy_net = RefNet(4, source.actor)
                self.value_net = RefNet(1, source.critic)
                self.optimizer_policy = RefObGD(
                    self.policy_net.parameters(), lr=1.0, gamma=0.99, lamda=lamda, kappa=3.0)
                self.optimizer_value = RefObGD(
                    self.value_net.parameters(), lr=1.0, gamma=0.99, lamda=lamda, kappa=2.0)

            def pi(self, x):
                import torch.nn.functional as F
                return F.softmax(self.policy_net(x), dim=-1)

            def v(self, x):
                return self.value_net(x)

            def update_params(self, s, a, r, s_prime, done, entropy_coeff):
                done_mask = 0 if done else 1
                s = torch.tensor(np.array(s), dtype=torch.float)
                a = torch.tensor(np.array(a))
                r = torch.tensor(np.array(r))
                s_prime = torch.tensor(np.array(s_prime), dtype=torch.float)
                done_mask = torch.tensor(np.array(done_mask), dtype=torch.float)
                v_s, v_prime = self.v(s), self.v(s_prime)
                td_target = r + self.gamma * v_prime * done_mask
                delta = td_target - v_s
                probs = self.pi(s)
                dist = torch.distributions.Categorical(probs=probs)
                log_prob_pi = -(dist.log_prob(a)).sum()
                value_output = -v_s
                entropy_pi = -entropy_coeff * dist.entropy().sum() * torch.sign(delta).item()
                self.optimizer_value.zero_grad()
                self.optimizer_policy.zero_grad()
                value_output.backward()
                (log_prob_pi + entropy_pi).backward()
                self.optimizer_policy.step(delta.item(), reset=done)
                self.optimizer_value.step(delta.item(), reset=done)

        return RefStreamAC()

    def test_fixed_transitions_match_reference_updates_and_traces(self) -> None:
        for lamda in (0.8, 0.0, 0.95):
            ours = stream_x.StreamAC(seed=3, lamda=lamda)
            ref = self._ref_agent(ours, lamda)
            s0 = np.array([1, 0, 0, 0, 0, 0], dtype=np.float32)
            s1 = np.array([0, 1, 0, 0, 0, 0], dtype=np.float32)
            zeros = np.zeros(6, dtype=np.float32)
            transitions = [
                (s0, 2, 0.0, s0, False),
                (s0, 1, 0.0, s0, False),
                (s0, 3, 1.0, zeros, True),
                (s1, 0, 0.0, s1, False),
                (s1, 1, 0.0, s1, False),
            ]
            pairs = [
                (ours.actor.fc1.weight, ref.policy_net.fc_layer.weight),
                (ours.actor.fc2.weight, ref.policy_net.hidden_layer.weight),
                (ours.actor.out.weight, ref.policy_net.head.weight),
                (ours.critic.fc1.weight, ref.value_net.fc_layer.weight),
                (ours.critic.fc2.weight, ref.value_net.hidden_layer.weight),
                (ours.critic.out.weight, ref.value_net.head.weight),
            ]
            for step_index, (s, a, r, s_prime, done) in enumerate(transitions):
                ours.update_params(s, a, r, s_prime, done, entropy_coeff=0.01)
                ref.update_params(s, a, r, s_prime, done, 0.01)
                if done:
                    continue
                for left, right in pairs:
                    torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-4)
                for left_opt, right_opt in (
                    (ours.actor_optimizer, ref.optimizer_policy),
                    (ours.critic_optimizer, ref.optimizer_value),
                ):
                    left_traces = [st["eligibility_trace"] for st in left_opt.state.values()]
                    right_traces = [st["eligibility_trace"] for st in right_opt.state.values()]
                    self.assertEqual(len(left_traces), len(right_traces))
                    self.assertGreater(sum(float(t.abs().sum()) for t in left_traces), 0.0)
                    for left_trace, right_trace in zip(left_traces, right_traces):
                        torch.testing.assert_close(
                            left_trace, right_trace, rtol=1e-5, atol=1e-4)

    def test_stream_step_matches_sample_then_update_params(self) -> None:
        observation = np.array([1, 0, 0, 0, 0, 0], dtype=np.float32)
        zeros = np.zeros(6, dtype=np.float32)
        for lamda in (0.0, 0.8):
            fast = stream_x.StreamAC(seed=5, lamda=lamda)
            slow = stream_x.StreamAC(seed=5, lamda=lamda)
            gen_fast = torch.Generator().manual_seed(2)
            gen_slow = torch.Generator().manual_seed(2)
            for reward, done, s_prime in ((0.0, False, observation), (1.0, True, zeros)):
                action_fast, _, _, _ = fast.step(
                    observation, s_prime, reward, done, gen_fast)
                action_slow = slow.sample(observation, gen_slow)
                self.assertEqual(action_fast, action_slow)
                slow.update_params(observation, action_slow, reward, s_prime, done)
            for p_fast, p_slow in zip(fast.parameters(), slow.parameters()):
                torch.testing.assert_close(p_fast, p_slow, rtol=1e-4, atol=1e-4)
            for opt_fast, opt_slow in (
                (fast.actor_optimizer, slow.actor_optimizer),
                (fast.critic_optimizer, slow.critic_optimizer),
            ):
                left = [st["eligibility_trace"] for st in opt_fast.state.values()]
                right = [st["eligibility_trace"] for st in opt_slow.state.values()]
                for left_trace, right_trace in zip(left, right):
                    torch.testing.assert_close(
                        left_trace, right_trace, rtol=1e-4, atol=1e-4)

    def test_sparse_init_difference_is_the_documented_input_cap(self) -> None:
        def ref_sparse(shape, seed, sparsity=0.9):
            gen = torch.Generator().manual_seed(seed)
            weight = torch.empty(shape)
            _, fan_in = shape
            bound = math.sqrt(1.0 / fan_in)
            weight.uniform_(-bound, bound, generator=gen)
            zeros = math.ceil(sparsity * fan_in)
            for row in range(shape[0]):
                weight[row, torch.randperm(fan_in, generator=gen)[:zeros]] = 0.0
            return weight

        linear = torch.nn.Linear(6, 4)
        stream_x._sparse_init(linear, torch.Generator().manual_seed(7))
        ref = ref_sparse((4, 6), 7)
        self.assertTrue(torch.all(ref == 0))
        self.assertEqual(int((linear.weight != 0).sum(1).min()), 1)
        hidden = torch.nn.Linear(32, 4)
        stream_x._sparse_init(hidden, torch.Generator().manual_seed(9))
        self.assertTrue(torch.equal(hidden.weight, ref_sparse((4, 32), 9)))

    def test_lamda_controls_eligibility_trace_decay_and_reset(self) -> None:
        def trace_after(lamda):
            param = torch.nn.Parameter(torch.zeros(1))
            opt = stream_x.ObGD([param], lr=1.0, gamma=0.99, lamda=lamda, kappa=2.0)
            for _ in range(3):
                param.grad = torch.ones(1)
                opt.step(0.0)
            return float(opt.state[param]["eligibility_trace"].item())

        low, mid, high = trace_after(0.0), trace_after(0.8), trace_after(0.95)
        self.assertAlmostEqual(low, 1.0, places=6)
        self.assertGreater(mid, low)
        self.assertGreater(high, mid)
        param = torch.nn.Parameter(torch.zeros(1))
        opt = stream_x.ObGD([param], gamma=0.99, lamda=0.8)
        param.grad = torch.ones(1)
        opt.step(0.0, reset=True)
        self.assertEqual(float(opt.state[param]["eligibility_trace"].abs().sum()), 0.0)

    def test_ff_adam_update_moves_probability_and_value(self) -> None:
        agent = stream_x.StreamAC(seed=0)
        with torch.no_grad():
            agent.critic.out.weight.zero_()
            agent.critic.out.bias.zero_()
        optimizer = torch.optim.Adam(
            list(agent.actor.parameters()) + list(agent.critic.parameters()), lr=0.01)
        observation = np.array([1, 0, 0, 0, 0, 0], dtype=np.float32)
        x = observation.reshape(1, 1, 6)
        with torch.no_grad():
            before = float(torch.softmax(agent.actor(stream_x._sample(observation)), -1)[0, 2])
            value_before = float(agent.critic(stream_x._sample(observation)).reshape(()))
        stream_x._ff_update(agent, optimizer, x, np.array([[2]]), np.array([1.0]))
        with torch.no_grad():
            after = float(torch.softmax(agent.actor(stream_x._sample(observation)), -1)[0, 2])
            value_after = float(agent.critic(stream_x._sample(observation)).reshape(()))
        self.assertGreater(after, before)
        self.assertGreater(value_after, value_before)

    def test_gru_obgd_trace_persists_and_resets_on_done(self) -> None:
        agent = stream_x.GRUStreamAC(seed=1, lamda=0.8)
        obs = np.array([1, 0, 0, 0, 0, 0], dtype=np.float32)
        zeros = np.zeros(6, dtype=np.float32)
        gen = torch.Generator().manual_seed(0)
        agent.step(obs, obs, 0.0, False, gen)
        traces = [st["eligibility_trace"] for st in agent.optimizer.state.values()
                  if "eligibility_trace" in st]
        self.assertTrue(any(float(t.abs().sum()) > 0 for t in traces))
        agent.step(obs, zeros, 1.0, True, gen)
        for t in traces:
            self.assertEqual(float(t.abs().sum()), 0.0)
        self.assertEqual(float(agent.hidden.abs().sum()), 0.0)

    def test_new_arms_rows_and_x2_configs(self) -> None:
        for arm in ("ff_adam", "gru_obgd"):
            args = stream_x._parser().parse_args([
                "--split", "val", "--arm", arm, "--seed", "0", "--episodes", "4",
                "--eval-every", "2", "--val-episodes", "4", "--delay", "1",
                "--lamda", "0.8", "--worker",
            ])
            row = stream_x._arm_row(args, arm, 0)
            self.assertEqual(row["replays"], 0)
            if arm == "ff_adam":
                self.assertEqual((row["episodes"], row["env_steps"], row["updates"]),
                                 (4, 8, 1))
                self.assertEqual(row["params"], 2725)
                self.assertEqual(row["trace_entries"], 0)
            else:
                self.assertEqual((row["episodes"], row["env_steps"], row["updates"]),
                                 (4, 8, 8))
                self.assertGreater(row["params"], 0)
                self.assertEqual(row["trace_entries"], row["params"])
        configs = stream_x._x2_configs(51200)
        stream_configs = {(c["delay"], c["lamda"], c["episodes"])
                          for c in configs if c["arm"] == "stream_x"}
        self.assertEqual({(d, lam) for d, lam, _ in stream_configs},
                         {(15, 0.0), (15, 0.95), (5, 0.8)})
        for delay, _, episodes in stream_configs:
            self.assertLessEqual(episodes * (delay + 1), 51200)
        self.assertTrue({"ff_adam", "gru_obgd", "ours_rl", "simple_tabular"} <=
                        {c["arm"] for c in configs})
        with contextlib.redirect_stderr(io.StringIO()):
            code = stream_x.main(["--suite", "x2", "--split", "test", "--budget-steps", "16"])
        self.assertNotEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
