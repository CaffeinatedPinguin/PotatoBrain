# 0002 — One model-agnostic, observation-only agent interface

- Status: accepted
- Date: 2026-12-07
- Evidence: design choice, approved by the owner on 2026-12-07 (issue #4)

## Context
Random, scripted, GRU, memory and planner agents must be comparable and replaceable.

## Decision
An agent gets an observation, returns an action and then receives reward and episode end. It never
receives environment state, seeds or split names. The best-possible reference is itself an
observation-only agent wherever the task allows it.

## Alternatives
Model-specific training loops per environment; privileged oracles as the only upper bound.

## Consequences
Training that needs more than this (supervised labels, replay) lives in the trainer, not in the
agent interface.
