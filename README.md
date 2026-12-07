# Artificial Life Archipelago

A long-running, autonomous artificial-life simulation in which characters, strategies, tools,
communication and culture should arise without being programmed. It will run on one low-power
CPU-only machine.

[![ci](https://github.com/CaffeinatedPinguin/PotatoBrain/actions/workflows/ci.yml/badge.svg)](https://github.com/CaffeinatedPinguin/PotatoBrain/actions/workflows/ci.yml)
[![license](https://img.shields.io/github/license/CaffeinatedPinguin/PotatoBrain)](LICENSE)

The project starts with a small intelligence laboratory and grows only on experimental evidence.

- [Documentation index](docs/index.md)
- [Current backlog](docs/specs/backlog-m1.md)

## Run the laboratory

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13-slim python -m lab.run --agent scripted_memory --delay 5 --split val --episodes 100 --out lab/runs/run.json
```

## Support

Bug reports and feature requests: [open an issue](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/new/choose)
using a form. Pull requests from outside contributors are not accepted. Contributing: [CONTRIBUTING.md](CONTRIBUTING.md).

## Security

Report vulnerabilities privately. See [SECURITY.md](SECURITY.md). Do not open public issues for
security problems.

## License

[MIT](LICENSE) © CaffeinatedPinguin
