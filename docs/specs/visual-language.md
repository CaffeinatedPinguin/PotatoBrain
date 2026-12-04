# Visual language

This file owns the colors, icons and drawing rules for everything the owner looks at: lessons,
the brain view, the lab, the chronicle and the charts. The owner learns visually, so a picture
or animation comes first and text only labels it.

## Colors

| Meaning | Light | Dark | Use |
|---|---|---|---|
| Input | `#2563eb` | `#60a5fa` | input neurons, input values, arrows from inputs |
| Positive weight | `#16a34a` | `#4ade80` | edges and numbers above zero |
| Negative weight | `#dc2626` | `#f87171` | edges and numbers below zero |
| Bias | `#6b7280` | `#9ca3af` | bias nodes and values |
| PRACUJ | `#d97706` | `#fbbf24` | the work action everywhere |
| ODPOCZYWAJ | `#7c3aed` | `#a78bfa` | the rest action everywhere |
| JEDZ | `#0d9488` | `#2dd4bf` | the eat action everywhere |
| Reward | `#16a34a` | `#4ade80` | green flash after a positive reward |
| Punishment | `#dc2626` | `#f87171` | red flash after a negative reward |

## Icons

| Thing | Icon |
|---|---|
| głód | 🍞 |
| zmęczenie | 💤 |
| strach | 😨 |
| burza | ⛈️ |
| piorun | ⚡ |
| PRACUJ | 🌾 |
| ODPOCZYWAJ | 🏠 |
| JEDZ | 🥣 |

## Drawing rules

- Edge thickness is proportional to the absolute weight; its color is the weight's sign.
- A neuron's fill brightness is its value (input level or action probability).
- Probabilities are bars, never bare percentages; the number sits on the bar.
- A changed weight pulses once after a tick; the old value stays visible as a faint ghost edge.
- Every calculation shown step by step keeps the same left-to-right order: inputs, products,
  sum with bias, softmax, chosen action, reward, weight change.
- SVG pictures in `docs/learn/img/` have an explicit white background so they read in dark viewers.
