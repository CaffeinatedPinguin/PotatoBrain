# Roadmap

This file owns the order of the stages and the neural-network concept each stage teaches. Each
stage gets its own plan, lesson, owner-written function with tests, and lab view.

| Stage | What the world gains | What the owner learns |
|---|---|---|
| 1 Osada | hunger, fatigue, fear, storm with lightning; brain 4 inputs → 3 actions; an intelligence exam that only measures | neuron, weight, bias, softmax, reward, learning rate, exploration |
| 1b History | time slider, more charts, history of a single weight | how learning looks over time |
| 2 Hidden layer | more inputs (time of day, granary), a hidden layer with backpropagation; half the village keeps the old brain for comparison | activation (tanh), gradient, backpropagation, why a hidden layer helps |
| 2b Memory | context: last inputs and the hidden state of the previous hour (a simple recurrent network) | context, short-term memory, recurrence, how memory differs from weights |
| 3 Neighbours | sharing and quarrels, anger, trust, character traits | inputs from other agents, an environment that changes |
| 4 Leader | the village picks a leader with a separate brain that shares grain; revolt when anger beats fear | two networks, different rewards, reward design |
| 5 Generations | births with inherited, mutated weights; ageing and death | neuroevolution compared with learning during life |
| 6 Regions and hardware | several villages on a Pi or ESP32, talking over the network; a newspaper | distribution, memory limits |

Stage 1 is a micro settlement with an exam: no descendants and no hidden layer. Its exam measures
the villagers and never becomes part of the reward. Later stages add, in order: more senses, a
hidden layer, contacts between villagers, descendants and evolution, and hardware.
