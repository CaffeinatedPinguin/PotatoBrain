// Map view: turns the world and its decisions into map units. Assigning slots (field / house /
// granary) lives in domain.ts; drawing and the 1.5 s move transition live in pixel.ts.

import { assignSlots, moveDurationMs, satisfactionOf } from "../domain.ts";
import type { MapUnit } from "../pixel.ts";
import { hairFor, renderMap } from "../pixel.ts";
import type { AppState } from "../store.ts";

export interface MapView {
  render(state: AppState): void;
}

export function createMapView(svg: SVGSVGElement, onSelect: (id: number) => void): MapView {
  return {
    render(state: AppState): void {
      const world = state.world;
      const moveMs = moveDurationMs(state.clock?.seconds_per_tick);
      if (world === null) {
        renderMap(svg, { units: [], granary: 0, storm: false, onSelect, moveMs });
        return;
      }

      const units: MapUnit[] = assignSlots(world.citizens, world.last_decisions).map((slot) => {
        const citizen = world.citizens.find((item) => item.id === slot.citizen);
        return {
          id: slot.citizen,
          name: citizen?.name ?? "?",
          action: slot.action,
          satisfaction: citizen === undefined ? 0 : satisfactionOf(citizen),
          x: slot.x,
          y: slot.y,
          selected: slot.citizen === state.selectedId,
          hair: hairFor(slot.citizen),
        };
      });

      renderMap(svg, {
        units,
        granary: world.granary,
        storm: world.storm_hours_left > 0,
        onSelect,
        moveMs,
      });
    },
  };
}
