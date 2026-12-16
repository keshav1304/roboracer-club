I'd treat this as three separate problems: noticing an obstacle, deciding what to do about it, and a safety stop that works even when the first two fail. Here are the options for each, aimed at your setup (saved map, AMCL, a 30 Hz lidar, and a single raceline).

## 1. How do we know there's an obstacle?

**A. Compare the lidar to the saved map (best fit for your setup).**
- Use the AMCL pose to place each lidar point on the map.
- A point that lands in space the map says is free, more than about 15 cm from any wall, is something new.
- The editor already computes "distance to nearest wall" for the whole map. The pursuit node could compute the same thing once at startup, which makes this check cheap.
- To avoid false alarms, group nearby points into blobs, and only count a blob if it shows up in about 3 scans in a row.
- **Risk:** if localization drifts, walls look like obstacles. A margin of about 15 cm, and ignoring points near walls, handles most of that.

**B. Only care about what's on the line ahead.**
- Measure each new point's distance along the raceline and its sideways distance from it.
- It's a threat only if it's ahead of the car (within the next 2–3 m) and closer to the line than half the car's width plus a margin.
- Things far off the line don't matter, which removes most false alarms. This pairs naturally with A.

**C. Time-to-collision from the lidar alone, no map.**
- This is the standard emergency-braking check: for each beam, divide the distance by how fast that distance is shrinking.
- It doesn't depend on localization, so it still works when AMCL is wrong. That makes it the safety layer, not the planner.

## 2. What do we do about it?

| Option | How it works | Good | Bad |
|---|---|---|---|
| **Brake / stop** | Slow to zero before the obstacle | Simple, safe | You lose the race |
| **Follow the gap** | Ignore the raceline and steer toward the widest open space in the scan | No map or localization needed; handles anything | Forgets the racing line, can pick the wrong gap, can wobble, and needs a clean handoff back to pure pursuit |
| **Several pre-drawn lines** | Draw inside, middle and outside lines in the editor; pick the best clear one | Easy to reason about; each line checked offline | Only 2–3 choices; switching lines mid-corner is jerky |
| **Shift sideways from the line** (recommended) | Keep the one raceline, but each tick try sideways shifts (e.g. −0.4 to +0.4 m) that blend away from the line and back over 1–2 m; keep the cheapest one that doesn't hit anything | Smooth; still the racing line most of the time; pure pursuit tracks the shifted path unchanged | More code; the shift has to respect the minimum turn radius |
| **Nav2 planners** (already installed) | Hand control to Nav2's local planner | Already there | Heavy on the Orin, built for robots that go slow, and fights the raceline |
| **Follow, then pass** | For a *moving* obstacle: match its speed, pass on a straight | Real racing behavior | Needs to track the obstacle's speed across scans; a later stage |

**My recommendation is layers, not one choice:**

1. **Always on:** time-to-collision emergency brake (C). This is your seatbelt.
2. **Normal case:** pure pursuit on the raceline, plus sideways shifts when the map comparison (A + B) flags something on the line ahead.
3. **Fallback:** if no shift works, or localization looks bad (AMCL's uncertainty spikes), switch to follow the gap until things are clear and the car is back near the line.
4. **Last resort:** stop.

As a small state machine: `RACING → AVOIDING (shifted) → REJOINING → RACING`, with `GAP_FOLLOW` and `STOP` as escape routes. Add some delay before switching back so it doesn't flicker between modes.

## Things that will bite on this car

- **Narrow track and wide turns.** The car can't turn tighter than about 0.49 m radius, and your gaps are about 1–1.5 m wide. A 0.3 m sideways shift needs roughly a meter or more to blend in, so the planner should only offer shifts the car can actually drive.
- **The map editor already knows how much room there is.** Its clearance check can show, for each part of the line, how far left or right the car could move. That limits the shifts before the race even starts.
- **Ghost obstacles from localization.** Bad localization is the biggest source of false alarms. Gate the detection on AMCL's uncertainty, and ignore blobs that sit right on a wall.
- **Static versus moving.** A box that's always there should just go into the map (re-map, or draw the raceline around it). The live logic only needs to handle things that appear during a run.
- **Speed.** At 0.36 throttle, braking from full speed to a stop takes a while. Detection needs to look at least 2–3 m ahead, which matches your lookahead plus preview.

## Where to start

1. Build the **detector only** (A + B), with no reaction yet. Publish flagged blobs as red markers in Foxglove and drive around a box to check it's reliable, with no ghost obstacles.
2. Add the **time-to-collision brake**.
3. Then add the **sideways shift**, testing with a single box on a straight.

What kind of obstacles are you expecting: static boxes or cones, or other cars on the track? That decides whether the sideways shift is enough or you'll need follow-then-pass.