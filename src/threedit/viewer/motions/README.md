# Motions

A rigged character sheet's page carries this library. `tests/fixtures/make_motions.py` writes both files. The format is described at the top of that script.

- `poses.json`: Wave, Hands on hips, Look back, Contrapposto. Hand-made, in the script.
- `clips.json`: Walk and Stand, from motion capture. Root motion is removed, the clips are resampled to 30 fps, and each loops with its end eased into its start.

## Sources

| Clip | Source | Take |
| --- | --- | --- |
| Walk | CMU Graphics Lab Motion Capture Database | subject 2, trial 1 ("walk") |
| Stand | CMU Graphics Lab Motion Capture Database | subject 77, trial 2 ("standing") |

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

CMU places no restrictions on the data's use, research or commercial. The clips come from Bruce Hahne's BVH conversion, which adds no restrictions of its own. It is mirrored at https://github.com/una-dinosauria/cmu-mocap.

## Regenerate

```bash
mkdir -p /tmp/cmu && cd /tmp/cmu
curl -fLO https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/002/02_01.bvh
curl -fLO https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/077/77_02.bvh
cd - && uv run python tests/fixtures/make_motions.py /tmp/cmu
```
