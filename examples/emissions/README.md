# Johanneberg emission scenarios

These inputs use **assumed test rates**, not measured emissions. Point/road rates,
kernel widths and release heights are explicit numerical-scenario assumptions.

The point position is inside the saved Johanneberg fluid geometry. The road is
one 59.6 m OpenStreetMap segment of Lindströmsgatan, way 1081728827. Its XY
centreline comes from OpenStreetMap contributors, licensed ODbL:
https://www.openstreetmap.org/way/1081728827.
Release elevations were assigned from the higher of the two tested terrain
surfaces plus an assumed 2 m height and interpolated along the segment. Sampling
at spacing at most 2 m verified the segment lies in both saved fluid meshes.
This is a partial road segment, with an assumed constant emission rate.

The mesh/source metadata in the saved validation evidence identifies the exact
geometry. Updated live terrain or footprints can invalidate a release position;
the workflow checks that positions are in fluid and raises rather than moving
them. See docs/dispersion-emissions.md for the input format and assumptions.
