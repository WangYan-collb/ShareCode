# Lane-Reduction Scenario

This folder contains the paper Scenario 2 SUMO setup:

- upstream control zone: four mainline lanes, 1900 m;
- bottleneck: temporary one-lane closure, three open lanes, 296 m;
- downstream recovery section: four lanes, 800 m.

The checked-in `lane_reduction.net.xml` is a straight motorway network using
the same edge IDs as the training environment: `E1 E4 E6`.

If you want SUMO to regenerate the network from the plain XML source files on
Windows, run this command from this folder:

```bat
"%SUMO_HOME%\bin\netconvert.exe" -c lane_reduction.netccfg
```

`lane_reduction.rou.xml` is overwritten automatically by
`SUMO_ENVIRONMENT/create_lane_reduction_flow.py` before an experiment starts.
