"""
Generate the SUMO scenarios of Sec. 5 (Table 13 of the paper).

  python sim/make_scenarios.py --out sim/scenarios

Each scenario is a straight one-directional freeway segment with N lanes. Two traffic regimes
(medium / dense) are produced per scenario through different inflow rates. Vehicle types:
  car_slow : maxSpeed 25 m/s   (background, LC2013)
  car_fast : maxSpeed = scenario speed, the vehicles that the evaluated policy controls
Background vehicles always use SUMO's LC2013. Controlled vehicles get their lane-change mode set
by the runner (sim/closed_loop.py).
"""
import os
import argparse

SCENARIOS = {
    # name      lanes  speed(m/s)  length(m)
    "highd":  dict(lanes=3, speed=35.0, length=1000.0),
    "us101":  dict(lanes=4, speed=30.0, length=1000.0),
    "i80":    dict(lanes=5, speed=30.0, length=1000.0),
}
REGIMES = {
    # vehicles per hour per lane (slow + fast), fast share
    "medium":    dict(vph_per_lane=900, fast_share=0.35),
    "dense":     dict(vph_per_lane=1500, fast_share=0.35),
}
LANE_WIDTH = 3.7
FLOW_END = 600          # s, inflow period
SIM_END = 800           # s, lets the last vehicles leave


def net_xml(name, lanes, speed, length):
    lane_elems = []
    shapes = []
    for i in range(lanes):
        y = LANE_WIDTH * (i + 0.5)
        lane_elems.append(f'        <lane id="{name}_{i}" index="{i}" speed="{speed:.2f}" length="{length:.1f}" '
                          f'width="{LANE_WIDTH}" shape="0.00,{y:.2f} {length:.2f},{y:.2f}"/>')
    y_top = LANE_WIDTH * lanes
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<net version="1.16" junctionCornerDetail="5" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
     xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/net_file.xsd">
    <location netOffset="0.00,0.00" convBoundary="0.00,0.00,{length:.2f},{y_top:.2f}" origBoundary="0.00,0.00,{length:.2f},{y_top:.2f}" projParameter="!"/>
    <edge id="{name}" from="n0" to="n1" priority="1">
{chr(10).join(lane_elems)}
    </edge>
    <junction id="n0" type="dead_end" x="0.00" y="0.00" incLanes="" intLanes="" shape="0.00,{y_top:.2f} 0.00,0.00"/>
    <junction id="n1" type="dead_end" x="{length:.2f}" y="0.00" incLanes="{' '.join(f'{name}_{i}' for i in range(lanes))}" intLanes="" shape="{length:.2f},0.00 {length:.2f},{y_top:.2f}"/>
</net>
'''


CF = dict(tau=1.0, sigma=0.5, action_step=0.1, min_gap=2.5, speed_dev=0.08)   # car-following parameters (calibrated, see sim/calibrate_cf.py)


def rou_xml(name, lanes, speed, regime, cf=None):
    cf = {**CF, **(cf or {})}
    r = REGIMES[regime]
    vph = r["vph_per_lane"] * lanes
    vph_fast = int(round(vph * r["fast_share"]))
    vph_slow = vph - vph_fast
    common = (f'vClass="passenger" decel="4.5" length="4.5" width="1.8" tau="{cf["tau"]}" sigma="{cf["sigma"]}" '
              f'minGap="{cf["min_gap"]}" actionStepLength="{cf["action_step"]}" '
              f'speedFactor="normc(1.0,{cf["speed_dev"]},0.7,1.3)" laneChangeModel="LC2013" lcKeepRight="0.3"')
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<routes>
    <vType id="car_slow" accel="2.0" maxSpeed="25.0" {common}/>
    <vType id="car_fast" accel="2.6" maxSpeed="{speed:.1f}" {common}/>
    <route id="r_main" edges="{name}"/>
    <flow id="flow_slow" type="car_slow" route="r_main" begin="0" end="{FLOW_END}" vehsPerHour="{vph_slow}"
          departLane="random" departSpeed="desired" departPos="base"/>
    <flow id="flow_fast" type="car_fast" route="r_main" begin="0" end="{FLOW_END}" vehsPerHour="{vph_fast}"
          departLane="random" departSpeed="desired" departPos="base"/>
</routes>
'''


def cfg_xml(net, rou):
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <input>
        <net-file value="{net}"/>
        <route-files value="{rou}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{SIM_END}"/>
        <step-length value="0.1"/>
    </time>
    <processing>
        <collision.action value="warn"/>
        <collision.check-junctions value="true"/>
        <lateral-resolution value="0"/>
    </processing>
    <report>
        <no-step-log value="true"/>
        <duration-log.disable value="true"/>
        <no-warnings value="true"/>
    </report>
</configuration>
'''


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sim/scenarios")
    ap.add_argument("--length", type=float, default=None, help="override segment length (m)")
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--action_step", type=float, default=None)
    ap.add_argument("--min_gap", type=float, default=None)
    ap.add_argument("--speed_dev", type=float, default=None)
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these scenario names")
    ap.add_argument("--regimes", nargs="*", default=None, help="restrict to these regimes")
    a = ap.parse_args()
    cf = {k: v for k, v in dict(tau=a.tau, sigma=a.sigma, action_step=a.action_step, min_gap=a.min_gap, speed_dev=a.speed_dev).items() if v is not None}
    os.makedirs(a.out, exist_ok=True)
    for name, sc in SCENARIOS.items():
        if a.only and name not in a.only:
            continue
        length = a.length or sc["length"]
        net = f"{name}.net.xml"
        with open(os.path.join(a.out, net), "w") as f:
            f.write(net_xml(name, sc["lanes"], sc["speed"], length))
        for regime in REGIMES:
            if a.regimes and regime not in a.regimes:
                continue
            rou = f"{name}_{regime}.rou.xml"
            cfg = f"{name}_{regime}.sumocfg"
            with open(os.path.join(a.out, rou), "w") as f:
                f.write(rou_xml(name, sc["lanes"], sc["speed"], regime, cf))
            with open(os.path.join(a.out, cfg), "w") as f:
                f.write(cfg_xml(net, rou))
            print("wrote", os.path.join(a.out, cfg))
