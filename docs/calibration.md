# Calibrating an arm

Calibration finds, for each joint, the tick at the sim's 0, the direction, and
the two end stops. You move the arm by hand. Motors stay unpowered, except in `touch`.

## Try it in the sim first

    python try_calibration_in_sim.py --view

## On the real arm

Install the new dependency with `pip install pyserial`. Close the Feetech
dashboard and any LeRobot script, because only one program can use the port.

1. `python calibrate.py record`: hold the zero pose, then move each joint to its
   positive end and its negative end. For two of the ends it tells you to fold
   another joint first, or the gripper hits the table. Saves `config/arm1_calibration.json`.
2. `python calibrate.py mirror`: shows the real arm's pose live in the sim. Move
   each joint by hand. If the sim moves the other way, that joint's ends were
   swapped, so record again.
3. `python calibrate.py check`: run it at every power-up.

![The zero pose, and each joint's positive direction](calibration_poses.png)

## When record says to use --center

Ticks jump from 4095 to 0 once per turn. If a joint crosses that point, run
`python calibrate.py record --center`. It changes the homing offset and position
limits stored in all six motors, so LeRobot's calibration for that arm, and any
script that uses it, stops being valid.

## What check can't see

`check` catches a swapped motor, a changed offset and an impossible angle. A
joint that slipped but still reads inside its range passes. Look at `mirror`, or
touch a stop.

## touch: the one command that powers a motor

`python calibrate.py touch wrist_flex +` pushes one joint gently into a stop and
says how far the stop is from where it was recorded. It refuses to run while any
`[touch]` value in the config is blank. It doesn't go through the safety module,
which doesn't exist yet.

- Move the joint by hand to within 30 degrees of the stop first.
- Hold the rest of the arm, clear of the table. The joint goes limp at the end.
- Low torque may not hold the shoulder up with the arm stretched out. Fold it.
- It opens the motor's own position limit by up to 10 degrees past the stop, then
  restores it. If the bus fails in between, the wider limit stays: run
  `record --center`, or set it again in the Feetech dashboard.
