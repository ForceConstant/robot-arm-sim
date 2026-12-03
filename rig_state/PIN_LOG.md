# Rig-state pin log

One line per deliberate re-pin: UTC time, file, old -> new hash prefix, reason.

2026-11-27T15:31:35Z  board.json  9928f25351 -> 434db96e8d  why: session board registration 2026-11-27 (18 views, median yaw -165.50, mat placed 10.2 deg from the frozen heading)
2026-12-01T23:16:34Z  live_config.json  8c8303a13b -> 449740d7b2  why: task47: home pose moved to the highest board-covering look_at pose (tip 110 mm, 7/32 markers)
2026-12-03T00:39:36Z  board.json  434db96e8d -> 0317e47857  why: task46: board.json now carries the measured 5.05 deg attitude (arm base is not square to the table)
