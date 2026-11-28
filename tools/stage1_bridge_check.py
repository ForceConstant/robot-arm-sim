#!/usr/bin/env python3
"""Stage 1 read-only pre/post bridge snapshot for gripper-safety proof."""
import json, urllib.request, sys

BASE = 'http://192.168.1.167:8100/state'
d = json.load(urllib.request.urlopen(BASE, timeout=8))
j = d['joints']
print(json.dumps({'mode': d['mode'], 'armed': d['armed'], 'fault': d['fault'],
                  'estop': d['estop'], 'gripper': j['gripper'],
                  'joints': {k: round(v, 2) for k, v in j.items()}}, indent=1))
