"""Multi-drone thermal search: a probability map of where a lost person is, drones that search it,
and alarms keyed to places on the ground.

Design rule (kept in code, not just in the README): the system searches for places, never follows
people. There is no appearance re-identification, tracks live only inside one drone's video to steady
boxes, alarms are keyed to map positions, and no drone is ever given a moving target to follow. A
confirmed place is handed to a human team and the drones keep searching.
"""
