# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-11-23
# Author:  Austin Beinder
# Usage:
#   - 2026-11-23: Generated this entire file: tests for soccer_env.py (goals end the game, red
#     possession doesn't, the chasing red, time-outs, team sizes, separate simulations) and for
#     Ball.goal_lanes.
#   - 2026-11-23: Tests for red_policy = "dribble" (red carries the ball into blue's goal, from the
#     middle and from near a sideline; other reds chase their own carrier; a loose ball is still
#     chased; unknown policies raise). (Austin Beinder)
#   - 2026-11-24: Tests for red_carry_speed_multiplier (a red carrier's speed; a red without the
#     ball keeps full speed). (Austin Beinder)
#   - 2026-11-28: Moved this AI citation out of the module docstring into a # block,
#     the team format; no behaviour change. (JC Stinson III)
#   - 2026-12-05: Tests for red_policy = "learned" (red's commands and kicks, blue's speed rules,
#     the checks on red's actions, reset's red_policy option); tests for fouls (the pusher, even
#     pushes, the carrier, the free kick, teammates, short contacts, no fouls against a scripted
#     red, free_kicks = "possession"). (Austin Beinder)
# ==============================================================================
"""Tests for soccer_env.py (goals end the game, red possession doesn't, the chasing
and the dribbling red, red_carry_speed_multiplier, time-outs, team sizes, separate
simulations) and for Ball.goal_lanes."""

### AI GENERATED
import os
import sys
import dataclasses
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from keep_away_env import KeepAwayConfig, KeepAwayEnv
from soccer_env import SoccerConfig, SoccerEnv
from teams import Team

# The training sizes: a 16 x 10 m field (x in [-8, 8]), 0.25 m players, 2 m/s blues, 12 physics
# steps per step(). Blue attacks the east goal (x = 8).
CONFIG = SoccerConfig(field_length=16.0, field_width=10.0, player_radius=0.25, blue_max_speed=2.0,
                      action_repeat=12)
FAR_RED = (-6.0, 4.0)  # out of the way of anything happening near the east goal
FAR_BLUE = (7.0, -4.5)  # out of the way of anything happening near the west goal


def play(env, action=(0.0, 0.0), kicks=None, max_steps=500):
    """Step with the same action (kicks on the first step only) until the game ends."""
    for _ in range(max_steps):
        result = env.step(action, kicks=kicks)
        kicks = None
        if result[2] or result[3]:
            return result
    raise AssertionError("game never ended")


class SoccerEnvTestCase(unittest.TestCase):
    config = CONFIG

    def setUp(self):
        self.env = SoccerEnv(self.config)

    def tearDown(self):
        self.env.close()


class TestReset(SoccerEnvTestCase):

    def test_builds_both_goals_with_blue_defending_west(self):
        self.env.reset(seed=0)
        self.assertEqual(len(self.env.field.goals), 2)
        self.assertEqual(self.env.blue_goal.spec.center, (-8.0, 0.0))
        self.assertEqual(self.env.red_goal.spec.center, (8.0, 0.0))

    def test_default_kickoff_layout(self):
        observation, info = self.env.reset(seed=0)
        self.assertAlmostEqual(self.env.blues[0].position[0], -2.0)
        self.assertAlmostEqual(self.env.reds[0].position[0], 2.0)
        self.assertTrue(np.allclose(self.env.ball.position[:2], [0.0, 0.0]))
        self.assertIsNone(self.env.ball.possession_player)
        self.assertEqual(info["winner"], Team.NONE)
        self.assertIsNone(info["goal"])
        self.assertEqual(len(observation["goals"]), 2)

    def test_red_ball_holder_starts_red_with_the_ball(self):
        self.env.reset(seed=0, options={"red_ball_holder": 0})
        self.assertIs(self.env.ball.possession_player, self.env.reds[0])

    def test_rejects_two_holders_and_unknown_options(self):
        with self.assertRaises(ValueError):
            self.env.reset(options={"ball_holder": 0, "red_ball_holder": 0})
        with self.assertRaises(ValueError):
            self.env.reset(options={"kickoff": True})

    def test_step_after_game_over_raises(self):
        self.env.reset(seed=0, options={"blue_position": (7.0, 0.0), "red_position": FAR_RED,
                                        "ball_holder": 0})
        play(self.env, action=(2.0, 0.0))
        with self.assertRaises(RuntimeError):
            self.env.step((0.0, 0.0))


class TestGoals(SoccerEnvTestCase):

    def test_blue_kick_into_reds_goal_wins(self):
        self.env.reset(seed=0, options={"blue_position": (4.0, 0.0), "red_position": FAR_RED,
                                        "ball_holder": 0})
        _, reward, terminated, truncated, info = play(self.env, kicks=[(6.0, 0.0)])
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(reward, 1.0)
        self.assertEqual(info["winner"], Team.BLUE)
        self.assertIs(info["goal"].scorer, self.env.blues[0])
        self.assertFalse(info["goal"].carried)
        self.assertEqual(info["score"][Team.BLUE], 1)

    def test_blue_carrying_the_ball_in_wins(self):
        self.env.reset(seed=0, options={"blue_position": (6.0, 0.0), "red_position": FAR_RED,
                                        "ball_holder": 0})
        _, reward, terminated, _, info = play(self.env, action=(2.0, 0.0))
        self.assertTrue(terminated)
        self.assertEqual(reward, 1.0)
        self.assertTrue(info["goal"].carried)

    def test_own_goal_loses(self):
        self.env.reset(seed=0, options={"blue_position": (-4.0, 0.0), "red_position": (6.0, 4.0),
                                        "ball_holder": 0})
        _, reward, terminated, _, info = play(self.env, kicks=[(-6.0, 0.0)])
        self.assertTrue(terminated)
        self.assertEqual(reward, -1.0)
        self.assertEqual(info["winner"], Team.RED)
        self.assertTrue(info["goal"].own_goal)

    def test_the_ball_is_in_the_goal_when_the_game_ends(self):
        self.env.reset(seed=0, options={"blue_position": (7.0, 0.0), "red_position": FAR_RED,
                                        "ball_holder": 0})
        play(self.env, action=(2.0, 0.0))
        self.assertTrue(self.env.red_goal.spec.ball_in(self.env.ball.position, self.env.ball.radius))

    def test_shot_from_the_mouth_goes_in_instead_of_rebounding(self):
        # Blue stands right at the goal line, so play_area alone would clamp the kick back onto it
        self.env.reset(seed=0, options={"blue_position": (7.7, 0.0), "red_position": FAR_RED,
                                        "ball_holder": 0})
        _, reward, terminated, _, info = self.env.step((0.0, 0.0), kicks=[(2.0, 0.0)])
        self.assertTrue(info["kicks"][0])
        self.assertTrue(terminated)
        self.assertEqual(reward, 1.0)

    def test_shot_beside_the_mouth_still_rebounds(self):
        self.env.reset(seed=0, options={"blue_position": (7.7, 3.0), "red_position": FAR_RED,
                                        "ball_holder": 0})
        _, _, terminated, _, _ = self.env.step((0.0, 0.0), kicks=[(2.0, 0.0)])
        self.assertFalse(terminated)
        self.assertIs(self.env.ball.possession_player, self.env.blues[0])


class TestPossessionAndRed(SoccerEnvTestCase):

    def test_red_taking_the_ball_doesnt_end_the_game(self):
        self.env.reset(seed=0, options={"blue_position": (0.0, 0.0), "red_position": (2.0, 0.0),
                                        "ball_holder": 0})
        for _ in range(60):
            _, reward, terminated, truncated, _ = self.env.step((0.0, 0.0))
            self.assertFalse(terminated or truncated)
            self.assertEqual(reward, 0.0)
        self.assertIs(self.env.ball.possession_player, self.env.reds[0])

    def test_red_with_the_ball_keeps_still(self):
        self.env.reset(seed=0, options={"blue_position": (-6.0, 4.0), "red_position": (2.0, 0.0),
                                        "red_ball_holder": 0})
        start = self.env.reds[0].position.copy()
        for _ in range(30):
            self.env.step((0.0, 0.0))
        self.assertIs(self.env.ball.possession_player, self.env.reds[0])
        self.assertLess(np.linalg.norm(self.env.reds[0].position[:2] - start[:2]), 0.05)

    def test_blue_can_take_the_ball_back_from_red(self):
        self.env.reset(seed=0, options={"blue_position": (0.0, 0.0), "red_position": (2.0, 0.0),
                                        "red_ball_holder": 0})
        for _ in range(60):
            self.env.step((2.0, 0.0))
            if self.env.ball.possession_player is self.env.blues[0]:
                break
        self.assertIs(self.env.ball.possession_player, self.env.blues[0])

    def test_red_chases_a_loose_ball(self):
        self.env.reset(seed=0, options={"blue_position": (-6.0, 4.0), "red_position": (4.0, 0.0),
                                        "ball_position": (0.0, 0.0)})
        self.env.step((0.0, 0.0))
        self.assertLess(self.env.reds[0].velocity[0], -1.0)

    def test_possession_changes_are_recorded(self):
        self.env.reset(seed=0, options={"blue_position": (0.0, 0.0), "red_position": (2.0, 0.0),
                                        "ball_holder": 0})
        events = []
        for _ in range(60):
            self.env.step((0.0, 0.0))
            events += self.env.possession_events
        self.assertTrue(any(new is self.env.reds[0] for _, _, new in events))


class TestTimeAndTeams(SoccerEnvTestCase):
    config = SoccerConfig(field_length=16.0, field_width=10.0, player_radius=0.25,
                          blue_max_speed=2.0, action_repeat=12, max_game_time=1.0)

    def test_time_out_is_a_draw(self):
        self.env.reset(seed=0, options={"blue_position": (-6.0, 4.0), "red_position": (6.0, 4.0),
                                        "ball_position": (0.0, -4.0)})
        _, reward, terminated, truncated, info = play(self.env)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info["winner"], Team.NONE)

    def test_any_team_sizes(self):
        for n_blue, n_red in ((2, 2), (3, 1), (1, 0)):
            env = SoccerEnv(SoccerConfig(field_length=16.0, field_width=10.0, n_blue=n_blue, n_red=n_red))
            try:
                observation, _ = env.reset(seed=1)
                self.assertEqual(len(observation["blues"]), n_blue)
                self.assertEqual(len(observation["reds"]), n_red)
                env.step(np.zeros((n_blue, 2)))
            finally:
                env.close()

    def test_two_games_dont_share_state(self):
        other = SoccerEnv(self.config)
        try:
            self.env.reset(seed=0, options={"blue_position": (7.0, 0.0), "red_position": FAR_RED,
                                            "ball_holder": 0})
            other.reset(seed=0, options={"blue_position": (-6.0, 4.0), "red_position": (6.0, 4.0),
                                         "ball_position": (0.0, -4.0)})
            play(self.env, action=(2.0, 0.0))
            self.assertEqual(self.env.winner, Team.BLUE)
            self.assertEqual(other.winner, Team.NONE)
            self.assertFalse(other.red_goal.ball_inside)
            other.step((0.0, 0.0))
        finally:
            other.close()


class TestDribblingRed(SoccerEnvTestCase):
    """red_policy = "dribble" (2026-11-23, docs/red_dribble_plan.md)."""
    config = dataclasses.replace(CONFIG, red_policy="dribble")

    def assert_red_carried_it_in(self, info):
        self.assertEqual(info["winner"], Team.RED)
        self.assertTrue(info["goal"].carried)
        self.assertFalse(info["goal"].own_goal)
        self.assertTrue(self.env.blue_goal.ball_inside)
        self.assertFalse(self.env.red_goal.ball_inside)

    def test_red_carries_the_ball_into_blues_goal(self):
        self.env.reset(seed=0, options={"blue_position": FAR_BLUE, "red_position": (2.0, 0.0),
                                        "red_ball_holder": 0})
        _, reward, terminated, _, info = play(self.env, max_steps=200)  # 10 m at 1.8 m/s: ~110 steps
        self.assertTrue(terminated)
        self.assertEqual(reward, -1.0)
        self.assert_red_carried_it_in(info)

    def test_red_lines_up_from_near_a_sideline(self):
        self.env.reset(seed=0, options={"blue_position": FAR_BLUE, "red_position": (-5.0, 4.0),
                                        "red_ball_holder": 0})
        _, _, _, _, info = play(self.env, max_steps=200)
        self.assert_red_carried_it_in(info)

    def test_red_chases_a_loose_ball(self):
        self.env.reset(seed=0, options={"blue_position": FAR_BLUE, "red_position": (4.0, 0.0),
                                        "ball_position": (0.0, 0.0)})
        self.env.step((0.0, 0.0))
        self.assertLess(self.env.reds[0].velocity[0], -1.0)

    def test_the_other_reds_chase_their_own_carrier(self):
        env = SoccerEnv(dataclasses.replace(self.config, n_red=2))
        try:
            env.reset(seed=0, options={"blue_position": FAR_BLUE,
                                       "red_positions": [(0.0, 0.0), (3.0, 3.0)], "red_ball_holder": 0})
            env.step((0.0, 0.0))
            to_carrier = env.reds[0].position[:2] - env.reds[1].position[:2]
            self.assertGreater(float(np.dot(env.reds[1].velocity[:2], to_carrier)), 0.0)
            for _ in range(300):
                _, _, terminated, _, info = env.step((0.0, 0.0))
                if terminated:
                    break
                self.assertIs(env.ball.possession_player, env.reds[0])  # teammates can't take it
            self.assertEqual(info["winner"], Team.RED)
        finally:
            env.close()

    def test_chase_is_the_default(self):
        self.assertEqual(SoccerConfig().red_policy, "chase")  # TestPossessionAndRed covers chase

    def test_unknown_red_policy_raises(self):
        with self.assertRaises(ValueError):
            SoccerEnv(dataclasses.replace(CONFIG, red_policy="shoot"))

    def carrier_speed(self, multiplier):
        """A red carrier's speed after 10 steps from (2, 0), red_max_speed 2.0."""
        env = SoccerEnv(dataclasses.replace(self.config, red_max_speed=2.0,
                                            red_carry_speed_multiplier=multiplier))
        try:
            env.reset(seed=0, options={"blue_position": FAR_BLUE, "red_position": (2.0, 0.0),
                                       "red_ball_holder": 0})
            for _ in range(10):
                env.step((0.0, 0.0))
            self.assertIs(env.ball.possession_player, env.reds[0])
            return float(np.linalg.norm(env.reds[0].velocity[:2]))
        finally:
            env.close()

    def test_red_carrier_keeps_its_speed_by_default(self):  # 2026-11-24
        self.assertEqual(SoccerConfig().red_carry_speed_multiplier, 1.0)
        self.assertAlmostEqual(self.carrier_speed(1.0), 2.0, delta=0.05)

    def test_red_carrier_slows_by_the_multiplier(self):  # 2026-11-24
        self.assertAlmostEqual(self.carrier_speed(0.75), 1.5, delta=0.05)

    def test_a_red_without_the_ball_keeps_full_speed(self):  # 2026-11-24
        env = SoccerEnv(dataclasses.replace(self.config, red_max_speed=2.0,
                                            red_carry_speed_multiplier=0.75))
        try:
            env.reset(seed=0, options={"blue_position": FAR_BLUE, "red_position": (6.0, 0.0),
                                       "ball_position": (-6.0, 0.0)})
            for _ in range(10):
                env.step((0.0, 0.0))
            self.assertIsNone(env.ball.possession_player)
            self.assertAlmostEqual(float(np.linalg.norm(env.reds[0].velocity[:2])), 2.0, delta=0.05)
        finally:
            env.close()


class TestLearnedRed(SoccerEnvTestCase):
    """2026-12-05: red_policy = "learned" (self-play): red's commands and kicks come from step()."""

    config = dataclasses.replace(CONFIG, red_policy="learned", red_max_speed=1.0,
                                 possession_speed_multiplier=0.75)

    def test_red_follows_its_command_at_blues_speed(self):
        self.env.reset(seed=0, options={"blue_position": FAR_BLUE, "red_position": (0.0, 0.0),
                                        "ball_position": (6.0, 4.0)})
        for _ in range(10):
            self.env.step((0.0, 0.0), red_action=[(0.0, 5.0)])  # capped at blue_max_speed (2.0)
        velocity = self.env.reds[0].velocity[:2]
        self.assertAlmostEqual(float(velocity[1]), 2.0, delta=0.05)  # not red_max_speed (1.0)
        self.assertAlmostEqual(float(velocity[0]), 0.0, delta=0.05)

    def test_red_carrier_slows_like_blue(self):
        self.env.reset(seed=0, options={"blue_position": FAR_BLUE, "red_position": (0.0, 0.0),
                                        "red_ball_holder": 0})
        for _ in range(10):
            self.env.step((0.0, 0.0), red_action=[(0.0, 2.0)])
        self.assertIs(self.env.ball.possession_player, self.env.reds[0])
        self.assertAlmostEqual(float(np.linalg.norm(self.env.reds[0].velocity[:2])), 1.5,
                               delta=0.05)

    def test_red_kicks_only_while_holding_the_ball(self):
        self.env.reset(seed=0, options={"blue_position": FAR_BLUE, "red_position": (0.0, 0.0),
                                        "ball_position": (4.0, 0.0)})
        _, _, _, _, info = self.env.step((0.0, 0.0), red_action=[(0.0, 0.0)],
                                         red_kicks=[(-6.0, 0.0)])
        self.assertEqual(info["red_kicks"], [False])  # loose ball: no kick
        self.env.reset(seed=0, options={"blue_position": FAR_BLUE, "red_position": (0.0, 0.0),
                                        "red_ball_holder": 0})
        _, _, _, _, info = self.env.step((0.0, 0.0), red_action=[(0.0, 0.0)],
                                         red_kicks=[(-6.0, 0.0)])
        self.assertEqual(info["red_kicks"], [True])
        self.assertEqual(info["kicks"], [False])
        self.assertIsNone(self.env.ball.possession_player)
        self.assertLess(float(self.env.ball.velocity[0]), -1.0)  # toward blue's goal

    def test_red_can_shoot_into_blues_goal(self):
        self.env.reset(seed=0, options={"blue_position": FAR_BLUE, "red_position": (-5.5, 0.0),
                                        "red_ball_holder": 0})
        kicks = [(-6.0, 0.0)]
        for _ in range(100):
            _, reward, terminated, _, info = self.env.step((0.0, 0.0), red_action=[(0.0, 0.0)],
                                                           red_kicks=kicks)
            kicks = None
            if terminated:
                break
        self.assertTrue(terminated)
        self.assertEqual(reward, -1.0)
        self.assertEqual(info["winner"], Team.RED)

    def test_red_actions_are_checked(self):
        self.env.reset(seed=0)
        with self.assertRaises(ValueError):
            self.env.step((0.0, 0.0))  # a learned red needs its actions
        with self.assertRaises(ValueError):
            self.env.step((0.0, 0.0), red_action=[(0.0, 0.0), (0.0, 0.0)])  # one red
        with self.assertRaises(ValueError):
            self.env.step((0.0, 0.0), red_action=[(0.0, 0.0)], red_kicks=[None, None])

    def test_a_scripted_red_takes_no_actions(self):
        env = SoccerEnv(CONFIG)
        try:
            env.reset(seed=0)
            with self.assertRaises(ValueError):
                env.step((0.0, 0.0), red_action=[(0.0, 0.0)])
        finally:
            env.close()

    def test_reset_option_sets_one_games_red_policy(self):
        self.env.reset(seed=0, options={"blue_position": FAR_BLUE, "red_position": (2.0, 0.0),
                                        "red_ball_holder": 0, "red_policy": "dribble"})
        self.assertEqual(self.env.red_mode, "dribble")
        for _ in range(5):
            self.env.step((0.0, 0.0))  # no red actions: the dribble rule moves red
        self.assertLess(float(self.env.reds[0].velocity[0]), -0.5)  # toward blue's goal
        self.env.reset(seed=0)
        self.assertEqual(self.env.red_mode, "learned")  # back to the config's
        with self.assertRaises(ValueError):
            self.env.reset(seed=0, options={"red_policy": "shoot"})


class TestKeepAwayKicksUnchanged(unittest.TestCase):

    def test_keep_away_still_clamps_kicks_to_the_field(self):
        env = KeepAwayEnv(KeepAwayConfig(field_length=16.0, field_width=10.0, player_radius=0.25))
        try:
            env.reset(seed=0, options={"blue_position": (7.7, 0.0), "red_position": FAR_RED,
                                       "blue_has_ball": True})
            self.assertEqual(env.ball.goal_lanes, [])
            env.step((0.0, 0.0), kicks=[(2.0, 0.0)])
            self.assertIs(env.ball.possession_player, env.blue)  # the kick rebounded
        finally:
            env.close()


class TestFouls(SoccerEnvTestCase):
    """2026-12-05: fouls (docs/foul_plan.md): a contact of foul_time s between opponents."""

    config = dataclasses.replace(CONFIG, n_blue=2, n_red=2, red_policy="learned", fouls=True)
    APART = {"blue_positions": [(0.0, 0.0), (-6.0, 4.0)], "red_positions": [(0.6, 0.0), (6.0, 4.0)],
             "ball_position": (0.0, -4.0)}  # blue 0 and red 0 nearly touching, the ball loose

    def push(self, blue=(0.0, 0.0), red=(0.0, 0.0), steps=40, options=None):
        """Step until the first foul (returns it and the step's info) or `steps` run out."""
        self.env.reset(seed=0, options=options or self.APART)
        for _ in range(steps):
            _, _, _, _, info = self.env.step([blue, (0.0, 0.0)], red_action=[red, (0.0, 0.0)])
            if info["fouls"]:
                return info["fouls"][0], info
        return None, info

    def test_the_pusher_fouls_and_the_other_side_gets_a_free_kick(self):
        foul, _ = self.push(blue=(2.0, 0.0))
        blue, red = self.env.blues[0], self.env.reds[0]
        self.assertIsNotNone(foul)
        self.assertEqual(foul.charged, [blue])
        self.assertEqual(foul.team, Team.BLUE)
        self.assertIs(foul.free_kick, red)
        self.assertAlmostEqual(foul.contact_time, 1.0, delta=0.06)
        self.assertIs(self.env.ball.possession_player, red)  # the ball comes to the fouled player
        self.assertGreaterEqual(float(np.linalg.norm(blue.position[:2] - red.position[:2])), 1.99)

    def test_even_pushes_foul_both_and_only_move_them_apart(self):
        foul, _ = self.push(blue=(2.0, 0.0), red=(-2.0, 0.0))
        self.assertIsNotNone(foul)
        self.assertCountEqual(foul.charged, [self.env.blues[0], self.env.reds[0]])
        self.assertEqual(foul.team, Team.NONE)
        self.assertIsNone(foul.free_kick)
        self.assertIsNone(self.env.ball.possession_player)  # nobody gets the ball
        gap = float(np.linalg.norm(self.env.blues[0].position[:2] - self.env.reds[0].position[:2]))
        self.assertGreater(gap, 1.4)  # about 0.5 m touching + foul_separation

    def test_a_carrier_pushing_a_still_player_fouls(self):
        # the first touch's steal roll may hand the ball over either way; whoever holds it at the
        # foul, the red driving into a still blue is the one charged
        options = {key: value for key, value in self.APART.items() if key != "ball_position"}
        foul, _ = self.push(red=(-2.0, 0.0), options={**options, "red_ball_holder": 0})
        self.assertIsNotNone(foul)
        self.assertEqual(foul.charged, [self.env.reds[0]])
        self.assertIs(self.env.ball.possession_player, self.env.blues[0])

    def test_possession_free_kicks_only_give_back_a_ball_the_team_had(self):
        # 2026-12-06 (docs/foul_plan.md §10.1): free_kicks = "possession"
        self.env.close()
        self.env = SoccerEnv(dataclasses.replace(self.config, free_kicks="possession"))
        foul, _ = self.push(blue=(2.0, 0.0))  # the ball loose all along: no free kick
        blue, red = self.env.blues[0], self.env.reds[0]
        self.assertEqual(foul.charged, [blue])
        self.assertEqual(foul.team, Team.BLUE)  # still blue's foul...
        self.assertIsNone(foul.free_kick)  # ...but nobody gets the ball
        self.assertIsNone(self.env.ball.possession_player)
        self.assertGreater(float(np.linalg.norm(blue.position[:2] - red.position[:2])), 1.4)
        # red on the ball when the contact began: the free kick gives it back, whoever won the
        # first touch's steal roll (a blue carrier pushing is the one at fault either way)
        options = {key: value for key, value in self.APART.items() if key != "ball_position"}
        foul, _ = self.push(blue=(2.0, 0.0), options={**options, "red_ball_holder": 0})
        self.assertEqual(foul.charged, [self.env.blues[0]])
        self.assertIs(foul.free_kick, self.env.reds[0])
        self.assertIs(self.env.ball.possession_player, self.env.reds[0])

    def test_short_contacts_are_no_foul(self):
        self.env.reset(seed=0, options=self.APART)
        for _ in range(10):  # 0.5 s of pushing...
            _, _, _, _, info = self.env.step([(2.0, 0.0), (0.0, 0.0)], red_action=[(0.0, 0.0)] * 2)
            self.assertEqual(info["fouls"], [])
        self.assertEqual(len(self.env.contact_times()), 1)
        self.assertGreater(next(iter(self.env.contact_times().values())), 0.3)
        for _ in range(30):  # ...then back off
            _, _, _, _, info = self.env.step([(-2.0, 0.0), (0.0, 0.0)], red_action=[(0.0, 0.0)] * 2)
            self.assertEqual(info["fouls"], [])
        self.assertEqual(self.env.contact_times(), {})

    def test_teammates_foul_only_with_teammate_fouls(self):
        options = {"blue_positions": [(0.0, 0.0), (0.6, 0.0)], "red_positions": [(6.0, 4.0), (6.0, -4.0)],
                   "ball_position": (0.0, -4.0)}
        self.env.reset(seed=0, options=options)
        for _ in range(40):
            _, _, _, _, info = self.env.step([(2.0, 0.0), (0.0, 0.0)], red_action=[(0.0, 0.0)] * 2)
            self.assertEqual(info["fouls"], [])
        self.env.close()
        self.env = SoccerEnv(dataclasses.replace(self.config, teammate_fouls=True))
        self.env.reset(seed=0, options=options)
        for _ in range(40):
            _, _, _, _, info = self.env.step([(2.0, 0.0), (0.0, 0.0)], red_action=[(0.0, 0.0)] * 2)
            if info["fouls"]:
                break
        foul = info["fouls"][0]
        self.assertTrue(foul.teammates)
        self.assertEqual(foul.charged, [self.env.blues[0]])
        self.assertEqual(foul.team, Team.BLUE)
        self.assertIsNone(foul.free_kick)

    def test_no_fouls_against_a_scripted_red(self):
        self.env.reset(seed=0, options={**self.APART, "red_policy": "chase"})
        self.assertFalse(self.env.fouls_on)
        for _ in range(40):
            _, _, _, _, info = self.env.step([(2.0, 0.0), (0.0, 0.0)])
            self.assertEqual(info["fouls"], [])
        self.assertEqual(self.env.contact_times(), {})


if __name__ == "__main__":
    unittest.main()
### END AI GENERATED
