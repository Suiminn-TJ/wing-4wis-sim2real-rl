"""Timestamped gyro integration, freshness and public IMU interface tests; no Gazebo."""
import math
import unittest

from gate_a.ros_sensors import SensorWindow, euler_yaw_rate
from .onboard_pose import RelativeHeading


class RelativeHeadingTests(unittest.TestCase):
    def test_constant_rates_and_pause(self):
        g=RelativeHeading()
        self.assertIsNone(g.rate(0,[(0,.4)]))
        for i in range(1,501):
            now=i*.02
            rates=[(now-j*.005,.4) for j in range(4)]
            self.assertAlmostEqual(g.rate(now,rates),.4)
            self.assertIsNone(g.rate(now,rates))
        self.assertLessEqual(len(g.samples),23)

    def test_intra_tick_forward_and_reversal(self):
        g=RelativeHeading()
        g.rate(0,[(0,0)])
        self.assertAlmostEqual(.02*g.rate(.02,[(.005,1),(.010,2),(.015,1),(.020,0)]),.020)
        self.assertAlmostEqual(.02*g.rate(.04,[(.025,-1),(.030,-2),(.035,-1),(.040,0)]),-.020)

    def test_late_and_duplicate_observations_reconcile(self):
        full=RelativeHeading()
        late=RelativeHeading()
        for g in (full,late):
            g.rate(0,[(0,0)])
        samples=[(.005,0),(.010,2),(.015,1),(.020,0),(.025,0),(.030,0),(.035,0),(.040,0)]
        all_area=.02*full.rate(.02,samples[:4])+.02*full.rate(.04,samples[4:])
        initial=.02*late.rate(.02,[samples[0],samples[2]])
        replay=.02*late.rate(.04,samples[::-1]+samples)
        self.assertAlmostEqual(initial+replay,all_area)
        self.assertAlmostEqual(late.rate(.06,samples+[(.06,0)]),0)

    def test_dropout_wheel_fallback(self):
        g=RelativeHeading()
        g.rate(0,[(0,2)])
        self.assertAlmostEqual(g.rate(.02,[(.02,2)]),2)
        self.assertIsNone(g.rate(.14,[]))
        self.assertIsNone(g.rate(.16,[(.02,2),(.145,1),(.16,1)]))
        self.assertAlmostEqual(g.rate(.18,[(.18,1)]),1)
        # A gap in acquisition times can also be discovered retrospectively.
        self.assertIsNone(g.rate(.31,[(.305,3),(.31,3)]))
        self.assertAlmostEqual(g.rate(.33,[(.33,3)]),3)

    def test_existing_wheel_fallback_integrates_relative_turn(self):
        from gate_a.policy import CORNERS, Navigation
        spec=dict(kind="route",method="route",points=[(1.,0.)],goal_yaw=0.,
                  prior=[0.,0.,0.],tag=(1.,0.))
        nav=Navigation(spec)
        angles=[math.atan2(x,-y) for x,y in CORNERS]
        rpm=[.5*math.hypot(x,y)*60/(math.tau*.0535) for x,y in CORNERS]
        for t in (1.,1.02):
            nav.estimate(dict(t=t,angles=angles,rpm=rpm,gyro=None,tag_samples=[]))
        self.assertAlmostEqual(nav.yaw,.01)
        self.assertAlmostEqual(math.hypot(nav.x,nav.y),0.)

    def test_epoch_and_triple(self):
        s=SensorWindow()
        s.begin(7,1,100)
        s.put("imu",1.01,110,(.12,.1,.2,.3))
        s.put("imu",1.03,111,(.16,.1,.2,.4))
        self.assertEqual(s.inertial(1.02),(1.01,(.12,.1,.2)))
        self.assertEqual(s.gyro(1.02),.12)
        self.assertEqual(s.heading_rates(1.02),[(1.01,.3)])
        g=RelativeHeading()
        g.rate(1.02,s.heading_rates(1.02))
        with self.assertRaises(ValueError):g.rate(0,[])
        s.begin(8,0,200)
        s.put("imu",1.04,111,(0,0,0,5))
        self.assertEqual(s.heading_rates(1.04),[])
        g=RelativeHeading()
        self.assertIsNone(g.rate(.01,[]))
        self.assertIsNone(g.rate(.02,[(.02,0)]))

    def test_level_and_banked_euler_rate(self):
        self.assertEqual(euler_yaw_rate(0,0,7,.2),.2)
        for roll,pitch in ((.32,-.12),(-.14,.09)):
            dp,dy=-.8,.3
            q=math.cos(roll)*dp+math.sin(roll)*math.cos(pitch)*dy
            r=-math.sin(roll)*dp+math.cos(roll)*math.cos(pitch)*dy
            self.assertAlmostEqual(euler_yaw_rate(pitch,roll,q,r),dy)
        self.assertIsNone(euler_yaw_rate(math.pi/2,0,0,0))


if __name__=="__main__":
    unittest.main()
