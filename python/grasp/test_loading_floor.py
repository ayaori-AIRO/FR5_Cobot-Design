import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import loading_floor as edge
from sort_transfer import recover_floor


class EdgeReferenceTest(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((32, 32))
        self.cam = SimpleNamespace(origin=np.array([0,0,1]), signature={},
                                   rays=np.dstack((x*.002,y*.002,-np.ones_like(y))))
        self.cfg = dict(camera={}, plane=[0,0,0],
                        corners=[[0,0],[0,31],[31,31],[31,0]],
                        vertices_m=[[0,0,0],[0,.062,0],[.062,.062,0],[.062,0,0]])
        self.depth = np.ones(x.shape)
        self.depth[:3] = 1.02
        empty = np.stack([self.depth]*5)
        empty[:2,:3,:5] = 0
        ref = edge.build_reference(self.cfg,self.cam.rays,self.cam.origin,empty)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)/'edge.json'
        path.write_text(json.dumps(ref))
        replacement = patch.object(edge, 'REFERENCE', path)
        replacement.start()
        self.addCleanup(replacement.stop)
        edge.load_reference.cache_clear()
        self.addCleanup(edge.load_reference.cache_clear)

    def test_only_repeated_low_returns_on_registered_tray(self):
        raw = recover_floor(self.cam,self.depth,self.cfg)
        self.assertEqual(len(raw),96)
        self.assertEqual(len(recover_floor(self.cam,self.depth,self.cfg,stacked=True)),15)
        changed = dict(self.cfg, plane=[0,0,.0001])
        self.assertEqual(len(recover_floor(self.cam,self.depth,changed,stacked=True)),96)

    def test_obstacles_missing_and_changed_depth_remain_blocked(self):
        self.depth[:3,5:10] = .95
        self.depth[:3,10:15] = 0
        self.depth[:3,15:20] = 1.028
        self.depth[12:15,20:25] = 1.02
        points = recover_floor(self.cam,self.depth,self.cfg,stacked=True)
        self.assertEqual(np.count_nonzero(points[:,2]>40),15)
        self.assertEqual(np.count_nonzero(abs(points[:,2])<.01),75)

    def test_rejected_hull_does_not_skip_neighbouring_site(self):
        from project_run import Project
        from sort_transfer import Area, BOX
        job = Project.__new__(Project)
        job.rows = []
        job.preferred = {}
        item = dict(id=9,shape='BOX',size_mm=[20,20,20],pose=0,yaw=0,center=[0,0],code='H1')
        plans = [dict(item,center=[x,10],z=0,top=20,score=1) for x in (12,14)]
        scene = Area(self.cfg,np.array([[1.,10.,0.]]))
        payload = np.array([[x,y,20] for x in (-12,12) for y in (-10,10)],float)
        with patch('project_run.choices',return_value=plans):
            _, goal = next(job.candidates(item,BOX,scene,scene.plane,payload,lambda *args:None))
        self.assertEqual(goal['center'],[14,10])

    def test_registered_holes_require_local_floor_and_exact_dropout(self):
        depth = self.depth.copy()
        depth[:3,10:20] = 0
        empty = np.stack([depth]*5)
        empty[0,:3,15:20] = .95
        edge.REFERENCE.write_text(json.dumps(edge.build_reference(
            self.cfg, self.cam.rays, self.cam.origin, empty)))
        def count(d):
            pts = recover_floor(self.cam,d,self.cfg,stacked=True)
            return np.count_nonzero((pts[:,0]>=19)&(pts[:,0]<39)&(pts[:,1]<5))
        self.assertEqual(count(depth),15)
        blocked = depth.copy()
        blocked[3:14] = 0
        self.assertEqual(count(blocked),30)
        depth[:3,10:15] = .95
        pts = recover_floor(self.cam,depth,self.cfg,stacked=True)
        self.assertEqual(np.count_nonzero(pts[:,2]>40),15)

    def test_inward_offsets_at_middle_of_all_four_edges(self):
        from packing import edge_centers
        poly = np.array([[-10,-10],[10,-10],[10,10],[-10,10]])
        region = np.array([[0,0],[0,180],[180,180],[180,0]])
        sites = np.array(list(edge_centers(region,poly)))
        for axis in (0,1):
            middle = sites[np.isclose(sites[:,1-axis],90),axis]
            for step in range(0,16,2):
                for value in (10+step,170-step):
                    self.assertTrue(np.any(np.isclose(middle,value,atol=.001)))
