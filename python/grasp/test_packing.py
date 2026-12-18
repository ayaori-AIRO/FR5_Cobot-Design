"""No real controller, camera or service is used by these tests."""
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from packing import (SIZES, BOX, BUFFER, batch, boundary, choices, footprint,
                     inside, outline, support_ok, rotation, fit, orientations)
from packing_sim import Simulation, region
from project_run import Project, observe_item, buffer_label
from loading_view import packing_scene


def unit(key='B1', code='N1'):
    return dict(id=1,shape=key,code=code,pose=0,yaw=0,center=[0.,0.])


class GeometryTest(unittest.TestCase):
    def test_catalog(self):
        self.assertEqual(len(SIZES),13)
        for key in SIZES:
            p = footprint(key)
            if key.startswith('HEX'):
                self.assertAlmostEqual(float(np.ptp(p[:,1])), SIZES[key][0],places=4)
            if key.startswith('C'):
                self.assertEqual(len(orientations(key)),1)
            x,y,h=orientations(key)[0]
            # Vertical walls plus an upper surface outline.
            wall=np.vstack([np.linspace(a,b,80) for a,b in zip(p,np.roll(p,1,axis=0))])
            cloud=np.vstack([np.column_stack((wall@rotation(33),np.full(len(wall),z))) for z in np.linspace(5,h,9)])
            estimate=fit(cloud,np.zeros(3))
            self.assertEqual(estimate['shape'],key,(key,estimate))

    def test_round_side_wall_breaks_c2_b4_tie(self):
        angles = np.deg2rad(np.arange(360))
        xy = np.column_stack((np.cos(angles),np.sin(angles)))*34
        points = np.vstack([np.column_stack((xy,np.full(len(xy),z))) for z in range(6,65,2)])
        result = fit(points,np.zeros(3))
        self.assertEqual((result['shape'],result['method']),('C2','angular_width'))
        self.assertGreaterEqual(result['separation'],.7)
        self.assertLessEqual(result['error'],11)

    def test_lying_hex_vs_box(self):
        length, d = 70,52
        x,y = np.mgrid[-35:36,-30:31].reshape(2,-1)
        h = d - np.sqrt(3)*np.maximum(abs(y)-d/(2*np.sqrt(3)),0)
        xy = np.column_stack((x,y))@rotation(7)
        with patch('tilt_geometry.section',return_value=None):
            hit = fit(np.column_stack((xy,h)),np.zeros(3))
            self.assertEqual((hit['shape'],hit['pose']),('HEX1',1))
            box = fit(np.column_stack((xy,np.full(len(h),55))),np.zeros(3))
            self.assertEqual(box['shape'],'B3')

    def test_heavy_floor_fragile_roof(self):
        zone=region(BOX)
        base=choices(unit('B4','F2'),zone,[])[0]
        for label in ('N1','H3'):
            self.assertTrue(all(p['z']==0 for p in choices(unit('C1',label),zone,[base])))
        base['code']='H5'
        self.assertTrue(all(p['z']==0 for p in choices(unit('C1','H2'),zone,[base])))
        stacked=choices(unit('C1'),zone,[base])[0]
        self.assertAlmostEqual(stacked['z'],base['top'])

    def test_bridge(self):
        base=np.float32([[-50,-20],[50,-20],[50,20],[-50,20]])
        left=base*.5+[-25,0]
        left[:,1]*=2
        self.assertTrue(support_ok(base,[left,left+[50,0]]))
        self.assertFalse(support_ok(base,[left]))

    def test_default_supply_batches(self):
        sim = Simulation()
        self.assertEqual(sim.target, 22)
        counts = []
        while sim.count < sim.target:
            counts.append(sim.step()['count'])
        self.assertEqual(len(sim.box)+len(sim.buffer)+len(sim.pending), 22)
        self.assertEqual(counts, [3, 6, 9, 12, 15, 18, 21, 22])

    def test_unique_ids_and_partial_supply(self):
        sim=Simulation(4)
        sim.step([unit('B4','H1'),unit('B4','H1'),unit('C1','F3')])
        self.assertEqual(len(sim.buffer),1)
        state=sim.step([unit('B1','N1')])
        self.assertEqual(sorted(p['id'] for p in state['rows']),[1,2,3,4])
        self.assertFalse(sim.buffer)
        for row in sim.box:
            self.assertTrue(all(inside(region(BOX),pt) for pt in outline(row)))
        from packing import ROOT
        config=json.loads((ROOT/'config/loading_box_workspace.json').read_text())
        view=packing_scene(config,sim.box)
        self.assertEqual(view['lines'].shape,view['lines_rgb'].shape)

    def test_inflight_blocks_restart(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)
            (f/'reconstruction.json').write_text(json.dumps(dict(objects=[dict(id=1,spec=unit())])))
            path=f/'state.json'
            job=Project(f,1,lambda *_:None,path)
            job.begin(1)
            with self.assertRaises(ValueError):
                Project(f,1,lambda *_:None,path)

    def test_buffer_label_requires_repeated_local_hits(self):
        from types import SimpleNamespace
        row = dict(unit(code='unknown'),top=40)
        camera = SimpleNamespace(origin=np.zeros(3),rays=np.zeros((10,10,3)))
        camera.rays[:,:,2] = 1.
        frames = [(None,np.full((10,10),.04))]*3
        hit = SimpleNamespace(quad=np.array([[1,1],[1,8],[8,8],[8,1]]),label_id='F1')
        with patch('scan_labels.detector'), patch('scan_labels.wrist_hits',return_value=[hit]):
            self.assertEqual(buffer_label(row,frames,camera,np.zeros(3)),'F1')
            self.assertEqual(buffer_label(row,frames[:1],camera,np.zeros(3)),'unknown')
            camera.origin[0] = .1
            self.assertEqual(buffer_label(row,frames,camera,np.zeros(3)),'unknown')

    def test_partial_batch_blocks_restart_and_buffer_transfer_counts_once(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)
            (f/'reconstruction.json').write_text(json.dumps(dict(objects=[dict(id=1,spec=unit())])))
            path=f/'state.json'
            job=Project(f,1,lambda *_:None,path)
            job.begin(1)
            row=dict(unit(),zone=BUFFER)
            job.commit(row,None)
            self.assertEqual(job.data['count'],1)
            with self.assertRaises(ValueError):
                Project(f,1,lambda *_:None,path)
            job.begin(1)
            job.commit(dict(row,code='F1'),None,replacing=row)
            job.finish()
            self.assertEqual(job.data['count'],1)
            self.assertEqual(len(job.rows),1)
            self.assertNotIn('active_scan',json.loads(path.read_text()))

    def test_observe_and_reject_missing(self):
        item=dict(unit('B4'),top=70)
        xy=np.mgrid[-30:31:2,-30:31:2].reshape(2,-1).T
        pts=np.column_stack((xy+[2,1],np.full(len(xy),71)))
        actual=observe_item(item,pts,np.zeros(3))
        self.assertEqual(actual['top'],71)
        with self.assertRaises(ValueError):
            observe_item(item,pts+[0,0,-40],np.zeros(3))

