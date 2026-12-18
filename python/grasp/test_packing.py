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


class StabilityTest(unittest.TestCase):
    region = np.float32([[-100,-100],[100,-100],[100,100],[-100,100]])

    def row(self,key,x,z,pose=0,code='N1'):
        return dict(unit(key,code),center=[x,0],z=z,top=z+orientations(key)[pose][2],pose=pose)

    def test_b6_on_b1_and_depth(self):
        from packing import checked_stack,volume
        from project_run import measured_support
        a,b = self.row('B1',0,0),self.row('B6',0,40,1)
        state = checked_stack([a,b],self.region)[1]
        self.assertAlmostEqual(state['fraction'],3150/6600)
        self.assertEqual(state['margin'],22.5)
        self.assertAlmostEqual(volume('B6')/volume('B1'),396/126)
        plans = choices(b,self.region,[a],fixed=True)
        self.assertTrue(any(r['z']==40 and r['yaw']%180==0 for r in plans))
        pts = np.mgrid[-22:23:2,-35:36:2,40:41].reshape(3,-1).T
        self.assertTrue(measured_support([a],b,self.region,pts,pts[:,2]))
        self.assertFalse(measured_support([a],b,self.region,pts[:100],pts[:100,2]))

    def test_uncertainty_and_label_independence(self):
        from packing import checked_stack,stack_report
        rows = [self.row('B4',80,0),self.row('B4',98,70)]
        state = stack_report(rows,self.region)
        self.assertAlmostEqual(state[0]['center'][0],89)
        self.assertLess(state[0]['margin'],10)
        with self.assertRaises(ValueError):
            checked_stack(rows,self.region)
        rows[0]['code']='H2'
        np.testing.assert_allclose(stack_report(rows,self.region)[0]['center'],state[0]['center'])

    def test_new_load_invalidates_lowest_layer(self):
        from packing import checked_stack
        a,b,c = [self.row('B4',x,z) for x,z in [(77,0),(92,70),(107,140)]]
        checked_stack([a,b],self.region)
        with self.assertRaisesRegex(ValueError,'지지 여유'):
            checked_stack([a,b,c],self.region)

    def test_bridge_depth_and_height(self):
        from packing import checked_stack
        from project_run import measured_support
        bases = [self.row('B1',x,0) for x in (-37,37)]
        top = self.row('B6',0,40,1)
        top.update(yaw=90)
        states = checked_stack(bases+[top],self.region)
        self.assertEqual(len(states[-1]['parts']),2)
        self.assertAlmostEqual(states[0]['center'][0],-states[1]['center'][0])
        pts = np.mgrid[17:55:2,-27:28:2,40:41].reshape(3,-1).T
        self.assertFalse(measured_support(bases,top,self.region,pts,pts[:,2]))
        pts = np.vstack([pts,pts*[-1,1,1]])
        self.assertTrue(measured_support(bases,top,self.region,pts,pts[:,2]))
        pts[len(pts)//2:,2] -= 3
        self.assertFalse(measured_support(bases,top,self.region,pts,pts[:,2]))
        bases[0]['top'] -= 2
        checked_stack(bases+[top],self.region)
        bases[0]['top'] -= 1
        with self.assertRaises(ValueError):
            checked_stack(bases+[top],self.region)

    def test_cylinder_roof_and_floor_margin(self):
        from packing import checked_stack
        checked_stack([self.row('C1',0,0),self.row('B4',0,80)],self.region)
        checked_stack([self.row('B4',90,0)],self.region)
        with self.assertRaises(ValueError):
            checked_stack([self.row('B4',91,0)],self.region)


class TopViewTest(unittest.TestCase):
    @staticmethod
    def frame(points, image):
        from types import SimpleNamespace
        pose = np.diag([1.,-1.,-1.,1.])
        pose[2,3] = 1.06
        camera = SimpleNamespace(intrinsic_matrix=np.array([[1000,0,80],[0,1000,80],[0,0,1]]))
        return (points/1000,{0:SimpleNamespace(pixels=np.arange(len(points)))},
                image,None,camera,pose)

    def test_round_rim_and_overhead_depth_required(self):
        import cv2
        from packing import fit_scan
        from tilt_geometry import section
        x,y = np.mgrid[-32:33,-32:33]
        disk = x*x+y*y<=32**2
        cloud = np.column_stack((x[disk],y[disk],np.full(disk.sum(),60.)))
        image = np.zeros((160,160,3),np.uint8)
        plane = np.zeros(3)
        with patch('packing.fit',return_value=dict(shape='unknown',height=61.)):
            frame = self.frame(cloud,image)
            self.assertEqual(fit_scan(cloud,plane,frame,0)['shape'],'unknown')
            cv2.circle(image,(80,80),32,(255,255,255),-1)
            self.assertEqual(fit_scan(cloud,plane,frame,1)['shape'],'unknown')
            result = fit_scan(cloud,plane,frame,0)
            self.assertEqual(result['shape'],'C2')
            self.assertIsNone(section(cloud,plane,spec=result))
            image[:] = 255-image
            self.assertEqual(fit_scan(cloud,plane,frame,0)['shape'],'C2')
            square = np.column_stack((x.ravel(),y.ravel(),np.full(x.size,60.)))
            self.assertEqual(fit_scan(square,plane,self.frame(square,image),0)['shape'],'unknown')

    def test_two_sloping_shoulders_required(self):
        from packing import fit_scan
        x,y = np.mgrid[-35:36,-30:31].reshape(2,-1)
        z = 52-np.sqrt(3)*np.maximum(0,abs(y)-15)
        cloud = np.column_stack((x,y,z))
        frame = self.frame(cloud,None)
        with patch('packing.fit',return_value=dict(shape='unknown',height=52.)):
            result = fit_scan(cloud,np.zeros(3),frame,0)
            self.assertEqual((result['shape'],result['pose']),('HEX1',1))
            flat = cloud.copy()
            flat[y<0,2] = 52
            self.assertEqual(fit_scan(flat,np.zeros(3),frame,0)['shape'],'unknown')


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



class OverheadBoxTest(unittest.TestCase):
    def test_top_confirms_only_matching_size_and_pose(self):
        from types import SimpleNamespace
        from packing import fit_scan
        x,y = np.mgrid[-30:31:2,-55:56:2].reshape(2,-1)
        points = np.column_stack((x,y,np.full_like(x,60))).astype(float)
        frame = (points/1000,{0:SimpleNamespace(pixels=slice(None))},None,None,None,None)
        merged = dict(shape='unknown',candidate='B6',pose=1,yaw=0,center=[0.,0.],
                      height=62.,separation=10.,error=11.5)
        for key,pose,expected in [('B6',1,'B6'),('B6',0,'unknown'),('B3',1,'unknown')]:
            with patch('packing.fit',side_effect=[merged,dict(merged,shape=key,pose=pose)]):
                self.assertEqual(fit_scan(points,np.zeros(3),frame,0)['shape'],expected)

    def test_flat_face_confirms_widened_box_only_with_matching_evidence(self):
        from packing import fit_scan
        x,y = np.mgrid[-30:31:2,-55:56:2].reshape(2,-1)
        points = np.column_stack((x,y,np.full_like(x,60))).astype(float)
        merged = dict(shape='unknown',candidate='B6',pose=1,yaw=0,center=[0.,0.],
                      height=62.,separation=88.,error=11.49)
        def check(face, **changes):
            with patch('packing.fit',side_effect=[merged,dict(merged,**changes)]):
                return fit_scan(points,np.zeros(3),TopViewTest.frame(face,None),0)
        result = check(points,error=12.04)
        self.assertEqual((result['shape'],result['method']),('B6','box_flat_face'))
        for changes in (dict(candidate='B3'),dict(pose=0),dict(separation=.3),
                        dict(yaw=15),dict(center=[9.,0.]),dict(error=15)):
            self.assertEqual(check(points,**changes)['shape'],'unknown')
        for face in (points[x<20],points[(x<20)|(y<40)],points*[1,1.2,1]):
            self.assertEqual(check(face)['shape'],'unknown')
