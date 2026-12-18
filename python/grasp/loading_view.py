"""Project registered base-frame points onto the loading camera."""
import cv2
import numpy as np
from PyQt5.QtCore import Qt, QPoint
from PyQt5.QtGui import QPainter, QPen, QColor, QPolygon, QFont


def project(config, xyz):
    camera = config['camera']
    transform = np.asarray(camera['transform'])
    local = (np.asarray(xyz)/1000-transform[:3,3]) @ transform[:3,:3]
    if not np.all(local[:,2] > 0):
        raise ValueError('카메라 뒤의 점')
    return cv2.projectPoints(local, np.zeros(3), np.zeros(3), np.array(camera['k']).reshape(3,3),
                             np.array(camera['d']))[0].reshape(-1,2)


def overlay(image, config, rows):
    if [image.height(), image.width()] != config['camera']['shape']:
        return image
    out = image.copy()
    painter = QPainter(out)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setFont(QFont('Noto Sans CJK KR', 10, QFont.Bold))
    try:
        painter.setPen(QPen(QColor('#61f3ce'),2))
        painter.drawPolygon(QPolygon([QPoint(*p) for p in config['corners']]))
        for row in rows:
            if row['zone'] != '적재함':
                continue
            points = np.rint(project(config,row['polygon'])).astype(int)
            pending = row.get('pending')
            painter.setPen(QPen(QColor('#ffd051' if pending else '#81dcff'),2,
                                Qt.DashLine if pending else Qt.SolidLine))
            painter.drawPolygon(QPolygon([QPoint(int(x),int(y)) for x,y in points]))
            x,y = points.mean(0).astype(int)
            title = ('예정 ' if pending else '') + f"#{row['id']} {row['shape']} {row['code']}"
            width = painter.fontMetrics().horizontalAdvance(title)+12
            x = int(np.clip(x-width//2,0,image.width()-width))
            y = int(np.clip(y,21,image.height()))
            painter.fillRect(x,y-21,width,21,QColor(10,19,27,225))
            painter.drawText(x+6,y-5,title)
    finally:
        painter.end()
    return out


def packing_scene(config, rows, show_support=False):
    from packing import boundary, outline
    base = boundary(config)
    center = np.r_[base.mean(0), 0.]
    vertices, colors = [], []

    def wire(polygon, z, color):
        xyz = np.column_stack((polygon,np.full(len(polygon),z)))
        for a,b in zip(xyz,np.roll(xyz,1,axis=0)):
            vertices.extend((a,b))
            colors.extend((color,color))
        return xyz

    wire(base,0.,[.4,.94,.82])
    palette = {'F':[1.,.4,.4], 'N':[.35,.74,1.], 'H':[1.,.82,.25]}
    for item in rows:
        color = palette.get(item['code'][0],[.7,.7,.7])
        levels = [(outline(item),item['z']), (outline(item),item['top'])]
        if item['shape'].startswith('HEX') and item['pose']:
            levels = [(outline(item,True),item['z']), (outline(item),(item['z']+item['top'])/2),
                      (outline(item,True),item['top'])]
        prev = None
        for polygon,z in levels:
            xyz = wire(polygon,z,color)
            if prev is not None:
                for a,b in zip(prev,xyz):
                    vertices.extend((a,b))
                    colors.extend((color,color))
            prev = xyz
    if show_support and rows:
        from packing import stack_report, MIN_MARGIN
        try:
            states = stack_report(rows,base)
        except ValueError:
            # Historical records can lack support under the current rules.
            states = [None]*len(rows)
        theta = np.arange(24)*np.pi/12
        ring = 5*np.column_stack((np.cos(theta),np.sin(theta)))
        for item,state in zip(rows,states):
            z = item['z']+.5
            xy = np.asarray(item['center'])
            for delta in np.eye(2)*4:
                wire([xy-delta,xy+delta],z,[.1,1.,.35])
            if state is None:
                wire(outline(item,True),z,[1.,.1,.1])
                continue
            color = [.2,.48,1.] if state['margin']>=MIN_MARGIN else [1.,.1,.1]
            wire(state['hull'],z,color)
            for part in state['parts'].values():
                wire(part,z,[.2,.9,1.])
            wire(ring+state['center'],z,[1.,.94,.05])
    center[2] = max((r['top'] for r in rows),default=0.)/2
    radius = np.linalg.norm(np.asarray(vertices)-center,axis=1).max()
    return dict(center=center, radius=radius*1.25, lines=np.float32(vertices),lines_rgb=np.float32(colors))

