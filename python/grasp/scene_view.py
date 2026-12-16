"""Interactive Qt viewport for the geometry produced by reconstruction.py."""
import math

import numpy as np
from OpenGL import GL
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QSurfaceFormat
from PyQt5.QtWidgets import QOpenGLWidget, QSizePolicy


class SceneView(QOpenGLWidget):
    def __init__(self):
        super().__init__()
        fmt = QSurfaceFormat()
        fmt.setVersion(2, 1)
        fmt.setDepthBufferSize(24)
        self.setFormat(fmt)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setCursor(Qt.OpenHandCursor)
        self.badges = None
        self.clear()

    def clear(self):
        self.data = {}
        self.path = None
        self.drag = None
        self.reset()

    def load(self, path):
        if self.path == path:
            return
        # Compare the four reconstruction layers at exactly the same viewpoint.
        # Inspection pages include the arm and need their own framing.
        shared = (self.path is not None and self.path.parent == path.parent
                  and int(self.path.stem) < 4 and int(path.stem) < 4)
        with np.load(path, allow_pickle=False) as scene:
            self.data = dict(scene)
        self.path = path
        self.drag = None
        if shared:
            self.redraw()
        else:
            self.reset()

    def reset(self):
        self.yaw = math.atan2(-.25, 1.)
        self.pitch = math.atan2(.65, math.hypot(1., .25))
        self.zoom = 1.
        self.pan = np.zeros(2)
        self.redraw()

    def redraw(self):
        self.update()
        if self.badges is not None:
            self.badges.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.badges is not None:
            self.badges.setGeometry(self.rect())

    def half_height(self):
        aspect = self.width()/max(1, self.height())
        return float(self.data['radius'])*1.08/(max(.01, min(aspect, 1.55))*self.zoom)

    def project(self, xyz):
        # Same Z and X rotations and orthographic scale as paintGL.
        x, y, z = np.asarray(xyz)-self.data['center']
        u = -math.sin(self.yaw)*x + math.cos(self.yaw)*y
        v = math.cos(self.pitch)*z - math.sin(self.pitch)*(math.cos(self.yaw)*x + math.sin(self.yaw)*y)
        scale = self.height()/(2*self.half_height())
        return (round(self.width()/2 + self.pan[0] + u*scale),
                round(self.height()/2 - self.pan[1] - v*scale))

    def initializeGL(self):
        GL.glClearColor(.10, .12, .15, 1.)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_COLOR_MATERIAL)
        GL.glEnable(GL.GL_LIGHT0)
        GL.glLightModeli(GL.GL_LIGHT_MODEL_TWO_SIDE, GL.GL_TRUE)
        GL.glLightModelfv(GL.GL_LIGHT_MODEL_AMBIENT, [.48, .48, .48, 1.])
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, [.65, .65, .65, 1.])

    def paintGL(self):
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        if not self.data:
            return
        aspect = self.width()/max(1, self.height())
        radius = float(self.data['radius'])
        half = self.half_height()
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        GL.glOrtho(-half*aspect, half*aspect, -half, half, -2*radius, 2*radius)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadIdentity()
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, [.3, .45, .85, 0.])
        GL.glTranslatef(*(self.pan * 2*half/max(1, self.height())), 0.)
        GL.glRotatef(math.degrees(self.pitch)-90, 1, 0, 0)
        GL.glRotatef(-90-math.degrees(self.yaw), 0, 0, 1)
        GL.glTranslatef(*-self.data['center'])
        GL.glPointSize(min(10., max(2., 3.*self.devicePixelRatioF()*self.zoom**.5)))
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glEnableClientState(GL.GL_COLOR_ARRAY)
        for name, mode in [('mesh', GL.GL_TRIANGLES), ('points', GL.GL_POINTS), ('lines', GL.GL_LINES)]:
            if name not in self.data:
                continue
            GL.glVertexPointerf(self.data[name])
            GL.glColorPointerf(self.data[name+'_rgb'])
            if name == 'mesh':
                GL.glEnable(GL.GL_LIGHTING)
                GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
                GL.glNormalPointerf(self.data['normals'])
                GL.glDrawElementsui(mode, self.data['indices'])
                GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
                GL.glDisable(GL.GL_LIGHTING)
            else:
                GL.glDrawArrays(mode, 0, len(self.data[name]))
        GL.glDisableClientState(GL.GL_COLOR_ARRAY)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)

    def mousePressEvent(self, event):
        if event.button() in (Qt.LeftButton, Qt.RightButton, Qt.MiddleButton):
            self.drag = event.pos()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseReleaseEvent(self, event):
        self.drag = None
        self.setCursor(Qt.OpenHandCursor)

    def mouseMoveEvent(self, event):
        if self.drag is None:
            return
        delta = event.pos()-self.drag
        self.drag = event.pos()
        if event.buttons() & (Qt.MiddleButton | Qt.RightButton) or event.modifiers() & Qt.ControlModifier:
            self.pan += [delta.x(), -delta.y()]
        else:
            self.yaw -= delta.x()*.007
            self.pitch += delta.y()*.007
        self.redraw()

    def wheelEvent(self, event):
        steps = event.angleDelta().y()/120
        new = min(30., max(.15, self.zoom*1.15**steps))
        cursor = np.array([event.x()-self.width()/2, self.height()/2-event.y()])
        self.pan = cursor + (self.pan-cursor)*(new/self.zoom)
        self.zoom = new
        self.redraw()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.reset()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_R:
            self.reset()
        else:
            super().keyPressEvent(event)
