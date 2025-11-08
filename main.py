# -*- coding: utf-8 -*-
"""
3DP Minimal Viewer (Qt6/PyQt6 or PySide6 + Open3D)
Features:
 - Splash screen
 - Embedded Open3D Visualizer (offscreen hidden window)
 - XY plane point grid + axes
 - File open dialog (point clouds / meshes)
"""
import os
import sys
import pathlib
from typing import Optional, List

# ---------------------------------------------------------------------------
# Early PATH / DLL probing
# ---------------------------------------------------------------------------

def _early_probe() -> None:
 base = pathlib.Path(os.path.abspath(os.path.dirname(sys.argv[0])))
 for d in [base, base / "Plugins", base / "plugins", base / "Lib", base / "lib"]:
  try:
   d.mkdir(parents=True, exist_ok=True)
  except Exception:
   pass
  if d.exists():
   if hasattr(os, "add_dll_directory") and os.name == "nt":
    try:
     os.add_dll_directory(str(d))
    except Exception:
     pass
   if str(d) not in sys.path:
    sys.path.append(str(d))
   os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")

_early_probe()

# ---------------------------------------------------------------------------
# Qt binding (prefer PyQt6, fallback PySide6)
# ---------------------------------------------------------------------------
_qt_binding = None
try:
 from PyQt6 import QtWidgets, QtGui, QtCore
 from PyQt6.QtOpenGLWidgets import QOpenGLWidget
 _qt_binding = "PyQt6"
except ModuleNotFoundError:
 try:
  from PySide6 import QtWidgets, QtGui, QtCore
  from PySide6.QtOpenGLWidgets import QOpenGLWidget
  _qt_binding = "PySide6"
 except ModuleNotFoundError:
  raise RuntimeError(
   "Install a Qt binding: pip install PyQt6 (recommended) or pip install PySide6"
  ) from None

# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------
try:
 import open3d as o3d
except Exception:
 o3d = None
try:
 import numpy as np
except Exception:
 np = None

# ---------------------------------------------------------------------------
# Splash helpers
# ---------------------------------------------------------------------------

def detect_logo() -> Optional[pathlib.Path]:
 base = pathlib.Path(os.path.abspath(os.path.dirname(sys.argv[0])))
 probes = [
  base / "Assets" / "3DP.png",
  base / "Assets" / "3DP.jpg",
  base / "Assets",
  base.parent / "Assets" / "3DP.png",
  base.parent / "Assets" / "3DP.jpg",
 ]
 for p in probes:
  if p.is_file():
   return p
  if p.is_dir():
   for ext in (".png", ".jpg", ".jpeg", ".bmp"):
    f = p / ("3DP" + ext)
    if f.exists():
     return f
 return None


def _average_corner_color(img: QtGui.QImage) -> QtGui.QColor:
 try:
  if img.isNull():
   return QtGui.QColor("white")
  if img.format() not in (
   QtGui.QImage.Format.Format_ARGB32,
   QtGui.QImage.Format.Format_ARGB32_Premultiplied,
   QtGui.QImage.Format.Format_RGBA8888,
  ):
   img = img.convertToFormat(QtGui.QImage.Format.Format_ARGB32)
  w, h = img.width(), img.height()
  corners = [
   img.pixelColor(0,0),
   img.pixelColor(w -1,0),
   img.pixelColor(0, h -1),
   img.pixelColor(w -1, h -1),
  ]
  r = sum(c.red() for c in corners) //4
  g = sum(c.green() for c in corners) //4
  b = sum(c.blue() for c in corners) //4
  return QtGui.QColor(r, g, b)
 except Exception:
  return QtGui.QColor("white")


def create_splash_pixmap() -> QtGui.QPixmap:
 lp = detect_logo()
 if lp and lp.exists():
  pm_logo = QtGui.QPixmap(str(lp))
  if not pm_logo.isNull():
   avg = _average_corner_color(pm_logo.toImage())
   canvas = QtGui.QPixmap(420,420)
   canvas.fill(avg)
   p = QtGui.QPainter(canvas)
   p.setRenderHints(
    QtGui.QPainter.RenderHint.Antialiasing
    | QtGui.QPainter.RenderHint.SmoothPixmapTransform
   )
   target = pm_logo.scaled(
    260,
    260,
    QtCore.Qt.AspectRatioMode.KeepAspectRatio,
    QtCore.Qt.TransformationMode.SmoothTransformation,
   )
   p.drawPixmap(
    (canvas.width() - target.width()) //2,
    (canvas.height() - target.height()) //2,
    target,
   )
   p.end()
   return canvas
 pm = QtGui.QPixmap(420,420)
 pm.fill(QtGui.QColor("white"))
 p = QtGui.QPainter(pm)
 p.setRenderHints(
  QtGui.QPainter.RenderHint.Antialiasing
  | QtGui.QPainter.RenderHint.TextAntialiasing
 )
 f = QtGui.QFont("Segoe UI",42, QtGui.QFont.Weight.DemiBold)
 p.setFont(f)
 p.setPen(QtGui.QColor("#0EA5A0"))
 p.drawText(
  QtCore.QRect(0,0,420,420),
  int(QtCore.Qt.AlignmentFlag.AlignCenter),
  "3DP",
 )
 p.end()
 return pm

# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def create_xy_grid_as_pointcloud(size: float =50.0, step: float =1.0):
 if o3d is None or np is None:
  return None
 pts: List[List[float]] = []
 colors: List[List[float]] = []
 for x in np.arange(-size, size + step, step):
  for y in np.arange(-size, size + step, step):
   pts.append([float(x), float(y),0.0])
   major = (abs(x) %10) <1e-6 or (abs(y) %10) <1e-6
   colors.append([0.50,0.50,0.60] if major else [0.25,0.25,0.30])
 pcd = o3d.geometry.PointCloud()
 pcd.points = o3d.utility.Vector3dVector(np.asarray(pts, dtype=float))
 pcd.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=float))
 return pcd


def create_axes_gizmo(size: float =1.0):
 if o3d is None:
  return None
 try:
  return o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
 except Exception:
  return None

# ---------------------------------------------------------------------------
# Geometry loading (subset)
# ---------------------------------------------------------------------------

def load_geometry_from_path(path: pathlib.Path):
 if o3d is None:
  return None, None, "Open3D not installed"
 ext = path.suffix.lower()
 try:
  if ext in {".ply", ".pcd", ".xyz", ".xyzn", ".xyzrgb"}:
   pcd = o3d.io.read_point_cloud(str(path))
   if pcd is None or len(pcd.points) ==0:
    return None, None, f"Empty point cloud: {path.name}"
   return pcd, "point", None
  if ext in {".obj", ".stl", ".off", ".glb", ".gltf"}:
   mesh = o3d.io.read_triangle_mesh(str(path))
   if mesh is None or (len(mesh.vertices) ==0 and len(mesh.triangles) ==0):
    return None, None, f"Empty mesh: {path.name}"
   mesh.compute_vertex_normals()
   return mesh, "mesh", None
  return None, None, f"Unsupported: {ext}"
 except Exception as ex:
  return None, None, str(ex)

# ---------------------------------------------------------------------------
# Open3D embedded widget
# ---------------------------------------------------------------------------

class Open3DWidget(QOpenGLWidget):
 def __init__(self, parent=None):
  super().__init__(parent)
  self.vis = None
  self.geometry = None
  self.setStyleSheet("background:#0c0f13;")
  self._timer = QtCore.QTimer(self)
  self._timer.timeout.connect(self.update)
  self._timer.start(33) # ~30 FPS

 def cleanup(self):
  """Destroy the Open3D visualizer to release resources."""
  self._timer.stop()
  if self.vis:
   self.vis.destroy_window()

 def reset_camera(self):
  """Reset the camera to view the current geometry or a default view."""
  if self.vis is None:
   return
  try:
   ctr = self.vis.get_view_control()
   if self.geometry and hasattr(self.geometry, "get_axis_aligned_bounding_box"):
    bb = self.geometry.get_axis_aligned_bounding_box()
    ctr.set_lookat(bb.get_center())
    ctr.set_up([0,0,1])
    ctr.set_front([1,1,1])
    ctr.set_zoom(0.55)
   else:
    self._set_default_camera()
  except Exception:
   self._set_default_camera()
  self.update()

 def _create_visualizer(self) -> bool:
  if o3d is None:
   return False
  try:
   self.vis = o3d.visualization.Visualizer()
   self.vis.create_window(
    window_name="_embed",
    width=max(1, self.width()),
    height=max(1, self.height()),
    visible=False,
   )
   opt = self.vis.get_render_option()
   if np is not None:
    opt.background_color = np.asarray([0.06,0.07,0.08])
    opt.point_size =2.0
    opt.line_width =2.0
    opt.show_coordinate_frame = True
   return True
  except Exception:
   self.vis = None
   return False

 def initializeGL(self):
  if not self._create_visualizer():
   return
  if np is not None:
   dummy = o3d.geometry.PointCloud()
   dummy.points = o3d.utility.Vector3dVector(np.array([[0,0,0]]))
   self.vis.add_geometry(dummy, reset_bounding_box=False)
  grid = create_xy_grid_as_pointcloud(50.0,1.0)
  if grid is not None:
   self.vis.add_geometry(grid, reset_bounding_box=False)
  axes = create_axes_gizmo(1.0)
  if axes is not None:
   self.vis.add_geometry(axes, reset_bounding_box=False)
  self._set_default_camera()

 def _set_default_camera(self):
  try:
   ctr = self.vis.get_view_control()
   ctr.set_lookat([0,0,0])
   ctr.set_up([0,0,1])
   ctr.set_front([1,1,1])
   ctr.set_zoom(0.8)
  except Exception:
   pass

 def set_geometry(self, geom):
  self.geometry = geom
  if self.vis is None or geom is None:
   return
  try:
   self.vis.clear_geometries()
  except Exception:
   pass
  try:
   self.vis.add_geometry(geom, reset_bounding_box=True)
  except Exception:
   pass
  grid = create_xy_grid_as_pointcloud(50.0,1.0)
  if grid is not None:
   try:
    self.vis.add_geometry(grid, reset_bounding_box=False)
   except Exception:
    pass
  axes = create_axes_gizmo(1.0)
  if axes is not None:
   try:
    self.vis.add_geometry(axes, reset_bounding_box=False)
   except Exception:
    pass
  try:
   ctr = self.vis.get_view_control()
   if hasattr(geom, "get_axis_aligned_bounding_box"):
    bb = geom.get_axis_aligned_bounding_box()
    ctr.set_lookat(bb.get_center())
    ctr.set_up([0,0,1])
    ctr.set_front([1,1,1])
    ctr.set_zoom(0.55)
  except Exception:
   pass
  self.update()

 def _render_to_qimage(self) -> Optional[QtGui.QImage]:
  if self.vis is None or np is None:
   return None
  try:
   self.vis.poll_events()
   self.vis.update_renderer()
   fb = self.vis.capture_screen_float_buffer(do_render=True)
   na = np.asarray(fb, dtype=np.float32)
   if na.ndim ==2:
    na = np.repeat(na[:, :, None],3, axis=2)
   rgb8 = (np.clip(na,0,1) *255).astype(np.uint8)
   h, w, _ = rgb8.shape
   qimg = QtGui.QImage(rgb8.data, w, h,3 * w, QtGui.QImage.Format.Format_RGB888)
   return qimg.copy()
  except Exception:
   return None

 def paintGL(self):
  p = QtGui.QPainter(self)
  p.fillRect(self.rect(), QtGui.QColor(12,15,19))
  img = self._render_to_qimage()
  if img is not None:
   scaled = img.scaled(
    self.width(),
    self.height(),
    QtCore.Qt.AspectRatioMode.IgnoreAspectRatio,
    QtCore.Qt.TransformationMode.SmoothTransformation,
   )
   p.drawImage(0,0, scaled)
  else:
   p.setPen(QtGui.QColor('#8892a6'))
   p.setFont(QtGui.QFont('Segoe UI',12))
   p.drawText(
    self.rect(),
    QtCore.Qt.AlignmentFlag.AlignCenter,
    'Renderer unavailable'
   )
  p.end()

# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------

class MainWindow(QtWidgets.QMainWindow):
 def __init__(self):
  super().__init__()
  self.setWindowTitle("3DP -3D Model Viewer")
  self.resize(1280,800)
  self.viewer = Open3DWidget()
  self.setCentralWidget(self.viewer)
  tb = QtWidgets.QToolBar()
  self.addToolBar(tb)
  act_open = QtGui.QAction("Open", self)
  act_open.triggered.connect(self.action_open)
  tb.addAction(act_open)
  act_reset_cam = QtGui.QAction("Reset View", self)
  act_reset_cam.triggered.connect(self.viewer.reset_camera)
  tb.addAction(act_reset_cam)

 def closeEvent(self, event):
  """Handle the window close event."""
  self.viewer.cleanup()
  event.accept()

 def action_open(self) -> None:
  exts = (
   "All3D (*.ply *.pcd *.obj *.stl *.off *.glb *.gltf *.xyz);;"
   "Point Clouds (*.ply *.pcd *.xyz);;"
   "Meshes (*.obj *.stl *.off *.glb *.gltf)"
  )
  fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open3D File", "", exts)
  if not fn:
   return
  p = pathlib.Path(fn)
  geom, typ, err = load_geometry_from_path(p)
  if geom is None:
   QtWidgets.QMessageBox.critical(self, "Open", err or "Failed")
   return
  self.viewer.set_geometry(geom)

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
 app = QtWidgets.QApplication(sys.argv)
 try:
  lp = detect_logo()
  if lp and lp.exists():
   app.setWindowIcon( QtGui.QIcon(str(lp)))
 except Exception:
  pass
 splash = QtWidgets.QSplashScreen(create_splash_pixmap())
 splash.show()
 app.processEvents()
 win = MainWindow()
 win.show()
 QtCore.QTimer.singleShot(1200, splash.close)
 sys.exit(app.exec())

if __name__ == "__main__":
 main()
