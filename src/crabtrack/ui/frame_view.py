"""Zoomable frame viewer with click-to-draw tools and vector overlays."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView


def _pen(color: str, width: float = 2.0, dashed: bool = False) -> QPen:
    pen = QPen(QColor(color), width)
    pen.setCosmetic(True)  # constant on-screen width regardless of zoom
    if dashed:
        pen.setStyle(Qt.DashLine)
    return pen


class FrameView(QGraphicsView):
    """Shows a BGR frame. Tool: 'line' (2 clicks, Esc cancels)."""

    lineFinished = Signal(object, object)
    hoverPixel = Signal(float, float)
    clickedPixel = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setBackgroundBrush(QBrush(QColor("#1e1f22")))
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setMouseTracking(True)
        self._pix = self.scene().addPixmap(QPixmap())
        self._pix.setZValue(-1)
        self._overlay = []
        self._temp = []
        self._mode: str | None = None
        self._pts: list[tuple[float, float]] = []
        self._zoomed = False
        self._has_frame = False

    # ------------------------------------------------------------------ frame
    def set_frame(self, bgr: np.ndarray):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self._pix.setPixmap(QPixmap.fromImage(qimg))
        self.scene().setSceneRect(0, 0, w, h)
        if not self._has_frame:
            self._has_frame = True
            self.fit()

    def fit(self):
        self._zoomed = False
        self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if not self._zoomed and self._has_frame:
            self.fit()

    def wheelEvent(self, e):
        f = 1.15 ** (e.angleDelta().y() / 120)
        self.scale(f, f)
        self._zoomed = True

    def mouseDoubleClickEvent(self, e):
        if self._mode is None:
            self.fit()
        super().mouseDoubleClickEvent(e)

    # ------------------------------------------------------------------ tools
    @property
    def mode(self):
        return self._mode

    def start_tool(self, mode: str):
        self._mode, self._pts = mode, []
        self.setCursor(Qt.CrossCursor)
        self._clear(self._temp)

    def cancel_tool(self):
        self._mode, self._pts = None, []
        self.unsetCursor()
        self._clear(self._temp)

    def mousePressEvent(self, e):
        if self._mode is None:
            if e.button() == Qt.LeftButton:
                p = self.mapToScene(e.position().toPoint())
                self.clickedPixel.emit(p.x(), p.y())
            return super().mousePressEvent(e)
        if e.button() != Qt.LeftButton:
            return
        p = self.mapToScene(e.position().toPoint())
        self._pts.append((p.x(), p.y()))
        self._draw_temp()
        if self._mode == "line" and len(self._pts) == 2:
            a, b = self._pts
            self.cancel_tool()
            self.lineFinished.emit(a, b)

    def mouseMoveEvent(self, e):
        p = self.mapToScene(e.position().toPoint())
        self.hoverPixel.emit(p.x(), p.y())
        super().mouseMoveEvent(e)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.cancel_tool()
        else:
            super().keyPressEvent(e)

    def _draw_temp(self):
        self._clear(self._temp)
        if len(self._pts) > 1:
            self._temp.append(self._add_path(self._pts, "#ffd54f", 2, closed=False))
        for x, y in self._pts:
            self._temp.append(self._add_dot(x, y, "#ffd54f", 5))

    # ------------------------------------------------------------------ overlays
    def clear_overlay(self):
        self._clear(self._overlay)

    def _clear(self, items):
        for it in items:
            self.scene().removeItem(it)
        items.clear()

    def _add_dot(self, x, y, color, r):
        s = r / max(self.transform().m11(), 1e-6)
        return self.scene().addEllipse(x - s, y - s, 2 * s, 2 * s, _pen(color, 1), QBrush(QColor(color)))

    def _add_path(self, pts, color, width, closed=False, fill=None, dashed=False):
        path = QPainterPath()
        path.moveTo(*pts[0])
        for p in pts[1:]:
            path.lineTo(*p)
        if closed:
            path.closeSubpath()
        brush = QBrush(QColor(fill)) if fill else QBrush(Qt.NoBrush)
        return self.scene().addPath(path, _pen(color, width, dashed), brush)

    def add_points(self, pts, color="#00e5ff", r=3):
        for x, y in pts:
            self._overlay.append(self._add_dot(x, y, color, r))

    def add_polyline(self, pts, color="#ffffff", width=1.0, dashed=False):
        if len(pts) > 1:
            self._overlay.append(self._add_path([tuple(p) for p in pts], color, width, dashed=dashed))

    def add_arrow(self, a, b, color="#ffd54f", width=3, label=None):
        a, b = np.asarray(a, float), np.asarray(b, float)
        self._overlay.append(self._add_path([a, b], color, width))
        d = b - a
        n = np.linalg.norm(d)
        if n > 0:
            d /= n
            perp = np.array([-d[1], d[0]])
            head = min(25.0, n * 0.35)
            poly = QPolygonF([QPointF(*b), QPointF(*(b - head * d + 0.5 * head * perp)),
                              QPointF(*(b - head * d - 0.5 * head * perp))])
            self._overlay.append(self.scene().addPolygon(poly, _pen(color, 1), QBrush(QColor(color))))
        if label:
            self.add_text(b + (d * 18 if n > 0 else 0) - [8, 14], label, color, 16)

    def add_text(self, pos, text, color="#ffffff", size=14, bg="#aa000000"):
        item = self.scene().addSimpleText(text, QFont("Helvetica", size, QFont.Bold))
        item.setBrush(QBrush(QColor(color)))
        item.setPos(float(pos[0]), float(pos[1]))
        r = item.boundingRect().adjusted(-4, -2, 4, 2).translated(item.pos())
        bg_item = self.scene().addRect(r, QPen(Qt.NoPen), QBrush(QColor(bg)))
        bg_item.setZValue(item.zValue() - 0.1)
        self._overlay += [bg_item, item]
