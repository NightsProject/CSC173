package com.nightsproject.pianovision

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PointF
import android.view.View

class Overlay(context: Context) : View(context) {
    private val handConnections = intArrayOf(
        0, 1, 1, 2, 2, 3, 3, 4,
        0, 5, 5, 6, 6, 7, 7, 8,
        5, 9, 9, 10, 10, 11, 11, 12,
        9, 13, 13, 14, 14, 15, 15, 16,
        13, 17, 17, 18, 18, 19, 19, 20,
        0, 17, 5, 9, 9, 13, 13, 17)
    private val fingertips = intArrayOf(4, 8, 12, 16, 20)
    private val fingerNames = arrayOf("T", "I", "M", "R", "P")
    var corners: List<PointF> = emptyList()
    var calibration: List<PointF> = emptyList()
    var pressed = BooleanArray(88)
    var hands: List<HandHints.TrackedHand> = emptyList()
    var showAll = false
    var frameWidth = 0
    var frameHeight = 0
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { textSize = 17f; typeface = android.graphics.Typeface.DEFAULT_BOLD }
    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (frameWidth == 0 || frameHeight == 0) return
        paint.textSize = 17f
        // ImageView CENTER_CROP scale; the same transform is used for calibration taps.
        val mapping = CameraViewport.centerCrop(width, height, frameWidth, frameHeight)
        val scale = mapping.scale
        val dx = mapping.offsetX
        val dy = mapping.offsetY
        fun point(p: PointF) = PointF(dx + p.x * scale, dy + p.y * scale)
        if (calibration.isNotEmpty()) {
            for ((i, p) in calibration.withIndex()) {
                val q = point(p)
                paint.color = 0xff66dbff.toInt(); paint.style = Paint.Style.FILL
                canvas.drawCircle(q.x, q.y, 8f, paint)
                canvas.drawText(listOf("LT", "RT", "RB", "LB")[i], q.x + 10, q.y, paint)
            }
        }
        if (corners.size != 4) { drawHands(canvas, ::point); return }
        val source = floatArrayOf(0f, 0f, 1247f, 0f, 1247f, 159f, 0f, 159f)
        val destination = FloatArray(8) { i -> if (i % 2 == 0) corners[i / 2].x else corners[i / 2].y }
        val transform = Matrix()
        if (!transform.setPolyToPoly(source, 0, destination, 0, 4)) {
            drawHands(canvas, ::point); return
        }
        for ((key, b) in Keyboard.boxes.withIndex()) {
            if (!pressed[key] && !(showAll || (key + 21) % 12 == 0)) continue
            val xy = floatArrayOf(b.l.toFloat(), b.t.toFloat(), b.r.toFloat(), b.t.toFloat(),
                b.r.toFloat(), b.b.toFloat(), b.l.toFloat(), b.b.toFloat())
            transform.mapPoints(xy)
            for (i in 0..3) {
                xy[2*i] = dx + xy[2*i] * scale
                xy[2*i+1] = dy + xy[2*i+1] * scale
            }
            val polygon = Path().apply {
                moveTo(xy[0], xy[1]); lineTo(xy[2], xy[3]); lineTo(xy[4], xy[5]);
                lineTo(xy[6], xy[7]); close()
            }
            paint.style = Paint.Style.FILL
            paint.color = if (pressed[key]) 0x9965e5bd.toInt() else 0x334ea3c2
            canvas.drawPath(polygon, paint)
            paint.style = Paint.Style.STROKE; paint.strokeWidth = 1f
            paint.color = if (pressed[key]) 0xff65e5bd.toInt() else 0x9966dbff.toInt()
            canvas.drawPath(polygon, paint)
            paint.style = Paint.Style.FILL; paint.color = Color.WHITE
            if (pressed[key] || showAll || (key + 21) % 12 == 0) {
                canvas.drawText(Keyboard.label(key + 21), xy[0], xy[7], paint)
            }
        }
        drawHands(canvas, ::point)
    }

    private fun drawHands(canvas: Canvas, point: (PointF) -> PointF) {
        val density = resources.displayMetrics.density
        for (hand in hands) {
            if (hand.points.size != 21) continue
            val joints = hand.points.map(point)
            paint.style = Paint.Style.STROKE
            paint.strokeWidth = 2f * density
            paint.color = when (hand.side) {
                HandSide.LEFT -> 0xdd66dbff.toInt()
                HandSide.RIGHT -> 0xddfa90c6.toInt()
                HandSide.UNKNOWN -> 0xddadb8c9.toInt()
            }
            for (i in handConnections.indices step 2) {
                val a = joints[handConnections[i]]
                val b = joints[handConnections[i + 1]]
                canvas.drawLine(a.x, a.y, b.x, b.y, paint)
            }
            paint.style = Paint.Style.FILL
            for (joint in joints) canvas.drawCircle(joint.x, joint.y, 2f * density, paint)
            paint.textSize = 12f * density
            canvas.drawText(when (hand.side) {
                HandSide.LEFT -> "LEFT"
                HandSide.RIGHT -> "RIGHT"
                HandSide.UNKNOWN -> "HAND?"
            }, joints[0].x + 7f * density, joints[0].y + 14f * density, paint)
            paint.color = 0xffffdf72.toInt()
            paint.textSize = 11f * density
            for ((i, index) in fingertips.withIndex()) {
                val tip = joints[index]
                canvas.drawCircle(tip.x, tip.y, 5f * density, paint)
                canvas.drawText(fingerNames[i], tip.x + 7f * density, tip.y - 7f * density, paint)
            }
        }
    }
}
